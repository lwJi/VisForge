"""Movie workflow: render one slice plot per iteration and encode a video."""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from visforge.data.registry import open_dataset
from visforge.workflows.slice_plot import make_slice_plot

DEFAULT_FPS = 24.0


@dataclass(frozen=True)
class MovieResult:
    """Result of rendering a movie."""

    output: Path
    iterations: tuple[int, ...]
    frames: tuple[Path, ...]


def make_slice_movie(
    path: str | Path,
    *,
    output: str | Path,
    fps: float = DEFAULT_FPS,
    iterations: Sequence[int] | None = None,
    start: int | None = None,
    stop: int | None = None,
    every: int = 1,
    frames_dir: str | Path | None = None,
    jobs: int = 1,
    progress: Callable[[int, int, int], None] | None = None,
    **plot_options: Any,
) -> MovieResult:
    """Render a slice plot for each selected iteration and encode them as a video.

    ``plot_options`` are passed to :func:`make_slice_plot`. Frames are always
    rendered on a fixed canvas so that every frame has the same pixel size.
    Frames are kept only when ``frames_dir`` is given.
    """

    if fps <= 0:
        raise ValueError("Movie fps must be positive.")
    if jobs < 1:
        raise ValueError("Movie jobs must be at least 1.")
    if plot_options.get("vmin") is None or plot_options.get("vmax") is None:
        raise ValueError(
            "Movies need fixed vmin and vmax; otherwise the color scale changes from frame to frame."
        )
    for name in ("iteration", "fixed_canvas"):
        plot_options.pop(name, None)

    ffmpeg = find_ffmpeg()
    dataset = open_dataset(path, backend=plot_options.get("backend", "auto"))
    selected = select_iterations(
        dataset.list_iterations(),
        iterations=iterations,
        start=start,
        stop=stop,
        every=every,
    )
    if not selected:
        raise ValueError("No iterations selected for the movie.")

    output_path = Path(output).expanduser().resolve()
    with tempfile.TemporaryDirectory(prefix="visforge-frames-") as temporary:
        directory = Path(frames_dir).expanduser().resolve() if frames_dir is not None else Path(temporary)
        directory.mkdir(parents=True, exist_ok=True)
        frames = tuple(directory / f"{iteration:08d}.png" for iteration in selected)
        _render_frames(path, selected, frames, plot_options, jobs=jobs, progress=progress)
        encode_frames(frames, output_path, fps=fps, ffmpeg=ffmpeg)

    return MovieResult(
        output=output_path,
        iterations=selected,
        frames=frames if frames_dir is not None else (),
    )


def select_iterations(
    available: Sequence[int],
    *,
    iterations: Sequence[int] | None = None,
    start: int | None = None,
    stop: int | None = None,
    every: int = 1,
) -> tuple[int, ...]:
    """Choose movie iterations from those available in a dataset.

    An explicit ``iterations`` list wins. Otherwise every ``every``-th
    available iteration in the inclusive range [``start``, ``stop``] is used.
    """

    ordered = sorted(int(iteration) for iteration in available)
    if iterations is not None:
        wanted = tuple(int(iteration) for iteration in iterations)
        missing = sorted(set(wanted) - set(ordered))
        if missing:
            raise ValueError(f"Movie iterations not in dataset: {missing}")
        return wanted
    if every < 1:
        raise ValueError("Movie every must be at least 1.")
    in_range = [
        iteration
        for iteration in ordered
        if (start is None or iteration >= start) and (stop is None or iteration <= stop)
    ]
    return tuple(in_range[::every])


def find_ffmpeg() -> str:
    """Locate an ffmpeg executable: the imageio-ffmpeg package, then PATH."""

    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise ValueError(
            "Encoding movies needs ffmpeg. Install it, or install the imageio-ffmpeg package "
            "(pip install 'visforge[movie]')."
        )
    return executable


def encode_frames(
    frames: Sequence[Path],
    output: str | Path,
    *,
    fps: float = DEFAULT_FPS,
    ffmpeg: str | None = None,
) -> Path:
    """Encode image frames, in order, into an H.264 video."""

    if not frames:
        raise ValueError("No frames to encode.")
    executable = ffmpeg or find_ffmpeg()
    output_path = Path(output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        executable,
        "-y",
        "-loglevel",
        "error",
        # Frames are streamed on stdin, one PNG after another, so their file
        # names and numbering do not matter.
        "-f",
        "image2pipe",
        "-framerate",
        f"{float(fps):g}",
        "-c:v",
        "png",
        "-i",
        "-",
        # H.264 with yuv420p needs even dimensions.
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2:color=white",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        str(output_path),
    ]
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
        assert process.stdin is not None
        try:
            for frame in frames:
                process.stdin.write(Path(frame).read_bytes())
            process.stdin.close()
        except BrokenPipeError:
            pass  # ffmpeg exited early; its error output is reported below
        returncode = process.wait()
        errors.seek(0)
        message = errors.read().decode(errors="replace").strip()
    if returncode != 0:
        raise ValueError(f"ffmpeg failed to encode {output_path}:\n{message}")
    return output_path


def _render_frames(
    path: str | Path,
    iterations: tuple[int, ...],
    frames: tuple[Path, ...],
    plot_options: dict[str, Any],
    *,
    jobs: int,
    progress: Callable[[int, int, int], None] | None,
) -> None:
    total = len(iterations)
    if jobs == 1 or total == 1:
        for done, (iteration, frame) in enumerate(zip(iterations, frames), 1):
            _render_frame(path, iteration, frame, plot_options)
            if progress is not None:
                progress(done, total, iteration)
        return

    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(jobs, total), mp_context=context) as pool:
        futures = {
            pool.submit(_render_frame, path, iteration, frame, plot_options): iteration
            for iteration, frame in zip(iterations, frames)
        }
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            future.result()
            if progress is not None:
                progress(done, total, futures[future])


def _render_frame(path: str | Path, iteration: int, frame: Path, plot_options: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    result = make_slice_plot(
        path,
        iteration=iteration,
        output=frame,
        fixed_canvas=True,
        **plot_options,
    )
    plt.close(result.figure)
