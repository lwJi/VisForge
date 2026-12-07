from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from visforge.cli import _build_parser, _movie_options, main
from visforge.data.model import FieldInfo, GridBlock, SliceData
from visforge.workflows import movie as movie_module
from visforge.workflows import slice_plot as slice_plot_module
from visforge.workflows.movie import encode_frames, find_ffmpeg, make_slice_movie, select_iterations


class FakeDataset:
    """Dataset with one moving Gaussian per iteration."""

    iterations = (0, 10, 20, 30, 40)

    def __init__(self) -> None:
        self.read_iterations: list[int] = []

    def list_iterations(self) -> tuple[int, ...]:
        return self.iterations

    def read_slice(self, field, *, component=None, iteration=None, plane=None) -> SliceData:
        self.read_iterations.append(iteration)
        y, x = np.mgrid[-2:2:40j, -2:2:40j]
        block = GridBlock(
            data=np.exp(-((x - 0.02 * iteration) ** 2 + y**2)),
            axes=("y", "x"),
            origin=(-2.0, -2.0),
            spacing=(0.1, 0.1),
        )
        return SliceData(
            field=FieldInfo(name=field),
            iteration=iteration,
            time=0.5 * iteration,
            plane="xy",
            blocks=(block,),
        )


@pytest.fixture
def fake_dataset(monkeypatch) -> FakeDataset:
    dataset = FakeDataset()
    monkeypatch.setattr(movie_module, "open_dataset", lambda path, backend="auto": dataset)
    monkeypatch.setattr(slice_plot_module, "open_dataset", lambda path, backend="auto": dataset)
    return dataset


@pytest.fixture
def ffmpeg() -> str:
    try:
        return find_ffmpeg()
    except ValueError:
        pytest.skip("ffmpeg is not available")


def test_select_iterations_defaults_to_all_available() -> None:
    assert select_iterations((20, 0, 10)) == (0, 10, 20)


def test_select_iterations_applies_inclusive_range_and_stride() -> None:
    available = (0, 10, 20, 30, 40, 50)

    assert select_iterations(available, start=10, stop=40) == (10, 20, 30, 40)
    assert select_iterations(available, start=10, every=2) == (10, 30, 50)
    assert select_iterations(available, stop=5) == (0,)
    assert select_iterations(available, start=60) == ()


def test_select_iterations_explicit_list_overrides_range() -> None:
    assert select_iterations((0, 10, 20), iterations=(20, 0), start=10) == (20, 0)


def test_select_iterations_rejects_missing_and_bad_stride() -> None:
    with pytest.raises(ValueError, match=r"not in dataset: \[5\]"):
        select_iterations((0, 10), iterations=(0, 5))
    with pytest.raises(ValueError, match="every"):
        select_iterations((0, 10), every=0)


def test_make_slice_movie_requires_fixed_color_range(fake_dataset, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="vmin and vmax"):
        make_slice_movie("run", output=tmp_path / "movie.mp4", field="rho", vmin=0.0)
    assert fake_dataset.read_iterations == []


def test_make_slice_movie_rejects_empty_selection(fake_dataset, ffmpeg, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No iterations selected"):
        make_slice_movie("run", output=tmp_path / "movie.mp4", field="rho", vmin=0.0, vmax=1.0, start=100)


def test_make_slice_movie_renders_selected_frames_and_encodes(fake_dataset, ffmpeg, tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    progress: list[tuple[int, int, int]] = []

    result = make_slice_movie(
        "run",
        output=tmp_path / "out" / "movie.mp4",
        field="rho",
        vmin=0.0,
        vmax=1.0,
        dpi=50,
        fps=10,
        start=10,
        every=2,
        frames_dir=frames_dir,
        progress=lambda done, total, iteration: progress.append((done, total, iteration)),
    )

    assert result.iterations == (10, 30)
    assert fake_dataset.read_iterations == [10, 30]
    assert progress == [(1, 2, 10), (2, 2, 30)]
    assert result.frames == (frames_dir / "00000010.png", frames_dir / "00000030.png")
    sizes = set()
    for frame in result.frames:
        with Image.open(frame) as image:
            sizes.add(image.size)
    assert sizes == {(350, 250)}
    assert result.output == (tmp_path / "out" / "movie.mp4").resolve()
    assert result.output.stat().st_size > 0


def test_make_slice_movie_discards_frames_without_frames_dir(fake_dataset, ffmpeg, tmp_path: Path) -> None:
    result = make_slice_movie(
        "run",
        output=tmp_path / "movie.mp4",
        field="rho",
        vmin=0.0,
        vmax=1.0,
        dpi=50,
        iterations=(0, 40),
    )

    assert result.frames == ()
    assert result.output.stat().st_size > 0
    assert [item.name for item in tmp_path.iterdir()] == ["movie.mp4"]


def test_encode_frames_writes_one_video_frame_per_image(ffmpeg, tmp_path: Path) -> None:
    imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")
    frames = []
    for index in range(5):
        frame = tmp_path / f"it's {index}.png"  # odd size and a quote in the name
        Image.new("RGB", (65, 43), (40 * index, 0, 0)).save(frame)
        frames.append(frame)

    output = encode_frames(frames, tmp_path / "movie.mp4", fps=5)

    count, seconds = imageio_ffmpeg.count_frames_and_secs(str(output))
    assert count == 5
    assert seconds == pytest.approx(1.0, abs=0.05)
    reader = imageio_ffmpeg.read_frames(str(output))
    meta = next(reader)
    reader.close()
    assert meta["size"] == (66, 44)


def test_plot_movie_options_from_config_and_cli(tmp_path: Path) -> None:
    config = tmp_path / "movie.yaml"
    config.write_text(
        "dataset: /data/run\n"
        "plot:\n  field: rho\n  vmin: 0\n  vmax: 1\n"
        "movie:\n  fps: 12\n  start: 10\n  stop: 90\n  every: 2\n",
        encoding="utf-8",
    )
    parser = _build_parser()

    from_config = _movie_options(parser.parse_args(["plot-movie", "--config", str(config), "--output", "m.mp4"]))
    overridden = _movie_options(
        parser.parse_args(
            ["plot-movie", "--config", str(config), "--output", "m.mp4", "--fps", "30", "--iterations", "0", "20"]
        )
    )
    defaults = _movie_options(parser.parse_args(["plot-movie", "run", "--output", "m.mp4"]))

    assert from_config == {"fps": 12.0, "iterations": None, "start": 10, "stop": 90, "every": 2}
    assert overridden == {"fps": 30.0, "iterations": (0, 20), "start": 10, "stop": 90, "every": 2}
    assert defaults == {"fps": 24.0, "iterations": None, "start": None, "stop": None, "every": 1}


def test_plot_movie_cli_requires_output_and_rejects_single_iteration() -> None:
    with pytest.raises(SystemExit, match="requires --output"):
        main(["plot-movie", "run", "--field", "rho"])
    with pytest.raises(SystemExit, match="many iterations"):
        main(["plot-movie", "run", "--field", "rho", "--output", "m.mp4", "--iteration", "0"])


def test_plot_movie_cli_writes_movie(fake_dataset, ffmpeg, tmp_path: Path, capsys) -> None:
    output = tmp_path / "movie.mp4"

    status = main(
        [
            "plot-movie",
            "run",
            "--field",
            "rho",
            "--vmin",
            "0",
            "--vmax",
            "1",
            "--dpi",
            "50",
            "--stop",
            "20",
            "--output",
            str(output),
        ]
    )

    assert status == 0
    assert output.stat().st_size > 0
    printed = capsys.readouterr().out
    assert "[3/3] iteration 20" in printed
    assert f"Wrote {output.resolve()}" in printed
