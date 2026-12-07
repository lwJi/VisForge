"""Figure output helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

DEFAULT_DPI = 160


def figure_layout(fixed_canvas: bool) -> str | None:
    """Return the Matplotlib layout engine to create a figure with.

    A fixed canvas is not cropped when saved, so it uses constrained layout
    to keep the title, labels and colorbar inside the figure.
    """

    return "constrained" if fixed_canvas else None


def save_figure(
    figure: Any,
    output: str | Path | None,
    *,
    dpi: int = DEFAULT_DPI,
    fixed_canvas: bool = False,
) -> Path | None:
    """Save a Matplotlib figure if an output path was provided.

    By default the figure is cropped to its contents, so the image size
    depends on the title and tick labels. With ``fixed_canvas`` the full
    figure is saved and the image is always figure size times ``dpi`` pixels.
    """

    if output is None:
        return None
    if dpi <= 0:
        raise ValueError("Figure output dpi must be positive.")
    path = Path(output).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if fixed_canvas:
        figure.savefig(path, dpi=dpi)
    else:
        figure.savefig(path, dpi=dpi, bbox_inches="tight")
    return path
