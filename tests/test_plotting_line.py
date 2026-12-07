from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from visforge.data.model import FieldInfo, LineData
from visforge.plotting.base import PlotLabels
from visforge.plotting.line import plot_line


def test_plot_line_writes_png(tmp_path: Path) -> None:
    line = LineData(
        field=FieldInfo(name="rho"),
        iteration=0,
        time=0.0,
        axis="x",
        coordinate=np.array([0.0, 1.0, 2.0]),
        values=np.array([1.0, 3.0, 2.0]),
    )
    output = tmp_path / "line.png"
    result = plot_line(line, output=output)
    assert result.output == output.resolve()
    assert output.stat().st_size > 0


def test_plot_line_writes_custom_dpi(tmp_path: Path) -> None:
    line = LineData(
        field=FieldInfo(name="rho"),
        iteration=0,
        time=0.0,
        axis="x",
        coordinate=np.array([0.0, 1.0, 2.0]),
        values=np.array([1.0, 3.0, 2.0]),
    )
    output = tmp_path / "line_dpi.png"
    plot_line(line, output=output, dpi=240)

    with Image.open(output) as image:
        assert image.info["dpi"] == pytest.approx((240, 240), abs=1)


def test_plot_line_applies_label_overrides(tmp_path: Path) -> None:
    line = LineData(
        field=FieldInfo(name="rho"),
        iteration=0,
        time=0.0,
        axis="x",
        coordinate=np.array([0.0, 1.0, 2.0]),
        values=np.array([1.0, 3.0, 2.0]),
    )

    result = plot_line(
        line,
        output=tmp_path / "line_labels.png",
        labels=PlotLabels(
            title="Custom title",
            xlabel="Radius",
            ylabel="Density",
            legend="rho sample",
        ),
    )

    assert result.axes.get_title() == "Custom title"
    assert result.axes.get_xlabel() == "Radius"
    assert result.axes.get_ylabel() == "Density"
    assert result.axes.get_legend() is not None
    assert [text.get_text() for text in result.axes.get_legend().get_texts()] == ["rho sample"]


def test_plot_line_formats_title_template(tmp_path: Path) -> None:
    line = LineData(
        field=FieldInfo(name="rho"),
        iteration=12,
        time=2.5,
        axis="x",
        coordinate=np.array([0.0, 1.0, 2.0]),
        values=np.array([1.0, 3.0, 2.0]),
    )

    result = plot_line(
        line,
        output=tmp_path / "line_title_template.png",
        labels=PlotLabels(title="{field} along {axis}, iteration {iteration}, $t={time:.1f}$"),
    )

    assert result.axes.get_title() == "rho along x, iteration 12, $t=2.5$"


def test_plot_line_fixed_canvas_writes_full_figure(tmp_path: Path) -> None:
    line = LineData(
        field=FieldInfo(name="rho"),
        iteration=0,
        time=0.0,
        axis="x",
        coordinate=np.array([0.0, 1.0, 2.0]),
        values=np.array([1.0, 3.0, 2.0]),
    )
    output = tmp_path / "line_fixed.png"
    plot_line(line, output=output, dpi=100, fixed_canvas=True)

    with Image.open(output) as image:
        assert image.size == (700, 400)
