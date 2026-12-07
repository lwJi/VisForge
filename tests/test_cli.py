from __future__ import annotations

from pathlib import Path

import pytest

from visforge.data.model import PlaneSpec
from visforge.cli import _build_parser, _slice_options
from visforge.plotting.base import PlotLabels


def test_plot_slice_mesh_defaults() -> None:
    parser = _build_parser()
    args = parser.parse_args(
        [
            "plot-slice",
            "dataset",
            "--field",
            "gfc",
            "--output",
            "gfc.png",
        ]
    )
    options = _slice_options(args)
    assert options["mesh_linewidth"] == 0.15
    assert options["mesh_alpha"] == 0.75
    assert options["component"] is None
    assert options["cmap"] == "viridis"
    assert options["scale"] == "linear"
    assert options["vmin"] is None
    assert options["vmax"] is None
    assert options["dpi"] == 160
    assert options["fixed_canvas"] is False
    assert args.xlim is None
    assert args.ylim is None


def test_plot_slice_component_option() -> None:
    parser = _build_parser()
    args = parser.parse_args(
        [
            "plot-slice",
            "dataset",
            "--field",
            "state",
            "--component",
            "testsubcyclingmc2_rho",
            "--output",
            "rho.png",
        ]
    )
    options = _slice_options(args)
    assert options["field"] == "state"
    assert options["component"] == "testsubcyclingmc2_rho"


def test_plot_slice_axis_range_options() -> None:
    parser = _build_parser()
    args = parser.parse_args(
        [
            "plot-slice",
            "dataset",
            "--field",
            "gfc",
            "--xlim",
            "-2",
            "2",
            "--ylim",
            "-1.5",
            "1.5",
            "--output",
            "gfc.png",
        ]
    )
    assert args.xlim == [-2.0, 2.0]
    assert args.ylim == [-1.5, 1.5]


def test_plot_slice_color_range_options() -> None:
    parser = _build_parser()
    args = parser.parse_args(
        [
            "plot-slice",
            "dataset",
            "--field",
            "state",
            "--component",
            "testsubcyclingmc2_rho",
            "--vmin",
            "0",
            "--vmax",
            "1.5",
            "--output",
            "rho.png",
        ]
    )
    options = _slice_options(args)
    assert options["vmin"] == 0.0
    assert options["vmax"] == 1.5


def test_plot_slice_scale_option() -> None:
    parser = _build_parser()
    args = parser.parse_args(
        [
            "plot-slice",
            "dataset",
            "--field",
            "state",
            "--scale",
            "log",
            "--output",
            "rho.png",
        ]
    )
    options = _slice_options(args)
    assert options["scale"] == "log"


def test_plot_slice_colormap_option() -> None:
    parser = _build_parser()
    args = parser.parse_args(
        [
            "plot-slice",
            "dataset",
            "--field",
            "state",
            "--cmap",
            "plasma",
            "--output",
            "rho.png",
        ]
    )
    options = _slice_options(args)
    assert options["cmap"] == "plasma"


def test_plot_line_label_options() -> None:
    parser = _build_parser()
    args = parser.parse_args(
        [
            "plot-line",
            "dataset",
            "--field",
            "gfc",
            "--axis",
            "x",
            "--title",
            "Line title",
            "--xlabel",
            "Radius",
            "--ylabel",
            "Density",
            "--legend",
            "gfc",
            "--output",
            "gfc.png",
        ]
    )

    assert args.title == "Line title"
    assert args.xlabel == "Radius"
    assert args.ylabel == "Density"
    assert args.legend_label == "gfc"


def test_plot_line_dpi_option() -> None:
    parser = _build_parser()
    args = parser.parse_args(
        [
            "plot-line",
            "dataset",
            "--field",
            "gfc",
            "--axis",
            "x",
            "--dpi",
            "240",
            "--output",
            "gfc.png",
        ]
    )

    assert args.dpi == 240


def test_plot_slice_label_options() -> None:
    parser = _build_parser()
    args = parser.parse_args(
        [
            "plot-slice",
            "dataset",
            "--field",
            "gfc",
            "--title",
            "Slice title",
            "--xlabel",
            "Radius",
            "--ylabel",
            "Height",
            "--colorbar",
            "Density",
            "--output",
            "gfc.png",
        ]
    )
    options = _slice_options(args)

    assert options["labels"] == PlotLabels(
        title="Slice title",
        xlabel="Radius",
        ylabel="Height",
        colorbar="Density",
    )


def test_plot_slice_rejects_unknown_colormap() -> None:
    parser = _build_parser()
    args = parser.parse_args(
        [
            "plot-slice",
            "dataset",
            "--field",
            "state",
            "--cmap",
            "not_a_cmap",
            "--output",
            "rho.png",
        ]
    )
    with pytest.raises(ValueError, match="Unknown colormap 'not_a_cmap'"):
        _slice_options(args)


def test_plot_slice_config_file_supplies_defaults(tmp_path) -> None:
    config = tmp_path / "plot.yaml"
    config.write_text(
        """
dataset: /data/run
plot:
  field: gfc
  component: gfc
  iteration: 0
  plane: xz
  backend: openpmd
  cmap: cividis
  dpi: 220
  vmin: -1
  vmax: 1
  output: gfc.png
mesh:
  show: true
  color: cyan
  linewidth: 0.2
  alpha: 0.4
view:
  xlim: [-4, 4]
  ylim: [-3, 3]
labels:
  title: Density slice
  xlabel: Radius
  ylabel: Height
  colorbar: Density
""",
        encoding="utf-8",
    )
    parser = _build_parser()
    args = parser.parse_args(["plot-slice", "--config", str(config)])
    options = _slice_options(args)
    assert options["path"] == Path("/data/run")
    assert options["field"] == "gfc"
    assert options["component"] == "gfc"
    assert options["iteration"] == 0
    assert options["plane"] == "xz"
    assert options["backend"] == "openpmd"
    assert options["cmap"] == "cividis"
    assert options["dpi"] == 220
    assert options["show_mesh"] is True
    assert options["mesh_color"] == "cyan"
    assert options["mesh_linewidth"] == 0.2
    assert options["mesh_alpha"] == 0.4
    assert options["vmin"] == -1.0
    assert options["vmax"] == 1.0
    assert options["xlim"] == (-4.0, 4.0)
    assert options["ylim"] == (-3.0, 3.0)
    assert options["labels"] == PlotLabels(
        title="Density slice",
        xlabel="Radius",
        ylabel="Height",
        colorbar="Density",
    )


def test_plot_slice_config_file_supplies_scale(tmp_path) -> None:
    config = tmp_path / "plot.yaml"
    config.write_text(
        """
dataset: /data/run
plot:
  field: rho
  scale: log
  output: rho.png
""",
        encoding="utf-8",
    )
    parser = _build_parser()
    args = parser.parse_args(["plot-slice", "--config", str(config)])
    options = _slice_options(args)
    assert options["scale"] == "log"


def test_plot_slice_cli_dpi_overrides_config(tmp_path) -> None:
    config = tmp_path / "plot.yaml"
    config.write_text(
        """
dataset: /data/run
plot:
  field: rho
  dpi: 180
  output: rho.png
""",
        encoding="utf-8",
    )
    parser = _build_parser()
    args = parser.parse_args(["plot-slice", "--config", str(config), "--dpi", "300"])
    options = _slice_options(args)
    assert options["dpi"] == 300


def test_plot_slice_rejects_nonpositive_config_dpi(tmp_path) -> None:
    config = tmp_path / "plot.yaml"
    config.write_text(
        """
dataset: /data/run
plot:
  field: rho
  dpi: 0
  output: rho.png
""",
        encoding="utf-8",
    )
    parser = _build_parser()
    args = parser.parse_args(["plot-slice", "--config", str(config)])
    with pytest.raises(ValueError, match="plot.dpi must be a positive integer"):
        _slice_options(args)


def test_plot_slice_cli_overrides_config(tmp_path) -> None:
    config = tmp_path / "plot.yaml"
    config.write_text(
        """
dataset: /data/run
plot:
  field: gfc
  output: gfc.png
view:
  xlim: [-4, 4]
labels:
  title: Config title
  xlabel: Config x
""",
        encoding="utf-8",
    )
    parser = _build_parser()
    args = parser.parse_args(
        [
            "plot-slice",
            "--config",
            str(config),
            "--field",
            "gfv",
            "--title",
            "CLI title",
            "--xlim",
            "-1",
            "1",
        ]
    )
    options = _slice_options(args)
    assert options["field"] == "gfv"
    assert options["xlim"] == (-1.0, 1.0)
    assert options["labels"] == PlotLabels(title="CLI title", xlabel="Config x")


def test_plot_slice_config_file_supplies_sample_plane(tmp_path) -> None:
    config = tmp_path / "plot.yaml"
    config.write_text(
        """
dataset: /data/run
plot:
  field: gfc
  output: gfc.png
sample_plane:
  origin: [0, 0, 0]
  normal: [1, 1, 0]
  up: [0, 0, 1]
  size: [8, 6]
  resolution: [512, 384]
  interpolation: nearest
""",
        encoding="utf-8",
    )
    parser = _build_parser()
    args = parser.parse_args(["plot-slice", "--config", str(config)])
    options = _slice_options(args)
    assert options["sample_plane"] == PlaneSpec(
        origin=(0.0, 0.0, 0.0),
        normal=(1.0, 1.0, 0.0),
        up=(0.0, 0.0, 1.0),
        size=(8.0, 6.0),
        resolution=(512, 384),
        interpolation="nearest",
    )


def test_plot_slice_cli_supplies_sample_plane() -> None:
    parser = _build_parser()
    args = parser.parse_args(
        [
            "plot-slice",
            "dataset",
            "--field",
            "gfc",
            "--sample-plane-origin",
            "0",
            "0",
            "0",
            "--sample-plane-normal",
            "1",
            "0",
            "0",
            "--sample-plane-up",
            "0",
            "0",
            "1",
            "--sample-plane-size",
            "4",
            "4",
            "--sample-plane-resolution",
            "128",
            "128",
            "--interpolation",
            "linear",
            "--output",
            "gfc.png",
        ]
    )
    options = _slice_options(args)
    assert options["sample_plane"] == PlaneSpec(
        origin=(0.0, 0.0, 0.0),
        normal=(1.0, 0.0, 0.0),
        up=(0.0, 0.0, 1.0),
        size=(4.0, 4.0),
        resolution=(128, 128),
        interpolation="linear",
    )


def test_plot_slice_rejects_plane_and_sample_plane(tmp_path) -> None:
    config = tmp_path / "plot.yaml"
    config.write_text(
        """
dataset: /data/run
plot:
  field: gfc
  plane: xy
  output: gfc.png
sample_plane:
  origin: [0, 0, 0]
  normal: [0, 0, 1]
  up: [0, 1, 0]
  size: [1, 1]
  resolution: [32, 32]
""",
        encoding="utf-8",
    )
    parser = _build_parser()
    args = parser.parse_args(["plot-slice", "--config", str(config)])
    with pytest.raises(SystemExit, match="either --plane or sample_plane"):
        _slice_options(args)


def test_plot_slice_config_relative_paths_resolve_against_config_file(tmp_path, monkeypatch) -> None:
    config_dir = tmp_path / "project" / "plots"
    config_dir.mkdir(parents=True)
    config = config_dir / "plot.yaml"
    config.write_text(
        """
dataset: ../data/run
plot:
  field: gfc
  output: out/gfc.png
""",
        encoding="utf-8",
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    args = _build_parser().parse_args(["plot-slice", "--config", str(config)])
    options = _slice_options(args)

    assert options["path"].resolve() == (tmp_path / "project" / "data" / "run").resolve()
    assert options["output"] == config_dir.resolve() / "out" / "gfc.png"


def test_plot_slice_config_relative_paths_follow_relative_config_argument(tmp_path, monkeypatch) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "plot.yaml").write_text(
        "plot:\n  dataset: run\n  field: gfc\n  output: gfc.png\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    args = _build_parser().parse_args(["plot-slice", "--config", "configs/plot.yaml"])
    options = _slice_options(args)

    assert options["path"] == tmp_path.resolve() / "configs" / "run"
    assert options["output"] == tmp_path.resolve() / "configs" / "gfc.png"


def test_plot_slice_config_absolute_and_home_paths_are_kept(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    config = tmp_path / "plot.yaml"
    config.write_text(
        "dataset: /data/run\nplot:\n  field: gfc\n  output: ~/plots/gfc.png\n",
        encoding="utf-8",
    )

    args = _build_parser().parse_args(["plot-slice", "--config", str(config)])
    options = _slice_options(args)

    assert options["path"] == Path("/data/run")
    assert options["output"] == tmp_path / "home" / "plots" / "gfc.png"


def test_plot_slice_cli_paths_stay_relative_to_working_directory(tmp_path) -> None:
    config = tmp_path / "plot.yaml"
    config.write_text(
        "dataset: data/run\nplot:\n  field: gfc\n  output: gfc.png\n",
        encoding="utf-8",
    )

    args = _build_parser().parse_args(
        ["plot-slice", "other/run", "--config", str(config), "--output", "cli.png"]
    )
    options = _slice_options(args)

    assert options["path"] == Path("other/run")
    assert options["output"] == Path("cli.png")


def test_plot_slice_fixed_canvas_from_cli_and_config(tmp_path) -> None:
    config = tmp_path / "plot.yaml"
    config.write_text(
        "dataset: /data/run\nplot:\n  field: gfc\n  output: gfc.png\n  fixed_canvas: true\n",
        encoding="utf-8",
    )
    parser = _build_parser()

    from_config = _slice_options(parser.parse_args(["plot-slice", "--config", str(config)]))
    from_cli = _slice_options(
        parser.parse_args(["plot-slice", "dataset", "--field", "gfc", "--output", "gfc.png", "--fixed-canvas"])
    )

    assert from_config["fixed_canvas"] is True
    assert from_cli["fixed_canvas"] is True


def test_plot_line_fixed_canvas_option() -> None:
    parser = _build_parser()
    base = ["plot-line", "dataset", "--field", "rho", "--axis", "x", "--output", "rho.png"]

    assert parser.parse_args(base).fixed_canvas is False
    assert parser.parse_args([*base, "--fixed-canvas"]).fixed_canvas is True
