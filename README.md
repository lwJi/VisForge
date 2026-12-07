# VisForge

VisForge is a small, modular Python codebase for visualizing CarpetX simulation
output. The initial scope supports CarpetX output discovery, TSV line plots,
and clean backend interfaces for openPMD and Silo data.

## Installation

Install VisForge into a Python 3.11+ environment of your choice (a virtualenv
is recommended). The `openpmd` extra is needed to read openPMD `.bp5` output:

```bash
python -m pip install -e ".[openpmd,test]"
```

## Development

Run the tests from the environment VisForge is installed in:

```bash
python -m pytest
```

Integration tests need the CarpetX sample data and are skipped unless
`VISFORGE_TEST_DATA` points at it:

```bash
VISFORGE_TEST_DATA=/path/to/TestOutput2D python -m pytest
```

## Example Commands

The examples use `/path/to/...` for dataset locations; replace it with the
path to your own CarpetX output.

List available commands and options:

```bash
visforge --help
visforge inspect --help
visforge plot-line --help
visforge plot-slice --help
```

Inspect a CarpetX output tree:

```bash
visforge inspect /path/to/TestOutput2D/testoutput2d
```

Plot a TSV line output:

```bash
visforge plot-line /path/to/TestOutput2D/testoutput2d \
  --field gfc \
  --axis x \
  --title "gfc along x" \
  --xlabel "x" \
  --ylabel "gfc" \
  --legend "gfc" \
  --output gfc_x.png
```

Plot an openPMD scalar slice and overlay mesh/block outlines:

```bash
visforge plot-slice /path/to/TestOutput2D/testoutput2d \
  --field gfc \
  --iteration 0 \
  --plane xy \
  --backend openpmd \
  --show-mesh \
  --cmap cividis \
  --title "gfc on xy plane" \
  --xlabel "x" \
  --ylabel "y" \
  --colorbar "gfc" \
  --mesh-alpha 0.75 \
  --xlim -4 4 \
  --ylim -4 4 \
  --dpi 240 \
  --output gfc_xy_mesh.png
```

Custom plot titles can include metadata placeholders such as `{iteration}`,
`{time:g}`, `{field}`, `{plane}`, and `{axis}`. For example:

```bash
visforge plot-slice /path/to/TestOutput2D/testoutput2d \
  --field B_x \
  --iteration 0 \
  --plane xy \
  --backend openpmd \
  --title '$B_x$ at iteration {iteration}, $t={time:g}$' \
  --output B_x_xy.png
```

Use logarithmic color normalization for positive-valued scalar fields:

```bash
visforge plot-slice /path/to/TestOutput2D/testoutput2d \
  --field rho \
  --iteration 0 \
  --plane xy \
  --backend openpmd \
  --cmap plasma \
  --scale log \
  --output rho_xy_log.png
```

Use a YAML config file instead of passing every option on the command line:

```bash
visforge plot-slice --config examples/plot_slice.yaml
```

Sample a 3D openPMD field onto a user-defined 2D plane:

```bash
visforge plot-slice /path/to/TestOutput3D/testoutput3d \
  --field gfc \
  --iteration 0 \
  --backend openpmd \
  --sample-plane-origin 0 0 0 \
  --sample-plane-normal 1 1 0 \
  --sample-plane-up 0 0 1 \
  --sample-plane-size 8 8 \
  --sample-plane-resolution 512 512 \
  --interpolation linear \
  --output gfc_sample_plane.png
```

CLI options override values from the config file:

```bash
visforge plot-slice \
  --config examples/plot_slice.yaml \
  --xlim -2 2 \
  --ylim -2 2 \
  --output gfc_zoom.png
```
