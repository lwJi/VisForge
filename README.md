# VisForge

VisForge is a small, modular Python codebase for visualizing CarpetX simulation
output. The initial scope supports CarpetX output discovery, TSV line plots,
and clean backend interfaces for openPMD and Silo data.

## Development

This repository uses the Python interpreter specified in `AGENTS.md`:

```bash
$HOME/Misc/venv/py3/bin/python -m pytest
```

## Example Commands

List available commands and options:

```bash
$HOME/Misc/venv/py3/bin/visforge --help
$HOME/Misc/venv/py3/bin/visforge inspect --help
$HOME/Misc/venv/py3/bin/visforge plot-line --help
$HOME/Misc/venv/py3/bin/visforge plot-slice --help
$HOME/Misc/venv/py3/bin/visforge plot-movie --help
```

Inspect a CarpetX output tree:

```bash
$HOME/Misc/venv/py3/bin/visforge inspect /Users/liwei/docker-workspace/data/TestOutput2D/testoutput2d
```

Plot a TSV line output:

```bash
$HOME/Misc/venv/py3/bin/visforge plot-line /Users/liwei/docker-workspace/data/TestOutput2D/testoutput2d \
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
$HOME/Misc/venv/py3/bin/visforge plot-slice /Users/liwei/docker-workspace/data/TestOutput2D/testoutput2d \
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

By default images are cropped to their contents, so the pixel size depends on
the title and tick labels. Pass `--fixed-canvas` (or set `plot.fixed_canvas:
true` in a config file) to save the full figure instead; the image is then
always the figure size times the DPI (1120x800 pixels for a slice plot at the
default DPI of 160), which is what movie frames need.

Custom plot titles can include metadata placeholders such as `{iteration}`,
`{time:g}`, `{field}`, `{plane}`, and `{axis}`. For example:

```bash
$HOME/Misc/venv/py3/bin/visforge plot-slice /Users/liwei/docker-workspace/data/TestOutput2D/testoutput2d \
  --field B_x \
  --iteration 0 \
  --plane xy \
  --backend openpmd \
  --title '$B_x$ at iteration {iteration}, $t={time:g}$' \
  --output B_x_xy.png
```

Use logarithmic color normalization for positive-valued scalar fields:

```bash
$HOME/Misc/venv/py3/bin/visforge plot-slice /Users/liwei/docker-workspace/data/TestOutput2D/testoutput2d \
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
$HOME/Misc/venv/py3/bin/visforge plot-slice --config examples/plot_slice.yaml
```

Relative `dataset` and `plot.output` paths in a config file are resolved
against the directory containing the config file, not the current working
directory. Paths given on the command line are relative to the working
directory as usual.

Sample a 3D openPMD field onto a user-defined 2D plane:

```bash
$HOME/Misc/venv/py3/bin/visforge plot-slice /Users/liwei/docker-workspace/data/TestOutput3D/testoutput3d \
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
$HOME/Misc/venv/py3/bin/visforge plot-slice \
  --config examples/plot_slice.yaml \
  --xlim -2 2 \
  --ylim -2 2 \
  --output gfc_zoom.png
```

Render a movie of a slice over many iterations. `plot-movie` takes the same
options and config file as `plot-slice`, renders one frame per iteration and
encodes them as an H.264 `.mp4`:

```bash
$HOME/Misc/venv/py3/bin/visforge plot-movie /Users/liwei/docker-workspace/data/TestOutput2D/testoutput2d \
  --field gfc \
  --plane xy \
  --backend openpmd \
  --vmin 0 --vmax 1 \
  --start 0 --stop 512 --every 2 \
  --fps 24 \
  --jobs 8 \
  --output gfc_xy.mp4
```

- Iterations: all available by default; narrow them with `--start`, `--stop`
  (inclusive) and `--every`, or give an explicit list with `--iterations`.
- `--vmin` and `--vmax` are required so the color scale stays fixed.
- Frames always use the fixed canvas. They are discarded after encoding unless
  `--frames-dir` is given.
- `{iteration}` and `{time}` in the title update per frame.
- Encoding needs `ffmpeg` on `PATH` or the `imageio-ffmpeg` package
  (`pip install 'visforge[movie]'`).

The movie settings can also live in a `movie:` section of the config file;
`plot.iteration` and `plot.output` are ignored by `plot-movie`:

```yaml
movie:
  fps: 24
  start: 0
  stop: null
  every: 1
  # iterations: [0, 128, 256]
```
