"""Scalar 2D plotting for backend-neutral ``SliceData`` objects."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from visforge.data.model import GridBlock, SliceData
from visforge.plotting.base import PlotLabels, PlotResult, format_title_template
from visforge.plotting.output import DEFAULT_DPI, figure_layout, save_figure
from visforge.plotting.style import (
    DEFAULT_CMAP,
    DEFAULT_FIGSIZE,
    axis_label,
    configure_matplotlib_style,
    field_label,
    normalize_colormap,
    plane_label,
)

DEFAULT_EXTREME_VALUE_LIMIT = 1.0e100
COLOR_SCALES = ("linear", "log")


def plot_scalar_slice(
    data: SliceData,
    *,
    output: str | Path | None = None,
    labels: PlotLabels | None = None,
    title: str | None = None,
    cmap: str = DEFAULT_CMAP,
    scale: str = "linear",
    vmin: float | None = None,
    vmax: float | None = None,
    show_mesh: bool = False,
    mesh_color: str = "white",
    mesh_linewidth: float = 0.15,
    mesh_alpha: float = 0.75,
    mesh_max_lines: int | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    dpi: int = DEFAULT_DPI,
    fixed_canvas: bool = False,
) -> PlotResult:
    """Plot one or more blocks from a scalar 2D slice."""

    configure_matplotlib_style()
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize

    labels = _resolve_labels(labels, title=title)
    figure, axes = plt.subplots(figsize=DEFAULT_FIGSIZE, layout=figure_layout(fixed_canvas))
    image = None
    cmap = _masked_colormap(normalize_colormap(cmap))
    plotted_blocks = tuple(sorted(data.blocks, key=lambda item: (item.level or 0, item.patch or 0)))
    scale = _normalize_color_scale(scale)
    limits = _color_limits(data.blocks, vmin=vmin, vmax=vmax, scale=scale)
    norm_class = LogNorm if scale == "log" else Normalize
    norm = norm_class(vmin=limits[0], vmax=limits[1])
    block_extents: list[tuple[GridBlock, tuple[float, float, float, float]]] = []
    for block in plotted_blocks:
        block_data, extent = _valid_data_and_extent(block, mask_covered=False)
        if block_data.size == 0:
            continue
        block_extents.append((block, extent))
        image = axes.imshow(
            _display_data(block_data, scale=scale),
            origin="lower",
            extent=extent,
            aspect="equal",
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
        )
    if image is None:
        raise ValueError("SliceData contains no blocks to plot.")
    if show_mesh:
        _draw_mesh_overlay(
            axes,
            plotted_blocks,
            color=mesh_color,
            linewidth=mesh_linewidth,
            alpha=mesh_alpha,
            max_lines=mesh_max_lines,
        )

    x_axis, y_axis = _plot_axes(data.blocks[0])
    axes.set_xlabel(labels.xlabel or axis_label(x_axis))
    axes.set_ylabel(labels.ylabel or axis_label(y_axis))
    default_xlim, default_ylim = _coarsest_level_limits(tuple(block_extents))
    if xlim is not None:
        axes.set_xlim(xlim)
    else:
        axes.set_xlim(default_xlim)
    if ylim is not None:
        axes.set_ylim(ylim)
    else:
        axes.set_ylim(default_ylim)
    axes.set_aspect("equal", adjustable="box")
    axes.set_title(_resolve_title(data, labels.title) or _slice_title(data))
    figure.colorbar(
        image,
        ax=axes,
        label=labels.colorbar or field_label(data.field.name, data.field.units),
    )

    saved = save_figure(figure, output, dpi=dpi, fixed_canvas=fixed_canvas)
    return PlotResult(figure=figure, axes=axes, output=saved)


def _extent(block: GridBlock) -> tuple[float, float, float, float]:
    y_count, x_count = block.data.shape
    y0, x0 = block.origin
    dy, dx = block.spacing
    y_position, x_position = _grid_position(block)
    return (
        *_axis_extent(x0, dx, 0, x_count, x_position),
        *_axis_extent(y0, dy, 0, y_count, y_position),
    )


def _valid_data_and_extent(
    block: GridBlock,
    *,
    mask_covered: bool = True,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    extent = _mesh_extent(block)
    explicit_slices = _valid_index_slices(block)
    if explicit_slices is None:
        y_slice, x_slice = _extent_slices(block, extent)
    else:
        y_slice, x_slice = explicit_slices
    data = np.asarray(block.data)[y_slice, x_slice]
    x0, _, y0, _ = extent
    dy, dx = block.spacing
    x_start = x_slice.start or 0
    y_start = y_slice.start or 0
    x_stop = x_slice.stop if x_slice.stop is not None else x_start + data.shape[1]
    y_stop = y_slice.stop if y_slice.stop is not None else y_start + data.shape[0]
    block_y0, block_x0 = block.origin
    block_dy, block_dx = block.spacing
    block_y_position, block_x_position = _grid_position(block)
    cropped_extent = (
        *_axis_extent(block_x0, block_dx, x_start, x_stop, block_x_position),
        *_axis_extent(block_y0, block_dy, y_start, y_stop, block_y_position),
    )
    if data.size == 0:
        return data, extent
    if mask_covered:
        data = _mask_covered_extents(
            block,
            data,
            x_slice=x_slice,
            y_slice=y_slice,
        )
    if explicit_slices is not None:
        return data, extent
    return data, _clip_extent(cropped_extent, extent)


def _valid_index_slices(block: GridBlock) -> tuple[slice, slice] | None:
    valid_slices = block.metadata.get("amr_valid_slices")
    if valid_slices is None:
        return None
    if len(valid_slices) != 2:
        raise ValueError("GridBlock amr_valid_slices must contain y and x slice bounds.")
    y_count, x_count = block.data.shape
    y_slice = _metadata_slice(valid_slices[0], y_count, "y")
    x_slice = _metadata_slice(valid_slices[1], x_count, "x")
    return y_slice, x_slice


def _metadata_slice(bounds, count: int, axis: str) -> slice:
    if len(bounds) != 2:
        raise ValueError(f"GridBlock amr_valid_slices {axis} bounds must contain start and stop.")
    start = int(bounds[0])
    stop = int(bounds[1])
    if start < 0 or stop < start or stop > count:
        raise ValueError(f"GridBlock amr_valid_slices {axis} bounds are outside the block data.")
    return slice(start, stop)


def _extent_slices(
    block: GridBlock,
    extent: tuple[float, float, float, float],
) -> tuple[slice, slice]:
    y_count, x_count = block.data.shape
    y0, x0 = block.origin
    dy, dx = block.spacing
    ex0, ex1, ey0, ey1 = extent
    y_position, x_position = _grid_position(block)
    x_start, x_stop = _axis_extent_slice(
        origin=x0,
        spacing=dx,
        count=x_count,
        position=x_position,
        lower=ex0,
        upper=ex1,
    )
    y_start, y_stop = _axis_extent_slice(
        origin=y0,
        spacing=dy,
        count=y_count,
        position=y_position,
        lower=ey0,
        upper=ey1,
    )
    return slice(y_start, y_stop), slice(x_start, x_stop)


def _grid_position(block: GridBlock) -> tuple[float, float]:
    position = block.metadata.get("grid_position")
    if position is None:
        return (0.5, 0.5)
    if len(position) < 2:
        return (0.5, 0.5)
    return float(position[0]), float(position[1])


def _axis_extent_slice(
    *,
    origin: float,
    spacing: float,
    count: int,
    position: float,
    lower: float,
    upper: float,
) -> tuple[int, int]:
    point_origin = origin + position * spacing
    start = int(np.ceil((lower - point_origin) / spacing))
    stop = int(np.floor((upper - point_origin) / spacing)) + 1
    return max(0, start), min(count, stop)


def _axis_extent(
    origin: float,
    spacing: float,
    start: int,
    stop: int,
    position: float,
) -> tuple[float, float]:
    if stop <= start:
        edge = origin + (start + position) * spacing
        return edge, edge
    first = origin + (start + position) * spacing
    last = origin + (stop - 1 + position) * spacing
    if np.isclose(position, 0.0) or np.isclose(position, 1.0):
        return first, last
    return first - 0.5 * spacing, last + 0.5 * spacing


def _clip_extent(
    candidate: tuple[float, float, float, float],
    target: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    x0, x1, y0, y1 = candidate
    tx0, tx1, ty0, ty1 = target
    return max(x0, tx0), min(x1, tx1), max(y0, ty0), min(y1, ty1)


def _coarsest_level_limits(
    block_extents: tuple[tuple[GridBlock, tuple[float, float, float, float]], ...],
) -> tuple[tuple[float, float], tuple[float, float]]:
    if not block_extents:
        raise ValueError("SliceData contains no blocks to plot.")
    coarsest_level = min(_level_key(block) for block, _ in block_extents)
    extents = [extent for block, extent in block_extents if _level_key(block) == coarsest_level]
    return (
        (min(extent[0] for extent in extents), max(extent[1] for extent in extents)),
        (min(extent[2] for extent in extents), max(extent[3] for extent in extents)),
    )


def _level_key(block: GridBlock) -> int:
    return 0 if block.level is None else block.level


def _plot_axes(block: GridBlock) -> tuple[str, str]:
    if len(block.axes) >= 2:
        return block.axes[1], block.axes[0]
    return "x", "y"


def _draw_mesh_overlay(
    axes,
    blocks: tuple[GridBlock, ...],
    *,
    color: str,
    linewidth: float,
    alpha: float,
    max_lines: int | None,
) -> None:
    from matplotlib.patches import Rectangle

    alpha = _clamp_alpha(alpha)
    for block in blocks:
        x0, x1, y0, y1 = _mesh_extent(block)
        if x1 <= x0 or y1 <= y0:
            continue
        rectangle = Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            fill=False,
            edgecolor=color,
            linewidth=linewidth,
            alpha=alpha,
            zorder=20,
        )
        axes.add_patch(rectangle)

        xs, ys = _mesh_line_positions(block, extent=(x0, x1, y0, y1), max_lines=max_lines)
        vlines = axes.vlines(
            xs,
            y0,
            y1,
            colors=color,
            linewidth=linewidth,
            alpha=alpha,
            zorder=19,
        )
        hlines = axes.hlines(
            ys,
            x0,
            x1,
            colors=color,
            linewidth=linewidth,
            alpha=alpha,
            zorder=19,
        )


def _clamp_alpha(alpha: float) -> float:
    return min(1.0, max(0.0, float(alpha)))


def _mesh_extent(block: GridBlock) -> tuple[float, float, float, float]:
    extent = block.metadata.get("amr_extent") or block.metadata.get("refinement_extent")
    if extent is None:
        return _extent(block)
    return tuple(float(value) for value in extent)


def _mask_covered_extents(
    block: GridBlock,
    data: np.ndarray,
    *,
    x_slice: slice,
    y_slice: slice,
) -> np.ndarray:
    covered_extents = _covered_extents(block)
    if not covered_extents:
        return data

    y0, x0 = block.origin
    dy, dx = block.spacing
    y_position, x_position = _grid_position(block)
    x_start = x_slice.start or 0
    x_stop = x_slice.stop if x_slice.stop is not None else x_start + data.shape[1]
    y_start = y_slice.start or 0
    y_stop = y_slice.stop if y_slice.stop is not None else y_start + data.shape[0]
    xs = x0 + (np.arange(x_start, x_stop, dtype=float) + x_position) * dx
    ys = y0 + (np.arange(y_start, y_stop, dtype=float) + y_position) * dy
    xx, yy = np.meshgrid(xs, ys, indexing="xy")

    covered = np.zeros(data.shape, dtype=bool)
    for ex0, ex1, ey0, ey1 in covered_extents:
        covered |= (xx >= ex0) & (xx <= ex1) & (yy >= ey0) & (yy <= ey1)
    if not np.any(covered):
        return data

    masked = np.array(data, dtype=float, copy=True)
    masked[covered] = np.nan
    return masked


def _covered_extents(block: GridBlock) -> tuple[tuple[float, float, float, float], ...]:
    extents = block.metadata.get("covered_extents")
    if not extents:
        return ()
    return tuple(tuple(float(value) for value in extent) for extent in extents)


def _mesh_line_positions(
    block: GridBlock,
    *,
    extent: tuple[float, float, float, float],
    max_lines: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    y0, x0 = block.origin
    dy, dx = block.spacing
    ex0, ex1, ey0, ey1 = extent
    y_slice, x_slice = _extent_slices(block, extent)
    x_start = x_slice.start or 0
    x_stop = x_slice.stop or x_start
    y_start = y_slice.start or 0
    y_stop = y_slice.stop or y_start
    if max_lines is None or max_lines <= 0:
        x_step = 1
        y_step = 1
    else:
        x_step = max(1, int(np.ceil(max(1, x_stop - x_start) / max_lines)))
        y_step = max(1, int(np.ceil(max(1, y_stop - y_start) / max_lines)))
    xs = x0 + dx * np.arange(x_start, x_stop + 1, x_step)
    ys = y0 + dy * np.arange(y_start, y_stop + 1, y_step)
    return _ensure_endpoint(xs, ex1), _ensure_endpoint(ys, ey1)


def _ensure_endpoint(values: np.ndarray, endpoint: float) -> np.ndarray:
    if values.size == 0 or not np.isclose(values[-1], endpoint):
        return np.append(values, endpoint)
    return values


def _color_limits(
    blocks: tuple[GridBlock, ...],
    *,
    vmin: float | None,
    vmax: float | None,
    scale: str = "linear",
) -> tuple[float | None, float | None]:
    scale = _normalize_color_scale(scale)
    _validate_color_limits(vmin=vmin, vmax=vmax, scale=scale)
    arrays = [np.asarray(_valid_data_and_extent(block)[0], dtype=float).ravel() for block in blocks]
    arrays = [array for array in arrays if array.size]
    if not arrays:
        return _fallback_color_limits(vmin, vmax, scale=scale)
    finite = np.concatenate(arrays)
    finite = finite[np.isfinite(finite)]
    finite = finite[np.abs(finite) < DEFAULT_EXTREME_VALUE_LIMIT]
    if scale == "log":
        finite = finite[finite > 0.0]
    if finite.size == 0:
        return _fallback_color_limits(vmin, vmax, scale=scale)
    lower = float(np.nanpercentile(finite, 1)) if vmin is None else vmin
    upper = float(np.nanpercentile(finite, 99)) if vmax is None else vmax
    return _expand_degenerate_limits(lower, upper)


def _normalize_color_scale(scale: str) -> str:
    normalized = scale.strip().lower()
    if normalized not in COLOR_SCALES:
        choices = ", ".join(COLOR_SCALES)
        raise ValueError(f"Color scale must be one of: {choices}.")
    return normalized


def _validate_color_limits(
    *,
    vmin: float | None,
    vmax: float | None,
    scale: str,
) -> None:
    if scale != "log":
        return
    if vmin is not None and vmin <= 0.0:
        raise ValueError("Log color scale requires --vmin to be greater than zero.")
    if vmax is not None and vmax <= 0.0:
        raise ValueError("Log color scale requires --vmax to be greater than zero.")


def _expand_degenerate_limits(
    vmin: float | None,
    vmax: float | None,
) -> tuple[float | None, float | None]:
    if vmin is None or vmax is None:
        return vmin, vmax
    lower = float(vmin)
    upper = float(vmax)
    if not np.isclose(lower, upper):
        return lower, upper
    half_width = abs(lower) * 0.01 if lower != 0.0 else 0.1
    return lower - half_width, upper + half_width


def _fallback_color_limits(
    vmin: float | None,
    vmax: float | None,
    *,
    scale: str = "linear",
) -> tuple[float | None, float | None]:
    if vmin is None and vmax is None:
        if scale == "log":
            raise ValueError("Log color scale requires positive finite data or a positive vmin/vmax.")
        return _expand_degenerate_limits(0.0, 0.0)
    value = vmax if vmin is None else vmin
    return _expand_degenerate_limits(value, value)


def _masked_colormap(name: str):
    import matplotlib as mpl

    cmap = mpl.colormaps[name].copy()
    cmap.set_bad(alpha=0.0)
    return cmap


def _display_data(data: np.ndarray, *, scale: str = "linear"):
    values = np.array(data, dtype=float, copy=True)
    valid = np.isfinite(values) & (np.abs(values) < DEFAULT_EXTREME_VALUE_LIMIT)
    if _normalize_color_scale(scale) == "log":
        valid &= values > 0.0
    return np.ma.masked_where(~valid, values)


def _slice_title(data: SliceData) -> str:
    label = field_label(data.field.name, data.field.units)
    plane = plane_label(data.plane)
    if data.time is None:
        return f"{label} {plane}, iteration {data.iteration}"
    return f"{label} {plane}, iteration {data.iteration}, $t={data.time:g}$"


def _resolve_title(data: SliceData, title: str | None) -> str | None:
    return format_title_template(
        title,
        field=data.field.name,
        units=data.field.units,
        iteration=data.iteration,
        time=data.time,
        plane=data.plane,
    )


def _resolve_labels(labels: PlotLabels | None, *, title: str | None) -> PlotLabels:
    if labels is None:
        return PlotLabels(title=title)
    if labels.title is None and title is not None:
        return replace(labels, title=title)
    return labels
