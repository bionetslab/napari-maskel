"""napari layers built from maskel's stage results (voxel lists and label features)."""

import inspect
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from maskel.features import LabelFeatures
from maskel.io.voxels import VoxelList
from napari.layers import Points

from napari_maskel._stages import skeleton_labels, skeleton_radii

if TYPE_CHECKING:
    from napari.types import LayerDataTuple  # noqa: F401


def parse_spacing_input(
    text: str, ndim: int
) -> tuple[tuple[float, ...] | None, str | None]:
    """Parse a comma-separated spacing string, validating its length against *ndim*.

    A standalone, pure function (no Qt/napari dependency) so it's
    unit-testable without a real napari viewer - the widget calls this both
    to validate on change and to build the `PipelineConfig` at run
    time, showing an inline warning label instead of the CLI's stderr
    warning when the input is invalid.

    Parameters
    ----------
    text : str
        Comma-separated spacing values, e.g. ``"1.0, 0.5, 0.5"``. Napari
        layers always have a ``.scale`` of length ``ndim`` (defaulting to
        all ``1.0``), which is the natural source for the field's initial
        value; this function just parses/validates whatever the user has
        typed there.
    ndim : int
        Expected number of axes (the selected image layer's dimensionality).

    Returns
    -------
    spacing : tuple[float, ...] or None
        The parsed spacing, or ``None`` if *text* is blank/whitespace-only
        (treated as "no override" - valid, matching the CLI/pipeline's own
        None-means-isotropic default) or invalid.
    error : str or None
        A human-readable message when *text* is invalid (unparsable, or the
        wrong number of values for *ndim*), else ``None``.
    """
    stripped = text.strip()
    if not stripped:
        return None, None

    parts = [p.strip() for p in stripped.split(",")]
    try:
        values = tuple(float(p) for p in parts)
    except ValueError:
        return None, f"Spacing must be comma-separated numbers, got '{text}'"

    if len(values) != ndim:
        return None, (
            f"Spacing has {len(values)} value(s) but the image has {ndim} dimension(s)"
        )

    return values, None


# Points layers clamp their on-screen size to this range in canvas pixels
# (napari's Points `canvas_size_limits`), so branch/end nodes and per-object
# summary markers stay visible regardless of image size or zoom - without
# it, a fixed *data-space* point size (the same units as image pixels)
# renders as an imperceptible dot on a multi-thousand-pixel image like a
# full-resolution fundus photo, even though it looks fine on a small test
# image. Shapes (the branches path layer) has no such canvas-space option
# in napari, so its edge_width is instead computed proportionally to the
# image's own size - see _proportional_edge_width.
_POINT_CANVAS_SIZE_LIMITS = (4.0, 30.0)


# napari[all]'s own version floor can't be pinned to guarantee this kwarg is
# present: on Intel Mac, napari[all]'s numba upper bound conflicts with
# maskel's numba floor, so that platform is stuck on an older napari where
# Points never gained canvas_size_limits. Passing an unsupported kwarg to
# Layer.create doesn't just skip the sizing behavior - it raises, and the
# whole points layer silently fails to be added (caught by the per-layer
# except in _on_analyze). Checking the real constructor signature at import
# time means every platform still gets a points layer, just without
# canvas-space size clamping on the (increasingly rare) old-napari one.
def _points_supports_canvas_size_limits(points_cls) -> bool:
    """Whether *points_cls* (the real napari.layers.Points, or a fake for
    testing) accepts a ``canvas_size_limits`` keyword."""
    return "canvas_size_limits" in inspect.signature(points_cls.__init__).parameters


_POINTS_SUPPORTS_CANVAS_SIZE_LIMITS = _points_supports_canvas_size_limits(Points)
_POINT_SIZE_KWARGS = (
    {"canvas_size_limits": _POINT_CANVAS_SIZE_LIMITS}
    if _POINTS_SUPPORTS_CANVAS_SIZE_LIMITS
    else {}
)


def _proportional_edge_width(image_shape: tuple[int, ...]) -> float:
    """A branch-path edge_width (data-space units) that scales with the
    image's own size, floored at 1.0.

    Shapes' edge_width has no canvas-pixel-space option (unlike Points'
    canvas_size_limits), so a fixed absolute value that looks right on a
    small synthetic test image (tens of pixels) renders as a barely-visible,
    often dotted line on a full-resolution image spanning thousands of
    pixels - and the reverse: a value tuned for a large image would look
    like a thick blob on a small one. /500 keeps a ~3500px-wide fundus
    photo's branches a few screen pixels wide at a typical fit-to-window
    zoom (mean branch length there is ~140px, so this stays comfortably
    thinner than even a short branch) while still flooring to something
    visible on tiny images.
    """
    return max(1.0, max(image_shape) / 500.0)


# Every layer the plugin makes carries this in its metadata, so it can find
# (and replace) its own layers and keep them out of the input list.
OUTPUT_METADATA_KEY = "maskel_output"

# Layer name suffixes: the skeleton of stage 1 and its preprocessed mask, the
# cleaned skeleton of stage 2, and the layers of stage 3
SKELETON_SUFFIX = "_skeleton"
CLEANED_SUFFIX = "_skeleton_cleaned"
SKELETON_SUFFIXES = (SKELETON_SUFFIX, "_preprocessed")
CLEANED_SUFFIXES = (CLEANED_SUFFIX,)
FEATURE_SUFFIXES = (
    "_branches",
    "_branch_text",
    "_branch_and_end_nodes",
    "_summary",
    "_radius",
    "_longest_path",
)


@dataclass
class DisplayOptions:
    """Which feature layers to show; changing these never needs a re-run."""

    branches: bool = True
    branch_color_property: str = "tortuosity"
    branch_text: bool = False
    nodes: bool = False
    summary: bool = True
    radius: bool = False
    longest_path: bool = False


def _base_meta(
    name: str, source: str, spacing: tuple[float, ...] | None
) -> dict[str, object]:
    """Name, scale and the plugin's metadata tag shared by every output layer."""
    meta: dict[str, object] = {
        "name": name,
        "metadata": {OUTPUT_METADATA_KEY: True, "maskel_source": source},
    }
    if spacing is not None:
        # Show the skeleton in physical units, on top of an input layer that
        # has the same scale (Reviewer 1: the skeleton ignored the spacing).
        meta["scale"] = tuple(float(s) for s in spacing)
    return meta


def skeleton_layers(
    base_name: str,
    voxels: VoxelList,
    preprocessed: np.ndarray | None = None,
    suffix: str = SKELETON_SUFFIX,
) -> list["napari.types.LayerDataTuple"]:  # noqa: F821
    """Layers of a stage-1 (``suffix=SKELETON_SUFFIX``) or stage-2 (``CLEANED_SUFFIX``) result.

    The skeleton as labels, plus the preprocessed mask if given.
    """
    layers = []
    if preprocessed is not None:
        meta = _base_meta(f"{base_name}_preprocessed", base_name, voxels.spacing)
        meta["opacity"] = 0.4
        layers.append((preprocessed, meta, "labels"))
    meta = _base_meta(f"{base_name}{suffix}", base_name, voxels.spacing)
    layers.append((skeleton_labels(voxels), meta, "labels"))
    return layers


def feature_layers(
    base_name: str,
    voxels: VoxelList,
    features: list[LabelFeatures],
    display: DisplayOptions | None = None,
) -> list["napari.types.LayerDataTuple"]:  # noqa: F821
    """Layers of a stage-3 result, as chosen by *display*.

    Parameters
    ----------
    base_name : str
        Name of the input; every layer is called ``<base_name>_<what>``.
    voxels : VoxelList
        The (cleaned) voxel list the features were measured on.
    features : list[LabelFeatures]
        One entry per label with a graph, as `maskel.features.analyze` yields
        them. Graph coordinates are already global image coordinates.
    display : DisplayOptions, optional
        Which layers to build.
    """
    display = display or DisplayOptions()
    spacing = voxels.spacing
    layers = []

    if display.branches:
        branch_layer = _branch_layer(
            base_name, features, voxels.shape, spacing, display.branch_color_property
        )
        if branch_layer is not None:
            layers.append(branch_layer)
            if display.branch_text:
                layers.append(_branch_text_layer(branch_layer, base_name, spacing))

    if display.nodes:
        node_layer = _node_layer(base_name, features, spacing)
        if node_layer is not None:
            layers.append(node_layer)

    if display.longest_path:
        path_layer = _longest_path_layer(base_name, features, voxels.shape, spacing)
        if path_layer is not None:
            layers.append(path_layer)

    if display.summary:
        summary_layer = _summary_layer(base_name, features, spacing)
        if summary_layer is not None:
            layers.append(summary_layer)

    if display.radius and len(voxels.coords):
        meta = _base_meta(f"{base_name}_radius", base_name, spacing)
        meta.update({"colormap": "turbo", "blending": "additive", "opacity": 0.85})
        layers.append((skeleton_radii(voxels), meta, "image"))

    return layers


def _finite(properties: pd.DataFrame | dict | None, prop: str) -> np.ndarray:
    values = None if properties is None else properties.get(prop)
    if values is None:
        return np.empty(0)
    numeric = np.asarray(values, dtype=float)
    return numeric[np.isfinite(numeric)]


def shared_color_limits(
    tables: list[pd.DataFrame | dict | None], prop: str
) -> tuple[float, float] | None:
    """The range of *prop* over all *tables*, so layers coloured with it share one scale.

    None if *prop* has no spread across them.
    """
    values = np.concatenate([_finite(t, prop) for t in tables] or [np.empty(0)])
    if values.size > 1 and float(values.min()) < float(values.max()):
        return float(values.min()), float(values.max())
    return None


def branch_edge_color(
    properties: pd.DataFrame | dict | None,
    prop: str,
    limits: tuple[float, float] | None = None,
) -> dict[str, object]:
    """Shapes keyword arguments colouring branches by *prop*, or a flat colour if it has no spread.

    *limits* (see `shared_color_limits`) puts several layers on one colour
    scale; by default the layer's own range is used.
    """
    if limits is None:
        limits = shared_color_limits([properties], prop)
    if limits is not None and _finite(properties, prop).size:
        return {
            "edge_color": prop,
            "edge_colormap": "turbo",
            "edge_contrast_limits": limits,
        }
    return {"edge_color": "#30d5c8"}


def _branch_layer(
    base_name: str,
    features: list[LabelFeatures],
    image_shape: tuple[int, ...],
    spacing: tuple[float, ...] | None,
    color_property: str = "tortuosity",
) -> "napari.types.LayerDataTuple | None":  # noqa: F821
    """One branch-paths layer spanning all labels, or None without branches."""
    frames = []
    path_data = []
    for result in features:
        if result.branch_data is None or result.branch_data.empty:
            continue
        branch_data = result.branch_data.reset_index(drop=True).copy()
        branch_data["branch_id"] = np.arange(len(branch_data), dtype=np.int64)
        branch_data["object_id"] = result.object_id
        for i in range(len(branch_data)):
            path_data.append(np.asarray(result.graph.path_coordinates(i), dtype=float))
        frames.append(branch_data)

    if not frames:
        return None

    branch_data = pd.concat(frames, ignore_index=True)
    meta = _base_meta(f"{base_name}_branches", base_name, spacing)
    meta.update(
        {
            "shape_type": "path",
            "properties": branch_data,
            "face_color": "transparent",
            "edge_width": _proportional_edge_width(image_shape),
            "opacity": 0.95,
            **branch_edge_color(branch_data, color_property),
        }
    )
    return (path_data, meta, "shapes")


def _branch_text_layer(
    branch_layer: "napari.types.LayerDataTuple",  # noqa: F821
    base_name: str,
    spacing: tuple[float, ...] | None,
) -> "napari.types.LayerDataTuple":  # noqa: F821
    """Invisible points at each branch's centre, labelled with its id, length and tortuosity."""
    path_data = branch_layer[0]
    branch_data = branch_layer[1]["properties"]
    points = np.asarray(
        [np.asarray(coords, dtype=float).mean(axis=0) for coords in path_data],
        dtype=float,
    )
    meta = _base_meta(f"{base_name}_branch_text", base_name, spacing)
    meta.update(
        {
            "properties": branch_data,
            "symbol": "disc",
            "size": 1,
            "face_color": "transparent",
            "border_color": "transparent",
            "opacity": 1.0,
            "text": {
                "string": "obj {object_id} | id {branch_id} | L={branch-distance:.1f} | T={tortuosity:.2f}",
                "size": 9,
                "color": "white",
                "anchor": "center",
            },
        }
    )
    return (points, meta, "points")


def _longest_path_layer(
    base_name: str,
    features: list[LabelFeatures],
    image_shape: tuple[int, ...],
    spacing: tuple[float, ...] | None,
) -> "napari.types.LayerDataTuple | None":  # noqa: F821
    """The longest shortest path of every label as one path, or None if it was not measured."""
    paths, rows = [], []
    for result in features:
        path = getattr(result, "longest_path", None)
        if path is None or len(path) < 2:
            continue
        paths.append(np.asarray(path, dtype=float))
        rows.append(
            {
                "object_id": result.object_id,
                "longest_shortest_path": result.summary.get("longest_shortest_path"),
            }
        )
    if not paths:
        return None
    meta = _base_meta(f"{base_name}_longest_path", base_name, spacing)
    meta.update(
        {
            "shape_type": "path",
            "properties": {k: [r[k] for r in rows] for k in rows[0]},
            "face_color": "transparent",
            "edge_color": "#ff2fb3",
            "edge_width": 2 * _proportional_edge_width(image_shape),
            "opacity": 1.0,
        }
    )
    return (paths, meta, "shapes")


def _summary_layer(
    base_name: str,
    features: list[LabelFeatures],
    spacing: tuple[float, ...] | None,
) -> "napari.types.LayerDataTuple | None":  # noqa: F821
    """One point per label, at its skeleton graph's centroid, carrying its summary features."""
    points = []
    rows = []
    for result in features:
        if not result.summary:
            continue
        points.append(np.asarray(result.graph.coordinates, dtype=float).mean(axis=0))
        rows.append(result.summary)
    if not points:
        return None

    keys = list(dict.fromkeys(k for row in rows for k in row))
    meta = _base_meta(f"{base_name}_summary", base_name, spacing)
    meta.update(
        {
            "properties": {k: [r.get(k) for r in rows] for k in keys},
            "symbol": "ring",
            "size": 8,
            **_POINT_SIZE_KWARGS,
            "face_color": "transparent",
            "border_color": "yellow",
            "opacity": 0.9,
            "text": {
                "string": "object {object_id}",
                "size": 10,
                "color": "yellow",
                "anchor": "upper_left",
            },
        }
    )
    return (np.asarray(points, dtype=float), meta, "points")


def _node_layer(
    base_name: str,
    features: list[LabelFeatures],
    spacing: tuple[float, ...] | None,
) -> "napari.types.LayerDataTuple | None":  # noqa: F821
    """Branch and end nodes (degree != 2) of every label, coloured by degree.

    Pass-through nodes (degree 2) only mark where a branch bends, so leaving
    them out makes the layer read as a graph. The node file written on
    export still has every node.
    """
    coords, degree, label, radius = [], [], [], []
    for result in features:
        nodes = result.nodes
        if nodes is None:
            continue
        keep = nodes["degree"] != 2
        coords.append(nodes["coords"][keep])
        degree.append(nodes["degree"][keep])
        label.append(nodes["label"][keep])
        radius.append(nodes["radius"][keep])
    if not coords or not sum(len(c) for c in coords):
        return None

    meta = _base_meta(f"{base_name}_branch_and_end_nodes", base_name, spacing)
    meta.update(
        {
            "properties": {
                "degree": np.concatenate(degree),
                "object_id": np.concatenate(label),
                "radius": np.concatenate(radius),
            },
            "symbol": "disc",
            "size": 3,
            **_POINT_SIZE_KWARGS,
            "face_color": "degree",
            "face_colormap": "viridis",
            "opacity": 0.8,
        }
    )
    return (np.concatenate(coords).astype(float), meta, "points")


# ----------------------------------------------------------------------
# Reading written tables back (Reviewer 2: reload and compare earlier results)
# ----------------------------------------------------------------------


def _axis_columns(table: pd.DataFrame, prefix: str) -> list[str]:
    columns = [c for c in table.columns if c.startswith(prefix)]
    return sorted(columns, key=lambda c: int(c.rsplit("-", 1)[1]))


def _spacing_from_branch_table(table: pd.DataFrame) -> tuple[float, ...] | None:
    """The spacing behind a branch table: physical over image coordinates, per axis."""
    image = table[_axis_columns(table, "image-coord-src-")].to_numpy(float)
    physical = table[_axis_columns(table, "coord-src-")].to_numpy(float)
    spacing = []
    for axis in range(image.shape[1]):
        nonzero = image[:, axis] != 0
        if not nonzero.any():
            spacing.append(1.0)
            continue
        spacing.append(float(np.median(physical[nonzero, axis] / image[nonzero, axis])))
    return None if all(s == 1.0 for s in spacing) else tuple(spacing)


def branch_layer_from_csv(
    path, color_property: str = "tortuosity"
) -> "napari.types.LayerDataTuple":  # noqa: F821
    """A Shapes layer from a written ``<name>_branches.csv``: one line per branch.

    The table has each branch's two end points, not its path, so a branch is
    drawn as the straight line between them; its features are the table's
    columns. Load the ``*_voxels_post.h5`` file and measure it again for the
    exact paths.
    """
    from pathlib import Path

    path = Path(path)
    table = pd.read_csv(path, na_values=["NA"])
    src = _axis_columns(table, "image-coord-src-")
    dst = _axis_columns(table, "image-coord-dst-")
    if not src or len(src) != len(dst):
        raise ValueError(
            f"{path.name} has no branch end points (image-coord-src-*/dst-*); "
            "it was written by maskel < 3.1."
        )
    lines = [
        np.stack([row[src].to_numpy(float), row[dst].to_numpy(float)])
        for _, row in table.iterrows()
    ]
    name = path.stem.removesuffix("_branches")
    spacing = _spacing_from_branch_table(table)
    shape = tuple(
        int(max(table[s].max(), table[d].max())) + 1
        for s, d in zip(src, dst, strict=True)
    )
    meta = _base_meta(f"{name}_branches (from csv)", name, spacing)
    meta.update(
        {
            "shape_type": "path",
            "properties": table,
            "face_color": "transparent",
            "edge_width": _proportional_edge_width(shape),
            "opacity": 0.95,
            **branch_edge_color(table, color_property),
        }
    )
    return (lines, meta, "shapes")


def node_layer_from_h5(path) -> "napari.types.LayerDataTuple":  # noqa: F821
    """A Points layer from a written ``<name>_nodes.h5``: its branch and end nodes."""
    from pathlib import Path

    import h5py

    path = Path(path)
    with h5py.File(path, "r") as f:
        if "coords" not in f or "degree" not in f:
            raise ValueError(f"{path.name} is not a maskel nodes file.")
        coords = f["coords"][()]
        degree = f["degree"][()]
        label = f["label"][()] if "label" in f else np.zeros(len(degree), int)
        radius = f["radius"][()] if "radius" in f else np.full(len(degree), np.nan)
        spacing = (
            tuple(float(s) for s in f.attrs["spacing"])
            if "spacing" in f.attrs
            else None
        )
    keep = degree != 2
    name = path.stem.removesuffix("_nodes")
    meta = _base_meta(f"{name}_branch_and_end_nodes (from h5)", name, spacing)
    meta.update(
        {
            "properties": {
                "degree": degree[keep],
                "object_id": label[keep],
                "radius": radius[keep],
            },
            "symbol": "disc",
            "size": 3,
            **_POINT_SIZE_KWARGS,
            "face_color": "degree",
            "face_colormap": "viridis",
            "opacity": 0.8,
        }
    )
    return (coords[keep].astype(float), meta, "points")
