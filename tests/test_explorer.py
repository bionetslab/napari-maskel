"""The second widget: value ranges, the branch table and loading written tables."""

import importlib

import numpy as np
import pytest
from conftest import two_object_mask
from maskel.config import FeatureConfig, OutputConfig, PipelineConfig
from maskel.pipeline import run
from napari.components import LayerList
from napari.layers import Layer

from napari_maskel import _stages
from napari_maskel._explorer import (
    DIM_ALPHA,
    FeatureExplorerWidget,
    faded_colors,
    feature_columns,
    in_range,
)
from napari_maskel._stages import FEATURES, SKELETONIZE, Mask
from napari_maskel.napari_layers import (
    branch_layer_from_csv,
    feature_layers,
    node_layer_from_h5,
)


class FakeViewer:
    def __init__(self):
        self.layers = LayerList()

    def add_layer(self, layer):
        self.layers.append(layer)
        return layer


@pytest.fixture
def viewer():
    *_, (_, _, measured) = _stages.run(
        Mask("cells", two_object_mask()), PipelineConfig(), SKELETONIZE, FEATURES
    )
    v = FakeViewer()
    for data in feature_layers("cells", measured.voxels, measured.data):
        v.add_layer(Layer.create(*data))
    return v


@pytest.fixture
def explorer(viewer):
    w = FeatureExplorerWidget(viewer)
    yield w
    w.close()


def test_range_helpers():
    assert in_range([1.0, 2.0, np.nan, 5.0], 1.5, 5).tolist() == [
        False,
        True,
        False,
        True,
    ]
    colors = faded_colors(np.ones((3, 4)), np.array([True, False, True]), hide=False)
    assert colors[:, 3].tolist() == [1.0, DIM_ALPHA, 1.0]
    hidden = faded_colors(colors, np.array([True, False, False]), hide=True)
    assert hidden[:, 3].tolist() == [1.0, 0.0, 0.0]


def test_features_leave_out_ids_coordinates_and_unmeasured(viewer):
    columns = feature_columns(viewer.layers["cells_branches"].features)
    assert "branch-distance" in columns and "tortuosity" in columns
    assert not {"object_id", "node-id-src", "image-coord-src-0", "mean_radius"} & set(
        columns
    )


def test_picks_the_branch_layer_and_its_length(explorer):
    assert explorer.layer_widget.choices == ("cells_branches",)
    assert explorer.feature_widget.value == "branch-distance"
    layer = explorer.layer
    assert explorer._model.rowCount() == len(layer.data)
    assert (
        f"{len(layer.data)} of {len(layer.data)} branches" in explorer.count_label.value
    )


def test_range_dims_or_hides_the_branches_outside(explorer):
    layer = explorer.layer
    lengths = layer.features["branch-distance"].to_numpy()
    cut = float(np.median(lengths))
    explorer.range_widget.value = (explorer.range_widget.min, cut)
    inside = lengths <= cut
    np.testing.assert_allclose(layer.edge_color[:, 3], np.where(inside, 1, DIM_ALPHA))
    explorer.outside_widget.value = "hide"
    np.testing.assert_allclose(layer.edge_color[:, 3], np.where(inside, 1, 0))
    assert explorer.count_label.value.startswith(f"{inside.sum()} of {len(lengths)}")
    explorer.reset_btn.clicked()
    assert (layer.edge_color[:, 3] == 1).all()


def test_table_row_selects_the_branch(explorer):
    explorer.table.selectRow(2)
    assert explorer.layer.selected_data == {2}


@pytest.fixture
def written(tmp_path):
    import tifffile

    tifffile.imwrite(tmp_path / "cells.tif", two_object_mask().astype(np.uint8))
    config = PipelineConfig(
        spacing=(2.0, 0.5),
        feature_extraction=FeatureConfig(radius_features=True),
        output=OutputConfig(write_branch_csv=True, write_node_h5=True),
    )
    run(tmp_path / "cells.tif", tmp_path, config)
    return tmp_path


def test_branch_csv_comes_back_as_lines_with_its_columns_and_spacing(written):
    data, meta, kind = branch_layer_from_csv(written / "cells_branches.csv")
    assert kind == "shapes" and meta["name"] == "cells_branches (from csv)"
    assert meta["scale"] == (2.0, 0.5)
    table = meta["properties"]
    assert len(data) == len(table)
    first = data[0]
    assert first[0].tolist() == [
        table["image-coord-src-0"][0],
        table["image-coord-src-1"][0],
    ]
    assert table["mean_radius"].notna().all()


def test_nodes_h5_comes_back_as_branch_and_end_nodes(written):
    data, meta, kind = node_layer_from_h5(written / "cells_nodes.h5")
    assert kind == "points" and meta["scale"] == (2.0, 0.5)
    assert 2 not in set(meta["properties"]["degree"])
    assert len(data) == len(meta["properties"]["degree"])


def test_loaded_csv_can_be_explored(explorer, viewer, written):
    explorer.load_branches(written / "cells_branches.csv")
    assert "cells_branches (from csv)" in [layer.name for layer in viewer.layers]
    assert explorer.layer_widget.value == "cells_branches (from csv)"
    assert "mean_radius" in explorer.feature_widget.choices
    explorer.load_nodes(written / "cells_nodes.h5")
    assert "cells_branch_and_end_nodes (from h5)" in [
        layer.name for layer in viewer.layers
    ]


def test_old_csv_without_end_points_is_refused(tmp_path):
    (tmp_path / "old_branches.csv").write_text("object_id,branch-distance\n1,3.0\n")
    with pytest.raises(ValueError, match="end points"):
        branch_layer_from_csv(tmp_path / "old_branches.csv")


def test_napari_hands_the_viewer_to_every_widget():
    """napari passes the viewer only to a parameter it recognizes, e.g. napari_viewer."""
    from napari._qt._qplugins._qnpe2 import _get_widget_viewer_param
    from npe2 import PluginManifest

    widgets = PluginManifest.from_distribution("napari-maskel").contributions.widgets
    commands = {
        c.id: c.python_name
        for c in PluginManifest.from_distribution(
            "napari-maskel"
        ).contributions.commands
    }
    assert len(widgets) == 2
    for widget in widgets:
        module, _, name = commands[widget.command].partition(":")
        cls = getattr(importlib.import_module(module), name)
        assert _get_widget_viewer_param(cls, widget.display_name) == "napari_viewer"


@pytest.mark.parametrize("ndim", [2, 3])
def test_table_row_centres_the_real_camera(ndim):
    from napari.components import ViewerModel

    viewer = ViewerModel()
    mask = two_object_mask()
    if ndim == 3:
        mask = np.stack([np.zeros_like(mask), mask, np.zeros_like(mask)])
    config = PipelineConfig(spacing=(2.0, 0.5) if ndim == 2 else (3.0, 2.0, 0.5))
    *_, (_, _, measured) = _stages.run(
        Mask("cells", mask), config, SKELETONIZE, FEATURES
    )
    for data in feature_layers("cells", measured.voxels, measured.data):
        viewer.add_layer(Layer.create(*data))
    viewer.dims.ndisplay = ndim
    explorer = FeatureExplorerWidget(viewer)
    explorer.table.selectRow(1)
    layer = explorer.layer
    assert layer.selected_data == {1}
    centre = layer.data[1].mean(axis=0) * layer.scale
    np.testing.assert_allclose(viewer.camera.center[-ndim:], centre)
    if ndim == 3:  # shown as slices, the view goes to the branch's slice
        viewer.dims.ndisplay = 2
        viewer.dims.set_point(0, 0)
        explorer.table.selectRow(2)
        assert viewer.dims.point[0] == pytest.approx(3.0)  # slice 1, spacing 3
    explorer.close()


def test_features_can_be_picked_once_docked(explorer):
    """napari docks the widget, which makes magicgui reset every choice list."""
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QApplication, QDockWidget, QMainWindow

    window, dock = QMainWindow(), QDockWidget()
    dock.setWidget(explorer.native)
    window.addDockWidget(Qt.RightDockWidgetArea, dock)
    window.show()
    QApplication.processEvents()
    assert explorer.feature_widget.value == "branch-distance"
    assert "tortuosity" in explorer.feature_widget.choices
    explorer.feature_widget.value = "tortuosity"
    assert "with tortuosity in" in explorer.count_label.value
    explorer.reset_choices()
    assert explorer.feature_widget.value == "tortuosity"
    explorer.native.setParent(None)  # the fixture closes it, not the window
    window.close()


def test_follows_renamed_and_removed_layers(explorer, viewer):
    layer = explorer.layer
    layer.name = "renamed"
    assert explorer.layer is layer
    viewer.layers.clear()
    assert explorer.layer is None
    assert explorer.feature_widget.choices == ()
    assert explorer._model.rowCount() == 0 and explorer.count_label.value == ""


def test_opened_before_there_are_branches(viewer):
    layers = list(viewer.layers)
    viewer.layers.clear()
    explorer = FeatureExplorerWidget(viewer)
    assert explorer.feature_widget.choices == ()
    for layer in layers:
        viewer.add_layer(layer)
    assert explorer.feature_widget.value == "branch-distance"
    explorer.close()
