"""A second widget for looking through measured branches (Reviewer 2).

The analysis widget makes the layers; this one explores them, so the first
stays uncluttered: a value range per feature that dims or hides the branches
outside it, a table of the branches whose rows select the branch in the
viewer, and loading of tables written earlier.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from magicgui.widgets import (
    ComboBox,
    Container,
    FloatRangeSlider,
    Label,
    PushButton,
    RadioButtons,
)
from napari.layers import Shapes
from napari.utils.notifications import show_error, show_info
from qtpy.QtCore import QAbstractTableModel, Qt
from qtpy.QtWidgets import QAbstractItemView, QFileDialog, QTableView

from napari_maskel.napari_layers import branch_layer_from_csv, node_layer_from_h5

DIM_ALPHA = 0.12
_SKIP_COLUMNS = ("object_id", "skeleton-id", "node-id-src", "node-id-dst", "branch_id")
_SKIP_PREFIXES = ("image-coord-", "coord-")


def is_branch_layer(layer) -> bool:
    """Whether *layer* holds measured branches (made by the plugin or loaded from a csv)."""
    return isinstance(layer, Shapes) and "branch-distance" in layer.features.columns


def feature_columns(table: pd.DataFrame) -> list[str]:
    """The numeric branch features worth a range: no ids and no coordinates."""
    return [
        c
        for c in table.columns
        if c not in _SKIP_COLUMNS
        and not c.startswith(_SKIP_PREFIXES)
        and pd.api.types.is_numeric_dtype(table[c])
        and np.isfinite(table[c].to_numpy(float)).any()
    ]


def in_range(values, low: float, high: float) -> np.ndarray:
    """Which *values* lie in [low, high]; NaN (unmeasured) never does."""
    values = np.asarray(values, dtype=float)
    with np.errstate(invalid="ignore"):
        return (values >= low) & (values <= high)


def faded_colors(colors: np.ndarray, inside: np.ndarray, hide: bool) -> np.ndarray:
    """*colors* (RGBA rows) opaque inside the range, dimmed or invisible outside it."""
    colors = np.array(colors, dtype=float, copy=True)
    colors[:, 3] = np.where(inside, 1.0, 0.0 if hide else DIM_ALPHA)
    return colors


class _TableModel(QAbstractTableModel):
    """A read-only view of a DataFrame, cheap for many rows."""

    def __init__(self, table: pd.DataFrame | None = None):
        super().__init__()
        self.table = pd.DataFrame() if table is None else table

    def set_table(self, table: pd.DataFrame) -> None:
        self.beginResetModel()
        self.table = table
        self.endResetModel()

    def rowCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.table)

    def columnCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.table.columns)

    def data(self, index, role=Qt.DisplayRole):
        if role != Qt.DisplayRole or not index.isValid():
            return None
        value = self.table.iat[index.row(), index.column()]
        if isinstance(value, float | np.floating):
            return "NA" if np.isnan(value) else f"{value:.4g}"
        return str(value)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal:
            return str(self.table.columns[section])
        return str(section)


class FeatureExplorerWidget(Container):
    """Explore the branches of a branch layer: value ranges, a table, and loading of tables."""

    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer
        self._shown = None  # the layer the table and the range belong to
        self.layer_widget = ComboBox(
            label="Branch layer",
            choices=self._layer_choices,
            nullable=False,
            tooltip="A branch layer made by Analyze mask or loaded from a "
            "*_branches.csv file below.",
        )
        self.feature_widget = ComboBox(
            label="Feature",
            # A callable: napari resets every choice list when it docks the widget
            choices=self._feature_choices,
            tooltip="The branch feature whose range is set below.",
        )
        self.range_widget = FloatRangeSlider(
            label="Range",
            min=0.0,
            max=1.0,
            value=(0.0, 1.0),
            tooltip="Branches with a value in this range stay as they are; "
            "the others are dimmed or hidden. Unmeasured (NA) values are "
            "outside every range.",
        )
        self.outside_widget = RadioButtons(
            label="Outside",
            choices=["dim", "hide"],
            value="dim",
            orientation="horizontal",
            tooltip="What happens to branches outside the range.",
        )
        self.count_label = Label(value="")
        self.reset_btn = PushButton(
            text="Show all branches",
            tooltip="Undo the range: every branch fully visible again.",
        )
        self.load_branches_btn = PushButton(
            text="Load branches csv...",
            tooltip="Show a written <name>_branches.csv again, as straight "
            "lines between each branch's end points, with all its columns.",
        )
        self.load_nodes_btn = PushButton(
            text="Load nodes h5...",
            tooltip="Show the branch and end nodes of a written <name>_nodes.h5 again.",
        )
        self._model = _TableModel()
        self.table = QTableView()
        self.table.setModel(self._model)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setSortingEnabled(False)
        self.table.setMinimumHeight(220)
        self.table.setToolTip("Click a row to select that branch in the viewer.")
        self.table.selectionModel().selectionChanged.connect(self._on_row_selected)

        self.extend(
            [
                self.layer_widget,
                self.feature_widget,
                self.range_widget,
                self.outside_widget,
                self.count_label,
                self.reset_btn,
            ]
        )
        self.native.layout().addWidget(self.table)
        for button in (self.load_branches_btn, self.load_nodes_btn):
            self.native.layout().addWidget(button.native)

        self.layer_widget.changed.connect(self._on_layer_changed)
        self.feature_widget.changed.connect(self._on_feature_changed)
        self.range_widget.changed.connect(self._apply_range)
        self.outside_widget.changed.connect(self._apply_range)
        self.reset_btn.clicked.connect(self._reset)
        self.load_branches_btn.clicked.connect(self._on_load_branches)
        self.load_nodes_btn.clicked.connect(self._on_load_nodes)
        events = getattr(getattr(napari_viewer, "layers", None), "events", None)
        if events is not None:
            for name in ("inserted", "removed", "renamed"):
                emitter = getattr(events, name, None)
                if emitter is not None:
                    emitter.connect(self._sync_layers)
        self._sync_layers()

    # ------------------------------------------------------------------

    def _layer_choices(self, *_) -> list[str]:
        layers = getattr(self.viewer, "layers", [])
        return [layer.name for layer in layers if is_branch_layer(layer)]

    @property
    def layer(self):
        name = self.layer_widget.value
        for layer in getattr(self.viewer, "layers", []):
            if layer.name == name and is_branch_layer(layer):
                return layer
        return None

    def _feature_choices(self, *_) -> list[str]:
        layer = self.layer
        return [] if layer is None else feature_columns(layer.features)

    def _sync_layers(self, *_) -> None:
        """Follow added, removed and renamed layers, staying on the shown one if it is left."""
        with self.layer_widget.changed.blocked():
            self.layer_widget.reset_choices()
            if any(layer is self._shown for layer in self.viewer.layers):
                self.layer_widget.value = self._shown.name
        if self.layer is not self._shown:
            self._on_layer_changed()

    def _on_layer_changed(self, *_) -> None:
        self._shown = layer = self.layer
        table = pd.DataFrame() if layer is None else layer.features
        self._model.set_table(table.reset_index(drop=True))
        previous = self.feature_widget.value
        with self.feature_widget.changed.blocked():
            self.feature_widget.reset_choices()
            choices = self.feature_widget.choices
            for feature in (previous, "branch-distance"):
                if feature in choices:
                    self.feature_widget.value = feature
                    break
        self._on_feature_changed()

    def _on_feature_changed(self, *_) -> None:
        layer, feature = self.layer, self.feature_widget.value
        if layer is None or feature is None:
            self.count_label.value = ""
            return
        values = layer.features[feature].to_numpy(float)
        values = values[np.isfinite(values)]
        low, high = float(values.min()), float(values.max())
        if high <= low:
            high = low + 1.0
        with self.range_widget.changed.blocked():
            self.range_widget.min, self.range_widget.max = low, high
            self.range_widget.step = (high - low) / 200
            self.range_widget.value = (low, high)
        self._apply_range()

    def _apply_range(self, *_) -> None:
        layer, feature = self.layer, self.feature_widget.value
        if layer is None or feature is None or not len(layer.data):
            return
        low, high = self.range_widget.value
        inside = in_range(layer.features[feature], low, high)
        layer.edge_color = faded_colors(
            layer.edge_color, inside, self.outside_widget.value == "hide"
        )
        self.count_label.value = (
            f"{int(inside.sum())} of {len(inside)} branches with {feature} "
            f"in {low:.3g}–{high:.3g}"
        )

    def _reset(self, *_) -> None:
        layer = self.layer
        if layer is None or not len(layer.data):
            return
        layer.edge_color = faded_colors(
            layer.edge_color, np.ones(len(layer.data), bool), hide=False
        )
        self._on_feature_changed()

    def _on_row_selected(self, *_) -> None:
        layer = self.layer
        rows = self.table.selectionModel().selectedRows()
        if layer is None or not rows:
            return
        row = rows[0].row()
        layer.selected_data = {row}
        layer.refresh()
        camera = getattr(self.viewer, "camera", None)
        if camera is not None:
            centre = np.asarray(layer.data[row], float).mean(axis=0) * layer.scale
            camera.center = tuple(centre[-len(camera.center) :])
            # In a sliced view, also go to the slice the branch is in
            dims = self.viewer.dims
            offset = dims.ndim - len(centre)
            for axis in dims.not_displayed:
                if axis >= offset:
                    dims.set_point(axis, centre[axis - offset])

    # ------------------------------------------------------------------

    def _add(self, layer_data) -> None:
        from napari.layers import Layer

        self.viewer.add_layer(Layer.create(*layer_data))

    def _on_load_branches(self, *_) -> None:
        path, _ = QFileDialog.getOpenFileName(
            None, "Load branches csv", "", "Branch tables (*_branches.csv);;CSV (*.csv)"
        )
        if path:
            self.load_branches(Path(path))

    def load_branches(self, path: Path) -> None:
        try:
            layer_data = branch_layer_from_csv(path)
        except (ValueError, OSError, KeyError) as e:
            show_error(f"Could not load {Path(path).name}: {e}")
            return
        self._add(layer_data)
        self.layer_widget.reset_choices()
        self.layer_widget.value = layer_data[1]["name"]
        show_info(
            "Branches are drawn as straight lines between their end points; "
            "load the *_voxels_post.h5 file in Analyze mask for their paths."
        )

    def _on_load_nodes(self, *_) -> None:
        path, _ = QFileDialog.getOpenFileName(
            None, "Load nodes h5", "", "Node files (*_nodes.h5);;HDF5 (*.h5)"
        )
        if path:
            self.load_nodes(Path(path))

    def load_nodes(self, path: Path) -> None:
        try:
            layer_data = node_layer_from_h5(path)
        except (ValueError, OSError, KeyError) as e:
            show_error(f"Could not load {Path(path).name}: {e}")
            return
        self._add(layer_data)
