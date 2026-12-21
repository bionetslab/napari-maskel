"""napari widget running maskel's three stages: skeletonize, clean up, measure.

Each stage has its own section with its own input, chosen by layer name:
stage 1 takes an input mask (a labels layer) and makes a skeleton layer,
stage 2 takes such a skeleton and makes a cleaned skeleton layer, and stage
3 measures a cleaned skeleton. A stage's Run button runs it and the stages
after it, which follow along to the new results.

Every run adds new layers, numbered napari-style (``cells_skeleton``,
``cells_skeleton [1]``, ...), so the results of different settings can be
compared side by side; with "Keep previous results" off a run replaces what
was made from the same input instead. Each section's status line names its
input, what that was made from, and how the newest output of the stage
differs from the current settings. The live preview of cleanup settings
updates one preview layer per input skeleton. Stages run in a worker thread
while a small wiggling biceps under the run button names the running stage
(see `_stage_indicator`).
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
from magicgui.widgets import (
    CheckBox,
    ComboBox,
    Container,
    FloatSpinBox,
    Label,
    LineEdit,
    PushButton,
    SpinBox,
)
from maskel.config import (
    COLORABLE_BRANCH_PROPERTIES,
    FeatureConfig,
    OutputConfig,
    PipelineConfig,
    PostprocessingConfig,
    PreprocessingConfig,
    load_pipeline_config,
    save_pipeline_config,
)
from maskel.io.tables import write_features
from maskel.io.voxels import write_skeleton_mask, write_skeleton_radii, write_voxels
from maskel.pipeline import POSTPROCESSED_SUFFIX, SKELETON_SUFFIX
from napari.layers import Labels, Layer, Shapes
from napari.utils.notifications import show_error, show_info
from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import QPixmap
from qtpy.QtWidgets import QFileDialog, QLabel, QSizePolicy
from superqt import QCollapsible

from napari_maskel import _batch, _stages
from napari_maskel._stage_indicator import IDLE, StageIndicator
from napari_maskel._stages import (
    FEATURES,
    POSTPROCESS,
    SKELETONIZE,
    STAGE_NAMES,
    STAGES,
    Mask,
    Result,
    settings_diff,
    stage_settings,
)
from napari_maskel.napari_layers import (
    CLEANED_SUFFIX,
    CLEANED_SUFFIXES,
    FEATURE_SUFFIXES,
    OUTPUT_METADATA_KEY,
    SKELETON_SUFFIXES,
    DisplayOptions,
    branch_edge_color,
    feature_layers,
    parse_spacing_input,
    shared_color_limits,
    skeleton_layers,
)
from napari_maskel.napari_layers import SKELETON_SUFFIX as SKELETON_LAYER_SUFFIX

_LOGO_PATH = Path(__file__).parent / "resources" / "logo.png"
_LOGO_DISPLAY_HEIGHT = 108

_BRAND_COLOR = "#CD53A1"
# Overrides napari's own (blue-accented) theme qss for just this widget's
# checkboxes and QCollapsible section headers. Set on the
# widget's own native container, so only maskel's controls are recolored.
_BRAND_STYLESHEET = f"""
QCheckBox::indicator:checked {{
    background-color: {_BRAND_COLOR};
    border: 1px solid {_BRAND_COLOR};
}}
QPushButton:checked {{
    background-color: {_BRAND_COLOR};
}}
"""

_RADIUS_REQUIRED_PROPS = {
    "mean_radius",
    "std_radius",
    "min_radius",
    "max_radius",
    "mean_diameter",
    "std_diameter",
    "min_diameter",
    "max_diameter",
    "volume",
    "surface_area",
}

# Delay after the last cleanup-setting change before the live preview runs
_LIVE_DELAY_MS = 300


# Layer metadata: which result a layer shows, and in which role
_RESULT_KEY = "maskel_result"
_ROLE_KEY = "maskel_role"
_PREVIEW_OF_KEY = "maskel_preview_of"
# Which part of a result a layer shows: its name suffix, e.g. "_branches"
_KIND_KEY = "maskel_kind"
_ROLES = ("skeleton", "cleaned", "features")


class MaskAnalysisWidget(Container):
    """Staged analysis widget."""

    _CONFIG_FILTER = "JSON Files (*.json);;All Files (*)"
    _VOXELS_FILTER = "maskel voxel lists (*_voxels.h5 *_voxels_post.h5);;HDF5 (*.h5)"

    def __init__(self, napari_viewer):
        super().__init__(scrollable=True)
        # napari's add_dock_widget always embeds `widget.native` verbatim,
        # but magicgui's own `.native` deliberately returns the *unwrapped*
        # content widget when scrollable=True. `.root_native_widget` is the
        # scroll-area wrapper; keep a handle to the real content widget (the
        # one with the actual child layout) for our own use below, since our
        # own `native` override shadows it.
        self._content_native = super().native
        self.viewer = napari_viewer
        self._output_dir: Path | None = None
        self._results: dict[int, Result] = {}
        self._masks: dict[str, Mask] = {}
        self._ids = itertools.count(1)
        self._run: dict = {}
        self._worker = None
        self._pending: tuple | None = None
        self._run_failed = False
        # Tests set this to False to run stages synchronously
        self._use_threads = True
        self._live_timer = QTimer()
        self._live_timer.setSingleShot(True)
        self._live_timer.setInterval(_LIVE_DELAY_MS)
        self._live_timer.timeout.connect(self._run_live_preview)
        self._setup_ui()
        self._connect_viewer()

    @property
    def native(self):
        """The widget napari should dock - the scroll-area wrapper, not the
        bare content widget (see the comment in ``__init__``)."""
        return self.root_native_widget

    @staticmethod
    def _build_logo_label() -> QLabel:
        """A small, left-aligned banner showing the maskel logo."""
        label = QLabel()
        pixmap = QPixmap(str(_LOGO_PATH))
        label.setPixmap(
            pixmap.scaledToHeight(_LOGO_DISPLAY_HEIGHT, Qt.SmoothTransformation)
        )
        label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        return label

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        self.stage_status_labels: dict[int, Label] = {}
        self.stage_run_buttons: dict[int, PushButton] = {}

        # ---------- stage 1: skeletonize ----------
        self.mask_widget = ComboBox(
            label="Input mask",
            choices=self._mask_choices,
            nullable=True,
            tooltip="The labels layer to skeletonize. Each label is skeletonized "
            "on its own, so touching objects stay apart.",
        )
        self.image_shape_label = Label(value="")
        self._prepare_wrapping_label(self.image_shape_label)
        self.spacing_widget = LineEdit(
            label="Input mask spacing",
            value="",
            tooltip="Physical size of a pixel/voxel of the input mask per axis, "
            "comma-separated (e.g. 1.0,0.5,0.5). Taken from the layer's scale; "
            "the skeleton layers are shown with this scale.",
        )
        self.spacing_warning = Label(value="")
        self._prepare_wrapping_label(self.spacing_warning)
        self.spacing_warning.visible = False
        self.fill_holes_widget = CheckBox(
            text="Fill holes in mask",
            tooltip="Fill enclosed background regions of each object before thinning.",
        )
        self.max_hole_size_widget = SpinBox(
            label="Max hole size (pixels)",
            min=0,
            max=10_000_000,
            step=100,
            enabled=False,
            tooltip="Only fill holes up to this many pixels/voxels (0 = any size).",
        )
        self.opening_radius_widget = SpinBox(
            label="Opening radius",
            min=0,
            max=20,
            tooltip="Remove thin protrusions and noise with a ball of this radius (0 = off).",
        )
        self.closing_radius_widget = SpinBox(
            label="Closing radius",
            min=0,
            max=20,
            tooltip="Close small gaps with a ball of this radius (0 = off).",
        )
        self.show_preprocessed_widget = CheckBox(
            text="Show preprocessed mask",
            enabled=False,
            tooltip="Add the mask as it is after preprocessing, i.e. what gets thinned.",
        )
        stage1_group = self._stage_group(
            SKELETONIZE,
            [
                self.mask_widget,
                self.image_shape_label,
                self.spacing_widget,
                self.spacing_warning,
                self.fill_holes_widget,
                self.max_hole_size_widget,
                self.opening_radius_widget,
                self.closing_radius_widget,
                self.show_preprocessed_widget,
            ],
        )

        # ---------- stage 2: cleanup ----------
        self.skeleton_widget = ComboBox(
            label="Input skeleton",
            choices=self._skeleton_choices,
            nullable=True,
            tooltip="A skeleton made by stage 1 or loaded from a *_voxels.h5 file.",
        )
        self.load_skeleton_btn = PushButton(text="Load saved skeleton...")
        self.load_skeleton_btn.tooltip = (
            "Open a *_voxels.h5 (continue at cleanup) or *_voxels_post.h5 "
            "(continue at measurements) written by maskel or this plugin."
        )
        self.junction_cleanup_widget = CheckBox(
            text="Skeleton junction cleanup",
            tooltip="Collapse small triangle/diamond artifacts at branch points "
            "into a single junction voxel.",
        )
        self.cleanup_threshold_widget = FloatSpinBox(
            label="Cleanup threshold factor",
            value=2.5,
            min=1.0,
            max=10.0,
            step=0.1,
            enabled=False,
            tooltip="How large a junction cycle may be, relative to the local "
            "radius, and still be collapsed.",
        )
        self.prune_spurs_widget = CheckBox(
            text="Prune skeleton spurs",
            tooltip="Remove short end branches, which are often thinning artifacts.",
        )
        self.min_spur_length_widget = FloatSpinBox(
            label="Min spur length",
            value=10.0,
            min=0.0,
            max=100_000.0,
            step=1.0,
            enabled=False,
            tooltip="End branches shorter than this (in spacing units) are removed.",
        )
        self.spur_iterations_widget = SpinBox(
            label="Spur iterations",
            value=1,
            min=1,
            max=100,
            enabled=False,
            tooltip="Pruning can turn a junction into a new short end branch; "
            "repeat it this many times.",
        )
        self.live_preview_widget = CheckBox(
            text="Live preview",
            value=True,
            tooltip="Re-run cleanup of the input skeleton whenever a cleanup "
            "setting changes, into one preview layer. Run cleanup to keep it.",
        )
        stage2_group = self._stage_group(
            POSTPROCESS,
            [
                self.skeleton_widget,
                self.load_skeleton_btn,
                self.junction_cleanup_widget,
                self.cleanup_threshold_widget,
                self.prune_spurs_widget,
                self.min_spur_length_widget,
                self.spur_iterations_widget,
                self.live_preview_widget,
            ],
        )

        # ---------- stage 3: measurements ----------
        self.cleaned_widget = ComboBox(
            label="Input cleaned skeleton",
            choices=self._cleaned_choices,
            nullable=True,
            tooltip="A cleaned skeleton made by stage 2 or loaded from a "
            "*_voxels_post.h5 file. Display and Export below refer to it too.",
        )
        self.include_fractal_widget = CheckBox(
            text="Fractal dimension",
            tooltip="Box-counting fractal dimension per object (isotropic spacing only).",
        )
        self.fractal_anisotropic_warning = Label(
            value="⚠️ Fractal dimension is invalid for anisotropic spacing "
            "and will be forced to 0.0"
        )
        self._prepare_wrapping_label(self.fractal_anisotropic_warning)
        self.fractal_anisotropic_warning.visible = False
        self.include_mask_radius_widget = CheckBox(
            text="Radius features",
            tooltip="Radius/diameter statistics, branch volume and surface area "
            "from the distance transform.",
        )
        self.longest_path_widget = CheckBox(
            text="Longest shortest path",
            tooltip="Per object, the longest of the shortest paths between two "
            "nodes along the skeleton (its graph diameter). Shown as a path "
            "layer with “Show longest path”.",
        )
        self.intensity_widget = ComboBox(
            label="Intensity image",
            choices=self._intensity_choices,
            nullable=True,
            tooltip="Optional image layer of the mask's shape (e.g. the raw "
            "microscopy image). Its mean and standard deviation along every "
            "branch and object are measured (mean_intensity, std_intensity); "
            "without it, these columns are NA.",
        )
        stage3_group = self._stage_group(
            FEATURES,
            [
                self.cleaned_widget,
                self.include_fractal_widget,
                self.fractal_anisotropic_warning,
                self.include_mask_radius_widget,
                self.longest_path_widget,
                self.intensity_widget,
            ],
        )

        # ---------- display (no re-run needed) ----------
        self.show_branches_widget = CheckBox(
            text="Show branches",
            value=True,
            tooltip="Every branch as a line, coloured by the feature chosen below.",
        )
        self.branch_color_widget = ComboBox(
            label="Branch color by",
            choices=COLORABLE_BRANCH_PROPERTIES,
            value="tortuosity",
            tooltip="The branch feature that colours the branches. All branch "
            "layers share one colour range, so their colours can be compared.",
        )
        self.branch_color_warning = Label(value="⚠️ Requires radius features")
        self.branch_color_warning.visible = False
        self.extract_branch_text_widget = CheckBox(
            text="Add branch labels",
            tooltip="Write each branch's value of the colour feature next to it.",
        )
        self.show_nodes_widget = CheckBox(
            text="Show branch and end nodes",
            tooltip="Points at junctions and end points, coloured by degree.",
        )
        self.show_summary_widget = CheckBox(
            text="Show object summaries",
            value=True,
            tooltip="One point per object carrying its object-level features.",
        )
        self.show_radius_widget = CheckBox(
            text="Show radius on skeleton",
            enabled=False,
            tooltip="Needs radius features.",
        )
        self.show_longest_path_widget = CheckBox(
            text="Show longest path",
            enabled=False,
            tooltip="The longest shortest path of every object as a path layer. "
            "Needs “Longest shortest path” in Measurements.",
        )
        display_group = Container(
            widgets=[
                self.show_branches_widget,
                self.branch_color_widget,
                self.branch_color_warning,
                self.extract_branch_text_widget,
                self.show_nodes_widget,
                self.show_summary_widget,
                self.show_radius_widget,
                self.show_longest_path_widget,
            ]
        )

        # ---------- export ----------
        self.write_summary_csv_widget = CheckBox(
            text="Summary csv",
            value=True,
            tooltip="<name>_summary.csv: one row of object-level features per object.",
        )
        self.write_branch_csv_widget = CheckBox(
            text="Branch csv",
            tooltip="<name>_branches.csv: one row per branch, with its end points "
            "in image and physical coordinates.",
        )
        self.write_node_h5_widget = CheckBox(
            text="Nodes (.h5)",
            tooltip="<name>_nodes.h5: every skeleton voxel with its degree and "
            "scaled coordinates.",
        )
        self.write_skeleton_masks_widget = CheckBox(
            text="Skeleton masks (.h5)",
            tooltip="The skeletons as labels images of the input's shape.",
        )
        self.write_skeleton_radii_widget = CheckBox(
            text="Skeleton radii (.h5)",
            tooltip="An image of the input's shape holding the radius at every "
            "skeleton voxel.",
        )
        self.write_graphml_widget = CheckBox(
            text="Graph (.graphml)",
            tooltip="The skeleton graph of every object, for Gephi, Cytoscape "
            "or networkx.",
        )
        self.write_networkx_graph_widget = CheckBox(
            text="networkx graph (.pkl)",
            tooltip="The skeleton graphs as pickled networkx graphs, for Python.",
        )
        self._write_option_widgets = (
            self.write_summary_csv_widget,
            self.write_branch_csv_widget,
            self.write_node_h5_widget,
            self.write_skeleton_masks_widget,
            self.write_skeleton_radii_widget,
            self.write_graphml_widget,
            self.write_networkx_graph_widget,
        )
        self.select_outdir_btn = PushButton(
            text="Select output directory...",
            tooltip="The folder that Write results writes to.",
        )
        self.output_dir_warning = Label(value="⚠️ Please select output directory")
        self.output_dir_warning.visible = False
        self.export_btn = PushButton(text="Write results")
        self.export_btn.tooltip = (
            "Write the voxel lists (always) and the selected tables of the input "
            "cleaned skeleton chosen under Measurements."
        )
        export_group = Container(
            widgets=[
                *self._write_option_widgets,
                self.select_outdir_btn,
                self.output_dir_warning,
                self.export_btn,
            ]
        )

        # ---------- recipe ----------
        self.load_btn = PushButton(
            text="Load recipe",
            tooltip="Set every setting from a recipe (.json) saved here or used "
            "with the maskel command line.",
        )
        self.save_btn = PushButton(
            text="Save recipe",
            tooltip="Save every setting as a recipe (.json), to rerun it here or "
            "with `maskel run --config` on many files.",
        )
        self.run_folder_btn = PushButton(
            text="Run recipe on a folder...",
            tooltip="Run all 3 stages with the current settings on every image "
            "in a folder (as `maskel run` does), writing the outputs ticked "
            "under Export to an output folder. Nothing is added to the viewer.",
        )
        config_group = Container(
            widgets=[self.load_btn, self.save_btn, self.run_folder_btn]
        )

        # ---------- logo + run all + the running stage ----------
        self.logo = self._build_logo_label()
        self.stage_indicator = StageIndicator()
        self.run_all_btn = PushButton(text="Run all 3 stages")
        self.run_all_btn.tooltip = "Skeletonize, clean up and measure the input mask."
        self.keep_previous_widget = CheckBox(
            text="Keep previous results",
            value=True,
            tooltip="On: every run adds new, numbered layers, so results of "
            "different settings can be compared. Off: a run replaces the layers "
            "made before from the same input.",
        )

        self._wire_signals()

        # ---------- assemble ----------
        # self.append() inserts at a position computed from magicgui's own
        # internal widget count, and QCollapsible is a raw Qt widget outside
        # that bookkeeping - mixing the two desyncs the count. So every
        # group goes straight into the content widget's real Qt layout.
        content_layout = self._content_native.layout()
        content_layout.addWidget(self.logo)
        content_layout.addWidget(self.run_all_btn.native)
        content_layout.addWidget(self.stage_indicator)
        content_layout.addWidget(self.keep_previous_widget.native)
        self._collapsibles = {}
        for key, group, title in (
            ("stage0", stage1_group, f"1 · {STAGE_NAMES[SKELETONIZE]}"),
            ("stage1", stage2_group, f"2 · {STAGE_NAMES[POSTPROCESS]}"),
            ("stage2", stage3_group, f"3 · {STAGE_NAMES[FEATURES]}"),
            ("display", display_group, "Display"),
            ("export", export_group, "Export"),
            ("recipe", config_group, "Recipe"),
        ):
            self._collapsibles[key] = self._make_collapsible(group, title)
            content_layout.addWidget(self._collapsibles[key])
        self._content_native.setStyleSheet(_BRAND_STYLESHEET)

        self._on_mask_changed()
        self._update_enabled_states()
        self._update_output_dir_controls()

    def _stage_group(self, stage: int, widgets: list) -> Container:
        """A stage's input and settings, followed by its status line and Run button."""
        status = Label(value="")
        self._prepare_wrapping_label(status)
        button = PushButton(text=f"Run from {STAGE_NAMES[stage].lower()}")
        button.tooltip = (
            f"Run {STAGE_NAMES[stage].lower()} on this section's input, then "
            "the stages after it."
        )
        button.clicked.connect(lambda *_: self._on_run(stage))
        self.stage_status_labels[stage] = status
        self.stage_run_buttons[stage] = button
        return Container(widgets=[*widgets, status, button])

    def _wire_signals(self) -> None:
        self.mask_widget.changed.connect(self._on_mask_changed)
        self.skeleton_widget.changed.connect(self._refresh_status)
        self.cleaned_widget.changed.connect(self._refresh_status)
        self.cleaned_widget.changed.connect(self._update_enabled_states)
        self.spacing_widget.changed.connect(self._update_spacing_warning)
        self.load_skeleton_btn.clicked.connect(self._on_load_skeleton)

        settings = [
            self.spacing_widget,
            self.fill_holes_widget,
            self.max_hole_size_widget,
            self.opening_radius_widget,
            self.closing_radius_widget,
            self.junction_cleanup_widget,
            self.cleanup_threshold_widget,
            self.prune_spurs_widget,
            self.min_spur_length_widget,
            self.spur_iterations_widget,
            self.include_fractal_widget,
            self.include_mask_radius_widget,
            self.longest_path_widget,
            self.intensity_widget,
        ]
        for widget in settings:
            widget.changed.connect(self._update_enabled_states)
            widget.changed.connect(self._refresh_status)

        for widget in (
            self.junction_cleanup_widget,
            self.cleanup_threshold_widget,
            self.prune_spurs_widget,
            self.min_spur_length_widget,
            self.spur_iterations_widget,
        ):
            widget.changed.connect(self._schedule_live_preview)

        self.show_preprocessed_widget.changed.connect(self._render_mask_skeleton)
        for widget in (
            self.show_branches_widget,
            self.extract_branch_text_widget,
            self.show_nodes_widget,
            self.show_summary_widget,
            self.show_radius_widget,
            self.show_longest_path_widget,
        ):
            widget.changed.connect(self._update_enabled_states)
            widget.changed.connect(self._render_selected_features)
        self.branch_color_widget.changed.connect(self._update_enabled_states)
        self.branch_color_widget.changed.connect(self._recolor_branch_layers)

        for widget in self._write_option_widgets:
            widget.changed.connect(self._update_output_dir_controls)
        self.select_outdir_btn.clicked.connect(self._on_select_output_dir)
        self.export_btn.clicked.connect(self._on_export)
        self.load_btn.clicked.connect(self._on_load_config)
        self.save_btn.clicked.connect(self._on_save_config)
        self.run_folder_btn.clicked.connect(self._on_run_folder)
        self.run_all_btn.clicked.connect(lambda *_: self._on_run(SKELETONIZE))

    def _connect_viewer(self) -> None:
        """Keep the input mask list in sync with the viewer's labels layers."""
        events = getattr(getattr(self.viewer, "layers", None), "events", None)
        if events is None:
            return
        for name in ("inserted", "removed", "renamed"):
            emitter = getattr(events, name, None)
            if emitter is not None:
                try:
                    emitter.connect(self._reset_input_choices)
                except (TypeError, AttributeError):
                    pass

    @staticmethod
    def _make_collapsible(group: Container, title: str) -> QCollapsible:
        """Wrap a magicgui ``Container`` in a ``QCollapsible``, expanded by default."""
        collapsible = QCollapsible(title=title)
        collapsible.addWidget(group.native)
        collapsible.expand(animate=False)
        return collapsible

    @staticmethod
    def _prepare_wrapping_label(label: Label) -> None:
        """Let a magicgui ``Label`` wrap and shrink instead of growing its
        parent to fit a long one-line message (magicgui hard-codes a Fixed
        size policy on labels)."""
        native = label.native
        native.setWordWrap(True)
        native.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        native.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)

    # ------------------------------------------------------------------
    # Inputs and results
    # ------------------------------------------------------------------

    def _all_layers(self) -> list:
        layers = getattr(self.viewer, "layers", None)
        if layers is None:
            return []
        try:
            return list(layers)
        except TypeError:
            return []

    def _input_layers(self) -> list:
        """The viewer's labels layers that are masks, i.e. not made by this plugin."""
        return [
            layer
            for layer in self._all_layers()
            if isinstance(layer, Labels)
            and not layer.metadata.get(OUTPUT_METADATA_KEY, False)
        ]

    def _result_layers(self, stage: int) -> list:
        """The layers showing a result of *stage* (the skeleton or cleaned skeleton itself)."""
        return [
            layer
            for layer in self._all_layers()
            if layer.metadata.get(_ROLE_KEY) == _ROLES[stage]
            and layer.metadata.get(_RESULT_KEY) in self._results
        ]

    def _mask_choices(self, *_) -> list[str]:
        return [layer.name for layer in self._input_layers()]

    def _skeleton_choices(self, *_) -> list[tuple[str, int]]:
        return [
            (l.name, l.metadata[_RESULT_KEY]) for l in self._result_layers(SKELETONIZE)
        ]

    def _intensity_choices(self, *_) -> list[str]:
        """Image layers that can be measured along the skeleton."""
        from napari.layers import Image

        return [l.name for l in self._all_layers() if isinstance(l, Image)]

    def _current_intensity(self) -> Mask | None:
        name = self.intensity_widget.value
        layer = next((l for l in self._all_layers() if l.name == name), None)
        if layer is None:
            return None
        return Mask(name, np.asarray(layer.data))

    def _cleaned_choices(self, *_) -> list[tuple[str, int]]:
        return [
            (l.name, l.metadata[_RESULT_KEY]) for l in self._result_layers(POSTPROCESS)
        ]

    def _stage_input_widget(self, stage: int) -> ComboBox:
        return (self.mask_widget, self.skeleton_widget, self.cleaned_widget)[stage]

    def _reset_input_choices(self, *_) -> None:
        for stage in STAGES:
            self._stage_input_widget(stage).reset_choices()
        self.intensity_widget.reset_choices()
        self._refresh_status()

    def _input_layer(self, name: str | None):
        for layer in self._input_layers():
            if layer.name == name:
                return layer
        return None

    def _current_mask(self) -> Mask | None:
        """The selected input mask, as the same `Mask` while its layer keeps its data."""
        name = self.mask_widget.value
        layer = self._input_layer(name)
        if layer is None:
            return None
        mask = self._masks.get(name)
        if mask is None or mask.image is not layer.data:
            mask = Mask(name, layer.data)
            self._masks[name] = mask
        return mask

    def _stage_source(self, stage: int) -> Mask | Result | None:
        """What *stage* runs on: the selected mask, skeleton or cleaned skeleton."""
        if stage == SKELETONIZE:
            return self._current_mask()
        key = self._stage_input_widget(stage).value
        return self._results.get(key) if key is not None else None

    def _select(self, stage: int, result: Result) -> None:
        """Make *result* the input of *stage*."""
        widget = self._stage_input_widget(stage)
        widget.reset_choices()
        key = result.meta.get("id")
        if key in [value for value in widget.choices if value is not None]:
            widget.value = key

    def _latest_from(self, source, stage: int) -> Result | None:
        """The newest kept result of *stage* that was made from *source*."""
        return next(
            (
                r
                for r in reversed(self._results.values())
                if r.stage == stage
                and r.parent is source
                and not r.meta.get("replaced")
            ),
            None,
        )

    def _name_of(self, thing) -> str:
        """The current layer name of a mask or result (layers can be renamed)."""
        if isinstance(thing, Mask):
            return thing.name
        if thing.stage == FEATURES:
            return f"measurements {thing.meta.get('name', '')}".strip()
        for layer in self._result_layers(thing.stage):
            if layer.metadata.get(_RESULT_KEY) == thing.meta.get("id"):
                return layer.name
        return thing.meta.get("name", "?")

    def _on_mask_changed(self, *_) -> None:
        layer = self._input_layer(self.mask_widget.value)
        if layer is not None:
            self.image_shape_label.value = (
                f"Shape: {layer.data.shape} (enter the spacing in this axis order)"
            )
            scale = getattr(layer, "scale", None)
            if scale is not None:
                self.spacing_widget.value = ",".join(f"{s:g}" for s in scale)
        else:
            self.image_shape_label.value = ""
        self._update_spacing_warning()
        self._update_enabled_states()
        self._refresh_status()

    def _mask_ndim(self) -> int | None:
        layer = self._input_layer(self.mask_widget.value)
        return None if layer is None else layer.data.ndim

    def _update_spacing_warning(self, *_) -> None:
        ndim = self._mask_ndim()
        if ndim is None:
            self.spacing_warning.visible = False
            return
        _, error = parse_spacing_input(self.spacing_widget.value, ndim)
        self.spacing_warning.value = f"⚠️ {error}" if error else ""
        self.spacing_warning.visible = error is not None

    # ------------------------------------------------------------------
    # Config get / set
    # ------------------------------------------------------------------

    def _get_current_spacing(self) -> tuple[float, ...] | None:
        ndim = self._mask_ndim()
        if ndim is None:
            return None
        spacing, _ = parse_spacing_input(self.spacing_widget.value, ndim)
        return spacing

    def _get_current_pipeline_config(self) -> PipelineConfig:
        return PipelineConfig(
            spacing=self._get_current_spacing(),
            preprocessing=PreprocessingConfig(
                fill_holes=self.fill_holes_widget.value,
                max_hole_size=self.max_hole_size_widget.value,
                opening_radius=self.opening_radius_widget.value,
                closing_radius=self.closing_radius_widget.value,
                show_preprocessed=self.show_preprocessed_widget.value,
            ),
            postprocessing=PostprocessingConfig(
                junction_cleanup=self.junction_cleanup_widget.value,
                cleanup_threshold_factor=self.cleanup_threshold_widget.value,
                prune_spurs=self.prune_spurs_widget.value,
                min_spur_length=self.min_spur_length_widget.value,
                spur_iterations=self.spur_iterations_widget.value,
            ),
            feature_extraction=FeatureConfig(
                fractal_dimension=self.include_fractal_widget.value,
                radius_features=self.include_mask_radius_widget.value,
                longest_shortest_path=self.longest_path_widget.value,
                branch_color_property=self.branch_color_widget.value,
                branch_text=self.extract_branch_text_widget.value,
            ),
            output=OutputConfig(
                write_skeleton_masks=self.write_skeleton_masks_widget.value,
                write_skeleton_radii=self.write_skeleton_radii_widget.value,
                write_node_h5=self.write_node_h5_widget.value,
                write_branch_csv=self.write_branch_csv_widget.value,
                write_summary_csv=self.write_summary_csv_widget.value,
                write_graphml=self.write_graphml_widget.value,
                write_networkx_graph=self.write_networkx_graph_widget.value,
            ),
        )

    def _set_pipeline_config(
        self, config: PipelineConfig, *, stages: tuple[int, ...] = STAGES
    ) -> None:
        """Set the widgets from *config*: the settings of *stages*, plus display and output."""
        # Change settings without a live preview firing for every widget
        live = self.live_preview_widget.value
        self.live_preview_widget.value = False
        try:
            if SKELETONIZE in stages:
                if config.spacing is not None:
                    self.spacing_widget.value = ",".join(
                        f"{s:g}" for s in config.spacing
                    )
                p = config.preprocessing
                self.fill_holes_widget.value = p.fill_holes
                self.max_hole_size_widget.value = p.max_hole_size
                self.opening_radius_widget.value = p.opening_radius
                self.closing_radius_widget.value = p.closing_radius
                self.show_preprocessed_widget.value = p.show_preprocessed
            if POSTPROCESS in stages:
                c = config.postprocessing
                self.junction_cleanup_widget.value = c.junction_cleanup
                self.cleanup_threshold_widget.value = c.cleanup_threshold_factor
                self.prune_spurs_widget.value = c.prune_spurs
                self.min_spur_length_widget.value = c.min_spur_length
                self.spur_iterations_widget.value = c.spur_iterations
            f = config.feature_extraction
            if FEATURES in stages:
                self.include_fractal_widget.value = f.fractal_dimension
                self.include_mask_radius_widget.value = f.radius_features
                self.longest_path_widget.value = f.longest_shortest_path
            self.branch_color_widget.value = f.branch_color_property
            self.extract_branch_text_widget.value = f.branch_text
            o = config.output
            self.write_skeleton_masks_widget.value = o.write_skeleton_masks
            self.write_skeleton_radii_widget.value = o.write_skeleton_radii
            self.write_node_h5_widget.value = o.write_node_h5
            self.write_branch_csv_widget.value = o.write_branch_csv
            self.write_summary_csv_widget.value = o.write_summary_csv
            self.write_graphml_widget.value = o.write_graphml
            self.write_networkx_graph_widget.value = o.write_networkx_graph
        finally:
            self._live_timer.stop()
            self.live_preview_widget.value = live
        self._update_enabled_states()
        self._update_output_dir_controls()
        self._refresh_status()

    def _display_options(self) -> DisplayOptions:
        return DisplayOptions(
            branches=self.show_branches_widget.value,
            branch_color_property=self.branch_color_widget.value,
            branch_text=self.extract_branch_text_widget.value,
            nodes=self.show_nodes_widget.value,
            summary=self.show_summary_widget.value,
            radius=self.show_radius_widget.value,
            longest_path=self.show_longest_path_widget.value,
        )

    # ------------------------------------------------------------------
    # Dependent widgets and status
    # ------------------------------------------------------------------

    def _update_enabled_states(self, *_) -> None:
        """Enable each setting only while the setting it refines is on."""
        self.max_hole_size_widget.enabled = self.fill_holes_widget.value
        preprocessing_active = (
            self.fill_holes_widget.value
            or self.opening_radius_widget.value > 0
            or self.closing_radius_widget.value > 0
        )
        self.show_preprocessed_widget.enabled = preprocessing_active
        if not preprocessing_active:
            self.show_preprocessed_widget.value = False
        self.cleanup_threshold_widget.enabled = self.junction_cleanup_widget.value
        self.min_spur_length_widget.enabled = self.prune_spurs_widget.value
        self.spur_iterations_widget.enabled = self.prune_spurs_widget.value

        # Fractal dimension is measured on the cleaned skeleton, in its own spacing
        source = self._stage_source(FEATURES)
        spacing = (
            source.data.spacing
            if isinstance(source, Result)
            else self._get_current_spacing()
        )
        anisotropic = spacing is not None and len(set(spacing)) > 1
        self.fractal_anisotropic_warning.visible = (
            self.include_fractal_widget.value and anisotropic
        )

        radius_on = self.include_mask_radius_widget.value
        self.show_radius_widget.enabled = radius_on
        if not radius_on:
            self.show_radius_widget.value = False
        path_on = self.longest_path_widget.value
        self.show_longest_path_widget.enabled = path_on
        if not path_on:
            self.show_longest_path_widget.value = False
        self.branch_color_widget.enabled = self.show_branches_widget.value
        self.extract_branch_text_widget.enabled = self.show_branches_widget.value
        self.branch_color_warning.visible = (
            self.branch_color_widget.value in _RADIUS_REQUIRED_PROPS and not radius_on
        )

    def _origin_text(self, result: Result) -> str:
        if result.source_file is not None:
            return f"loaded from {result.source_file.name}"
        return f"made from {self._name_of(result.parent)}"

    def _status_text(self, stage: int, source, config) -> str:
        """What *stage*'s input is, and how its newest output compares with the current settings."""
        if source is None:
            return (
                "Select an input mask."
                if stage == SKELETONIZE
                else f"Select an input, or run {STAGE_NAMES[stage - 1].lower()} first."
            )
        lines = []
        if isinstance(source, Result):
            lines.append(f"Input {self._name_of(source)}: {self._origin_text(source)}.")
        latest = self._latest_from(source, stage)
        if latest is None:
            lines.append(f"Nothing made from {self._name_of(source)} yet.")
        else:
            diff = settings_diff(
                latest.settings, self._stage_settings_now(config, stage)
            )
            name = self._name_of(latest)
            if diff:
                lines.append(
                    f"Newest: {name}, made with other settings ({'; '.join(diff)})."
                )
            else:
                lines.append(f"Newest: {name}, made with the current settings.")
        return "\n".join(lines)

    def _stage_settings_now(self, config: PipelineConfig, stage: int) -> dict:
        """*stage*'s settings as a run would use them now, including the intensity image."""
        settings = stage_settings(config, stage)
        if stage == FEATURES:
            settings["intensity_image"] = self.intensity_widget.value
        return settings

    def _refresh_status(self, *_) -> None:
        """Show, per stage, its input and how its newest output compares with the settings."""
        config = self._get_current_pipeline_config()
        for stage in STAGES:
            source = self._stage_source(stage)
            self.stage_status_labels[stage].value = self._status_text(
                stage, source, config
            )
            self.stage_run_buttons[stage].enabled = source is not None
        self.run_all_btn.enabled = self.stage_run_buttons[SKELETONIZE].enabled

    def _update_output_dir_controls(self, *_) -> None:
        """Writing needs an output directory; the voxel lists are always written."""
        self.output_dir_warning.visible = self._output_dir is None
        self.export_btn.enabled = self._output_dir is not None

    # ------------------------------------------------------------------
    # Running stages
    # ------------------------------------------------------------------

    def _on_run(self, stage: int) -> None:
        """Run *stage* on its selected input, then every later stage."""
        source = self._stage_source(stage)
        if source is None:
            show_info(self._status_text(stage, None, None))
            return
        if stage == SKELETONIZE:
            _, error = parse_spacing_input(self.spacing_widget.value, self._mask_ndim())
            if error:
                show_error(f"Fix the input mask spacing first: {error}")
                return
        config = self._get_current_pipeline_config()
        if stage == SKELETONIZE:
            self._apply_spacing_to_input(source.name, config.spacing)
        self._start(source, config, stage, FEATURES, preview=False)

    def _apply_spacing_to_input(self, name: str, spacing) -> None:
        """Give the input mask the entered spacing as its scale if it has none (Reviewer 2)."""
        layer = self._input_layer(name)
        if layer is None or spacing is None:
            return
        scale = tuple(float(s) for s in getattr(layer, "scale", ()))
        if scale and all(s == 1.0 for s in scale) and tuple(spacing) != scale:
            layer.scale = tuple(spacing)
            show_info(f"Set the scale of '{name}' to the spacing {tuple(spacing)}.")

    def _schedule_live_preview(self, *_) -> None:
        if self.live_preview_widget.value:
            self._live_timer.start()

    def _run_live_preview(self) -> None:
        """Clean up the selected input skeleton into its single preview layer."""
        source = self._stage_source(POSTPROCESS)
        if source is None:
            return
        config = self._get_current_pipeline_config()
        self._start(source, config, POSTPROCESS, POSTPROCESS, preview=True)

    def _start(self, source, config, start: int, stop: int, *, preview: bool) -> None:
        """Run stages *start*..*stop* from *source*, in a worker thread unless disabled."""
        if self._worker is not None:
            # One run at a time: remember only the latest request
            self._pending = (source, config, start, stop, preview)
            return

        if not preview:
            self.stage_indicator.set_phase(start)
        self._run = {
            "start": start,
            "current": start,
            "source": source,
            "preview": preview,
            # with "Keep previous results" off: old result -> its replacement
            "replace": not preview and not self.keep_previous_widget.value,
            "replaced": {},
        }
        self._run_failed = False

        intensity = self._current_intensity() if stop >= FEATURES else None

        def events():
            yield from _stages.run(
                source, config, start, stop, intensity=intensity, progress=not preview
            )

        if not self._use_threads:
            self._worker = "sync"
            try:
                for event in events():
                    self._on_stage_event(event)
            except (ValueError, RuntimeError, OSError) as e:
                self._on_run_error(e)
            finally:
                self._on_run_finished()
            return

        from napari.qt.threading import create_worker

        worker = create_worker(events, _start_thread=False)
        worker.yielded.connect(self._on_stage_event)
        worker.errored.connect(self._on_run_error)
        worker.finished.connect(self._on_run_finished)
        self._worker = worker
        worker.start()

    def _on_stage_event(self, event) -> None:
        kind, stage, result = event
        run = self._run
        if kind == "progress":
            if not run["preview"]:
                self.stage_indicator.set_progress(*result)
            return
        if kind == "started":
            run["current"] = stage
            if not run["preview"]:
                self.stage_indicator.set_phase(stage)
            return
        if run["preview"]:
            self._show_preview(result)
            return
        self._add_result(result)
        # The next stage's input follows the new result
        if stage < FEATURES:
            self._select(stage + 1, result)
        self._refresh_status()

    def _on_run_error(self, error: Exception) -> None:
        self._run_failed = True
        show_error(f"Run failed: {error}")

    def _on_run_finished(self, *_) -> None:
        self._worker = None
        if not self._run.get("preview"):
            self.stage_indicator.set_phase(IDLE)
        self._refresh_status()
        if self._pending is not None:
            pending, self._pending = self._pending, None
            source, config, start, stop, preview = pending
            self._start(source, config, start, stop, preview=preview)

    # ------------------------------------------------------------------
    # Results and their layers
    # ------------------------------------------------------------------

    def _add_result(self, result: Result) -> None:
        """Register *result* and show it as new layers - or, when replacing, in the old ones."""
        run = self._run
        old = None
        if run["replace"]:
            # Replace what the same input made before (or what the replaced
            # input made, further down a chain)
            parent = result.parent
            for candidate_parent in (
                parent,
                *[o for o, n in run["replaced"].items() if n is parent],
            ):
                old = self._latest_from(candidate_parent, result.stage)
                if old is not None:
                    break
        result.meta["id"] = next(self._ids)
        if old is not None:
            old.meta["replaced"] = True
            run["replaced"][old] = result
            self._remove_result_layers(old)
            del self._results[old.meta["id"]]
            result.meta["number"] = old.meta.get("number", 0)
        self._results[result.meta["id"]] = result
        if result.stage == POSTPROCESS and isinstance(result.parent, Result):
            self._remove_preview(result.parent)
        self._render_result(result)

    def _base_names(self, result: Result) -> list[str]:
        """The unnumbered names of every layer *result* may show as."""
        if result.stage == SKELETONIZE:
            return [result.mask_name + s for s in SKELETON_SUFFIXES]
        if result.stage == POSTPROCESS:
            return [result.mask_name + s for s in CLEANED_SUFFIXES]
        return [result.mask_name + s for s in FEATURE_SUFFIXES]

    def _number_for(self, result: Result) -> int:
        """The smallest number whose names are all still free (0 = no number)."""
        taken = {layer.name for layer in self._all_layers()}
        k = 0
        while any(_numbered(name, k) in taken for name in self._base_names(result)):
            k += 1
        return k

    def _render_result(self, result: Result) -> None:
        """Show *result* as layers: the result itself plus the extras the Display settings ask for.

        Extras switched off are not built now; `_apply_display` builds them
        the first time they are switched on, and after that only shows or
        hides them.
        """
        if "number" not in result.meta:
            result.meta["number"] = self._number_for(result)
        if result.stage == SKELETONIZE:
            preprocessed = (
                result.preprocessed if self.show_preprocessed_widget.value else None
            )
            made = skeleton_layers(result.mask_name, result.data, preprocessed)
        elif result.stage == POSTPROCESS:
            made = skeleton_layers(result.mask_name, result.data, suffix=CLEANED_SUFFIX)
        else:
            made = feature_layers(
                result.mask_name, result.voxels, result.data, self._display_options()
            )
        result.meta["name"] = (
            _numbered(result.mask_name, result.meta["number"])
            if result.stage == FEATURES
            else self._main_name(result)
        )
        self._add_layers(result, made)

    def _main_name(self, result: Result) -> str:
        suffix = (SKELETON_LAYER_SUFFIX, CLEANED_SUFFIX, "")[result.stage]
        return _numbered(result.mask_name + suffix, result.meta["number"])

    def _add_layers(self, result: Result, made) -> None:
        """Number *made* like *result*, tag it with the result and its kind, and add or update it."""
        k = result.meta["number"]
        main = self._main_name(result)
        for data, meta, layer_type in made:
            kind = meta["name"].removeprefix(result.mask_name)
            meta["name"] = _numbered(meta["name"], k)
            meta["metadata"] = {
                **meta.get("metadata", {}),
                _RESULT_KEY: result.meta["id"],
                _ROLE_KEY: _ROLES[result.stage] if meta["name"] == main else "extra",
                _KIND_KEY: kind,
            }
            try:
                self._upsert_layer(data, meta, layer_type)
            except Exception as e:  # noqa: BLE001
                show_info(f"Failed to add layer {meta.get('name', '<unnamed>')}: {e}")
        if any(
            meta["metadata"][_KIND_KEY].endswith("_branches") for _, meta, _ in made
        ):
            self._recolor_branch_layers()  # keep all branch layers on one color scale

    def _layer_of_kind(self, result: Result, kind: str):
        return next(
            (
                layer
                for layer in self._all_layers()
                if layer.metadata.get(_RESULT_KEY) == result.meta.get("id")
                and layer.metadata.get(_KIND_KEY) == kind
            ),
            None,
        )

    def _apply_display(self, result: Result, wanted: dict[str, bool], build) -> None:
        """Show the extras of *result* that are *wanted* and hide the others.

        An extra that is wanted but was never built is built by ``build(kinds)``,
        which returns layer data tuples for (at least) those kinds.
        """
        missing = []
        for kind, show in wanted.items():
            layer = self._layer_of_kind(result, kind)
            if layer is not None:
                layer.visible = show
            elif show:
                missing.append(kind)
        if missing:
            made = [
                t
                for t in build(missing)
                if t[1]["name"].removeprefix(result.mask_name) in missing
            ]
            self._add_layers(result, made)

    def _remove_result_layers(self, result: Result) -> None:
        for layer in self._all_layers():
            if layer.metadata.get(_RESULT_KEY) == result.meta.get("id"):
                self.viewer.layers.remove(layer)

    def _preview_name(self, source: Result) -> str:
        return f"{self._name_of(source)} cleanup preview"

    def _show_preview(self, result: Result) -> None:
        """Show a live-preview cleanup in the one preview layer of its input skeleton."""
        name = self._preview_name(result.parent)
        (data, meta, layer_type), *_ = skeleton_layers(
            result.mask_name, result.data, suffix=CLEANED_SUFFIX
        )
        meta["name"] = name
        meta["metadata"] = {
            **meta["metadata"],
            _ROLE_KEY: "preview",
            _PREVIEW_OF_KEY: result.parent.meta.get("id"),
        }
        self._upsert_layer(data, meta, layer_type)

    def _remove_preview(self, source: Result) -> None:
        for layer in self._all_layers():
            if layer.metadata.get(_ROLE_KEY) == "preview" and layer.metadata.get(
                _PREVIEW_OF_KEY
            ) == source.meta.get("id"):
                self.viewer.layers.remove(layer)

    def _upsert_layer(self, data, meta: dict, layer_type: str) -> None:
        """Add a layer, or replace the plugin's existing layer of that name in place.

        Image/labels layers just get new data; points/shapes are rebuilt at the
        same position in the layer list (keeping their visibility), since
        their properties and styling are tied to the number of elements.
        """
        layers = self.viewer.layers
        name = meta["name"]
        existing = next((layer for layer in layers if layer.name == name), None)
        if existing is not None and existing.metadata.get(OUTPUT_METADATA_KEY):
            if (
                layer_type in ("labels", "image")
                and existing._type_string == layer_type
            ):
                existing.data = data
                existing.metadata = dict(meta.get("metadata", {}))
                if "scale" in meta:
                    existing.scale = meta["scale"]
                if layer_type == "image":
                    existing.reset_contrast_limits()
                return
            index = layers.index(existing)
            visible = existing.visible
            layers.remove(existing)
            new = Layer.create(data, meta, layer_type)
            new.visible = visible
            layers.insert(index, new)
            return
        self.viewer.add_layer(Layer.create(data, meta, layer_type))

    def _selected_measurement(self) -> Result | None:
        """The newest measurement of the selected cleaned skeleton (Display and Export act on it)."""
        source = self._stage_source(FEATURES)
        return self._latest_from(source, FEATURES) if source is not None else None

    def _render_mask_skeleton(self, *_) -> None:
        """Show or hide the preprocessed mask of the newest skeleton of the selected mask."""
        mask = self._current_mask()
        result = self._latest_from(mask, SKELETONIZE) if mask is not None else None
        if result is None:
            return

        def build(kinds):
            if result.preprocessed is None:
                result.preprocessed = _stages.preprocessed_mask(
                    mask.image, result.config
                )
            if result.preprocessed is None:
                return []
            return skeleton_layers(result.mask_name, result.data, result.preprocessed)

        self._apply_display(
            result, {"_preprocessed": self.show_preprocessed_widget.value}, build
        )

    def _render_selected_features(self, *_) -> None:
        """Show or hide the layers of the newest measurement of the selected cleaned skeleton."""
        result = self._selected_measurement()
        if result is None:
            return
        display = self._display_options()
        wanted = {
            "_branches": display.branches,
            "_branch_text": display.branches and display.branch_text,
            "_branch_and_end_nodes": display.nodes,
            "_summary": display.summary,
            "_radius": display.radius,
            "_longest_path": display.longest_path,
        }

        def build(kinds):
            only = DisplayOptions(
                branches="_branches" in kinds or "_branch_text" in kinds,
                branch_color_property=display.branch_color_property,
                branch_text="_branch_text" in kinds,
                nodes="_branch_and_end_nodes" in kinds,
                summary="_summary" in kinds,
                radius="_radius" in kinds,
                longest_path="_longest_path" in kinds,
            )
            return feature_layers(result.mask_name, result.voxels, result.data, only)

        self._apply_display(result, wanted, build)

    def _branch_layers(self) -> list:
        return [
            layer
            for layer in self._all_layers()
            if isinstance(layer, Shapes) and "_branches" in layer.name
        ]

    def _recolor_branch_layers(self, *_) -> None:
        """Color every branch layer by the chosen property, on one shared scale.

        All branch layers follow the setting and share one color range, so
        the same color means the same value in every layer (Reviewer 2).
        """
        prop = self.branch_color_widget.value
        layers = self._branch_layers()
        limits = shared_color_limits([layer.properties for layer in layers], prop)
        for layer in layers:
            for key, value in branch_edge_color(layer.properties, prop, limits).items():
                setattr(layer, key, value)

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _on_load_skeleton(self, *_) -> None:
        path, _ = QFileDialog.getOpenFileName(
            None, "Load saved skeleton", "", self._VOXELS_FILTER
        )
        if path:
            self.load_skeleton(Path(path))

    def load_skeleton(self, path: Path) -> Result | None:
        """Load a maskel voxel list as a skeleton (``_voxels.h5``) or cleaned skeleton (``_voxels_post.h5``)."""
        try:
            result = _stages.load_result(path)
        except (ValueError, TypeError, OSError, KeyError) as e:
            show_error(f"Failed to load skeleton: {e}")
            return None
        result.meta["id"] = next(self._ids)
        self._results[result.meta["id"]] = result
        self._render_result(result)
        self._select(result.stage + 1, result)
        # Take the file's settings for the stages still to run
        later = tuple(s for s in STAGES if s > result.stage)
        self._set_pipeline_config(result.config, stages=later)
        self._refresh_status()
        show_info(
            f"Loaded '{path.name}' as {self._name_of(result)}: continue at "
            f"{STAGE_NAMES[result.stage + 1].lower()}."
        )
        return result

    def _on_load_config(self, *_) -> None:
        try:
            config_path, _ = QFileDialog.getOpenFileName(
                None, "Load Pipeline Configuration", "", self._CONFIG_FILTER
            )
            if not config_path:
                return
            self._set_pipeline_config(load_pipeline_config(Path(config_path)))
            show_info("Configuration loaded")
        except (ValueError, TypeError, OSError) as e:
            show_error(f"Failed to load config: {e}")

    def _on_save_config(self, *_) -> None:
        try:
            config_path, _ = QFileDialog.getSaveFileName(
                None, "Save Pipeline Configuration", "", self._CONFIG_FILTER
            )
            if not config_path:
                return
            save_pipeline_config(self._get_current_pipeline_config(), Path(config_path))
            show_info(f"Configuration saved to {config_path}")
        except (ValueError, OSError) as e:
            show_error(f"Failed to save config: {e}")

    def _on_run_folder(self, *_) -> None:
        in_dir = QFileDialog.getExistingDirectory(None, "Folder of masks to run")
        if not in_dir:
            return
        out_dir = QFileDialog.getExistingDirectory(
            None, "Output folder", str(self._output_dir or in_dir)
        )
        if out_dir:
            self.run_folder(Path(in_dir), Path(out_dir))

    def run_folder(self, in_dir: Path, out_dir: Path) -> None:
        """Run the current recipe on every image in *in_dir*, writing to *out_dir*."""
        if self._worker is not None:
            show_info("Wait until the current run has finished.")
            return
        paths = _batch.folder_inputs(in_dir)
        if not paths:
            show_error(f"No images maskel can read in {in_dir}.")
            return
        config = self._get_current_pipeline_config()
        self._run = {"preview": False}
        self._run_failed = False

        def show(event) -> None:
            index, total, path = event
            self.stage_indicator.set_phase(f"Folder {index}/{total}: {path.name}")

        def finished(*_) -> None:
            self._worker = None
            self.stage_indicator.set_phase(IDLE)
            if not self._run_failed:
                show_info(f"Ran {len(paths)} image(s); outputs are in {out_dir}.")

        events = _batch.run_folder(paths, out_dir, config)
        if not self._use_threads:
            self._worker = "sync"
            try:
                for event in events:
                    show(event)
            except (ValueError, RuntimeError, OSError) as e:
                self._on_run_error(e)
            finally:
                finished()
            return

        from napari.qt.threading import create_worker

        worker = create_worker(lambda: (yield from events), _start_thread=False)
        worker.yielded.connect(show)
        worker.errored.connect(self._on_run_error)
        worker.finished.connect(finished)
        self._worker = worker
        worker.start()

    def _on_select_output_dir(self, *_) -> None:
        dir_path = QFileDialog.getExistingDirectory(None, "Select Output Directory")
        if dir_path:
            self._output_dir = Path(dir_path)
            self.select_outdir_btn.text = str(self._output_dir)
            self._update_output_dir_controls()

    def _on_export(self, *_) -> list[Path]:
        """Write the newest measurement of the selected cleaned skeleton, with its voxel lists.

        Files go to ``<output>/<mask>/``, named like its layers
        (``cells_1_summary.csv`` for the layers ``cells_... [1]``).
        """
        result = self._selected_measurement()
        if self._output_dir is None:
            show_error("Select an output directory first.")
            return []
        if result is None:
            show_error("Run the measurements of the selected cleaned skeleton first.")
            return []
        k = result.meta.get("number", 0)
        stem = result.mask_name + (f"_{k}" if k else "")
        out = self._output_dir / result.mask_name
        out.mkdir(parents=True, exist_ok=True)
        output = self._get_current_pipeline_config().output
        written: list[Path] = []
        try:
            for stage, suffix in (
                (SKELETONIZE, SKELETON_SUFFIX),
                (POSTPROCESS, POSTPROCESSED_SUFFIX),
            ):
                made = result.of_stage(stage)
                if made is None:
                    continue
                voxels = made.data
                voxels.attrs["config"] = result.config.to_dict()
                name = stem + suffix
                write_voxels(out / f"{name}.h5", voxels)
                written.append(out / f"{name}.h5")
                if output.write_skeleton_masks:
                    write_skeleton_mask(out / f"{name}_mask.h5", voxels)
                    written.append(out / f"{name}_mask.h5")
                if output.write_skeleton_radii:
                    write_skeleton_radii(out / f"{name}_radii.h5", voxels)
                    written.append(out / f"{name}_radii.h5")
            written += write_features(out, stem, result.data, output, result.voxels)
        except (ValueError, OSError) as e:
            show_error(f"Writing results failed: {e}")
            return written
        show_info(f"Wrote {len(written)} file(s) to {out}")
        return written


def _numbered(name: str, k: int) -> str:
    """napari-style numbering: ``name``, ``name [1]``, ``name [2]``..."""
    return name if k == 0 else f"{name} [{k}]"
