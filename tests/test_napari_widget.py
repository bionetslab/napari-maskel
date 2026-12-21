"""The staged widget, run synchronously against a viewer stand-in with a real napari LayerList.

Stages normally run in a napari worker thread; ``_use_threads = False`` runs
the same events in the calling thread, so most tests need no Qt event loop
(and no pytest-qt); one test drives the threaded path by processing Qt events.
"""

import dataclasses

import numpy as np
import pytest
from conftest import two_object_mask
from maskel.config import PipelineConfig, load_pipeline_config, save_pipeline_config
from napari.components import LayerList
from napari.layers import Labels

from napari_maskel._napari import MaskAnalysisWidget
from napari_maskel._stage_indicator import IDLE
from napari_maskel._stages import FEATURES, POSTPROCESS, SKELETONIZE
from napari_maskel.napari_layers import OUTPUT_METADATA_KEY


class FakeViewer:
    """Just what the widget uses of a napari Viewer: a real LayerList and add_layer."""

    def __init__(self):
        self.layers = LayerList()

    def add_layer(self, layer):
        self.layers.append(layer)
        return layer


@pytest.fixture
def viewer():
    v = FakeViewer()
    v.add_layer(Labels(two_object_mask(), name="cells"))
    return v


@pytest.fixture
def widget(viewer):
    w = MaskAnalysisWidget(viewer)
    w._use_threads = False
    w.mask_widget.reset_choices()
    w.mask_widget.value = "cells"
    w.show()
    yield w
    w.close()


def _names(viewer):
    return [layer.name for layer in viewer.layers]


def _choices(combo):
    """The names a dropdown offers."""
    native = combo.native
    texts = [native.itemText(i) for i in range(native.count())]
    return [t for t in texts if t and t != "-----"]


def _selected(combo):
    return combo.native.currentText()


def _status(widget, stage):
    return widget.stage_status_labels[stage].value


# -- layout ---------------------------------------------------------------


def test_constructs_and_is_scrollable(widget):
    assert widget._scrollable is True


def test_has_one_section_per_stage_with_run_button(widget):
    titles = [c._toggle_btn.text() for c in widget._collapsibles.values()]
    assert titles == [
        "1 · Skeletonize",
        "2 · Cleanup",
        "3 · Measurements",
        "Display",
        "Export",
        "Recipe",
    ]
    assert set(widget.stage_run_buttons) == {SKELETONIZE, POSTPROCESS, FEATURES}
    assert widget.mask_widget.label == "Input mask"
    assert widget.spacing_widget.label == "Input mask spacing"


def test_settings_have_tooltips(widget):
    for w in (
        widget.junction_cleanup_widget,
        widget.prune_spurs_widget,
        widget.include_mask_radius_widget,
        widget.fill_holes_widget,
        widget.spacing_widget,
        widget.keep_previous_widget,
    ):
        assert w.tooltip


def test_input_mask_list_excludes_plugin_layers(widget):
    widget._on_run(SKELETONIZE)
    widget.mask_widget.reset_choices()
    assert [c for c in widget.mask_widget.choices if c is not None] == ["cells"]


def test_spacing_prefilled_from_layer_scale(viewer):
    viewer.layers["cells"].scale = (2.0, 0.5)
    w = MaskAnalysisWidget(viewer)
    w.mask_widget.reset_choices()
    w.mask_widget.value = "cells"
    assert w.spacing_widget.value == "2,0.5"


def test_spacing_warning(widget):
    widget.spacing_widget.value = "1,2,3"
    assert widget.spacing_warning.visible
    widget.spacing_widget.value = "1,2"
    assert not widget.spacing_warning.visible


# -- running ----------------------------------------------------------------


def test_run_all_adds_skeleton_cleaned_and_feature_layers(widget, viewer):
    widget._on_run(SKELETONIZE)
    assert set(_names(viewer)) == {
        "cells",
        "cells_skeleton",
        "cells_skeleton_cleaned",
        "cells_branches",
        "cells_summary",
    }
    for layer in viewer.layers:
        if layer.name != "cells":
            assert layer.metadata[OUTPUT_METADATA_KEY]
    assert _selected(widget.skeleton_widget) == "cells_skeleton"
    assert _selected(widget.cleaned_widget) == "cells_skeleton_cleaned"


def test_a_second_run_adds_numbered_layers(widget, viewer):
    widget._on_run(SKELETONIZE)
    widget._on_run(SKELETONIZE)
    names = set(_names(viewer))
    for name in (
        "cells_skeleton",
        "cells_skeleton [1]",
        "cells_skeleton_cleaned [1]",
        "cells_branches [1]",
        "cells_summary [1]",
    ):
        assert name in names
    # the later stages now work on the newest results
    assert _selected(widget.skeleton_widget) == "cells_skeleton [1]"
    assert _selected(widget.cleaned_widget) == "cells_skeleton_cleaned [1]"


def test_compare_two_cleanups_of_one_skeleton(widget, viewer):
    widget._on_run(SKELETONIZE)
    widget.live_preview_widget.value = False
    widget.prune_spurs_widget.value = True
    widget.min_spur_length_widget.value = 6.0
    widget._on_run(POSTPROCESS)
    plain = int((viewer.layers["cells_skeleton_cleaned"].data > 0).sum())
    pruned = int((viewer.layers["cells_skeleton_cleaned [1]"].data > 0).sum())
    assert pruned < plain
    # both made from the same skeleton, which was not run again
    assert "cells_skeleton [1]" not in _names(viewer)


def test_status_names_input_origin_and_setting_differences(widget):
    assert _status(widget, SKELETONIZE) == "Nothing made from cells yet."
    widget._on_run(SKELETONIZE)
    assert _status(widget, SKELETONIZE) == (
        "Newest: cells_skeleton, made with the current settings."
    )
    assert _status(widget, POSTPROCESS).startswith(
        "Input cells_skeleton: made from cells."
    )
    widget.live_preview_widget.value = False
    widget.prune_spurs_widget.value = True
    status = _status(widget, POSTPROCESS)
    assert "Newest: cells_skeleton_cleaned, made with other settings" in status
    assert "prune_spurs: off -> on" in status
    assert _status(widget, FEATURES).startswith(
        "Input cells_skeleton_cleaned: made from cells_skeleton."
    )


def test_status_follows_renamed_layers(widget, viewer):
    widget._on_run(SKELETONIZE)
    viewer.layers["cells_skeleton"].name = "first try"
    widget._refresh_status()
    assert "made from first try" in _status(widget, FEATURES)


def test_measurements_rerun_keeps_the_skeletons(widget, viewer):
    widget._on_run(SKELETONIZE)
    widget.include_mask_radius_widget.value = True
    widget._on_run(FEATURES)
    assert "cells_branches [1]" in _names(viewer)
    assert "cells_skeleton [1]" not in _names(viewer)
    assert "cells_skeleton_cleaned [1]" not in _names(viewer)


def test_replace_mode_overwrites_what_the_same_input_made(widget, viewer):
    widget.keep_previous_widget.value = False
    widget._on_run(SKELETONIZE)
    order = _names(viewer)
    widget.fill_holes_widget.value = True
    widget._on_run(SKELETONIZE)
    assert _names(viewer) == order
    assert _status(widget, SKELETONIZE) == (
        "Newest: cells_skeleton, made with the current settings."
    )
    assert len(widget._results) == 3


def test_replace_mode_keeps_results_of_other_inputs(widget, viewer):
    widget._on_run(SKELETONIZE)  # cells_skeleton ...
    widget._on_run(SKELETONIZE)  # cells_skeleton [1] ...
    widget.keep_previous_widget.value = False
    widget.live_preview_widget.value = False
    widget.prune_spurs_widget.value = True
    widget._on_run(POSTPROCESS)  # from cells_skeleton [1]: replaces its cleaned [1]
    names = _names(viewer)
    assert "cells_skeleton_cleaned" in names
    assert "cells_skeleton_cleaned [1]" in names
    assert "cells_skeleton_cleaned [2]" not in names


def test_live_preview_updates_one_preview_layer(widget, viewer):
    widget._on_run(SKELETONIZE)
    count = len(viewer.layers)
    widget.prune_spurs_widget.value = True
    for length in (4.0, 6.0, 8.0):
        widget.min_spur_length_widget.value = length
        assert widget._live_timer.isActive()
        widget._live_timer.stop()
        widget._run_live_preview()
    assert len(viewer.layers) == count + 1
    assert "cells_skeleton cleanup preview" in _names(viewer)
    # the preview is no input for measurements
    assert "cells_skeleton cleanup preview" not in _choices(widget.cleaned_widget)
    # running cleanup keeps the result and drops the preview
    widget._on_run(POSTPROCESS)
    assert "cells_skeleton cleanup preview" not in _names(viewer)
    assert "cells_skeleton_cleaned [1]" in _names(viewer)


def test_display_changes_need_no_rerun(widget, viewer):
    widget._on_run(SKELETONIZE)
    n = len(widget._results)
    # not shown during the run: built when first switched on
    assert "cells_branch_and_end_nodes" not in _names(viewer)
    widget.show_nodes_widget.value = True
    assert viewer.layers["cells_branch_and_end_nodes"].visible
    assert len(widget._results) == n


def test_display_toggles_visibility_and_keeps_the_layer(widget, viewer):
    widget._on_run(SKELETONIZE)
    summary = viewer.layers["cells_summary"]
    summary.opacity = 0.3  # a change made by hand in napari
    widget.show_summary_widget.value = False
    assert viewer.layers["cells_summary"] is summary
    assert not summary.visible
    widget.show_summary_widget.value = True
    assert viewer.layers["cells_summary"] is summary
    assert summary.visible
    assert summary.opacity == 0.3


def test_hiding_branches_hides_their_labels(widget, viewer):
    widget._on_run(SKELETONIZE)
    widget.extract_branch_text_widget.value = True
    assert viewer.layers["cells_branch_text"].visible
    widget.show_branches_widget.value = False
    assert not viewer.layers["cells_branches"].visible
    assert not viewer.layers["cells_branch_text"].visible


def test_display_acts_on_the_newest_measurement_only(widget, viewer):
    widget._on_run(SKELETONIZE)
    widget._on_run(FEATURES)
    widget.show_summary_widget.value = False
    assert viewer.layers["cells_summary"].visible
    assert not viewer.layers["cells_summary [1]"].visible


def test_recolor_branches(widget, viewer):
    widget._on_run(SKELETONIZE)
    widget.branch_color_widget.value = "branch-distance"
    assert viewer.layers["cells_branches"]._edge_color_property == "branch-distance"


def test_all_branch_layers_share_one_colour_range(widget, viewer):
    widget._on_run(SKELETONIZE)
    widget.prune_spurs_widget.value = True
    widget._on_run(POSTPROCESS)
    layers = [viewer.layers["cells_branches"], viewer.layers["cells_branches [1]"]]
    for prop in ("branch-distance", "tortuosity"):
        widget.branch_color_widget.value = prop
        values = np.concatenate(
            [np.asarray(layer.properties[prop], dtype=float) for layer in layers]
        )
        values = values[np.isfinite(values)]
        for layer in layers:
            assert layer._edge_color_property == prop
            assert tuple(layer.edge_contrast_limits) == pytest.approx(
                (values.min(), values.max())
            )


def test_spacing_becomes_layer_scale_and_input_scale(widget, viewer):
    widget.spacing_widget.value = "2,1"
    widget._on_run(SKELETONIZE)
    assert tuple(viewer.layers["cells_skeleton"].scale) == (2.0, 1.0)
    assert tuple(viewer.layers["cells_branches"].scale) == (2.0, 1.0)
    assert tuple(viewer.layers["cells"].scale) == (2.0, 1.0)


def test_show_preprocessed(widget, viewer):
    widget.fill_holes_widget.value = True
    widget.show_preprocessed_widget.value = True
    widget._on_run(SKELETONIZE)
    layer = viewer.layers["cells_preprocessed"]
    widget.show_preprocessed_widget.value = False
    assert not layer.visible
    widget.show_preprocessed_widget.value = True
    assert viewer.layers["cells_preprocessed"] is layer
    assert layer.visible


def test_preprocessed_mask_built_when_first_shown(widget, viewer):
    widget.fill_holes_widget.value = True
    widget._on_run(SKELETONIZE)
    assert "cells_preprocessed" not in _names(viewer)
    widget.show_preprocessed_widget.value = True
    assert viewer.layers["cells_preprocessed"].visible


def test_failed_run_reports_and_unlocks(widget, monkeypatch):
    shown = []
    monkeypatch.setattr("napari_maskel._napari.show_error", shown.append)

    def broken(*args, **kwargs):
        raise ValueError("thinning broke")

    monkeypatch.setattr("napari_maskel._stages.skeletonize", broken)
    widget._on_run(SKELETONIZE)
    assert widget._worker is None
    assert shown and "thinning broke" in shown[0]
    assert widget.stage_indicator.phase == IDLE
    # the widget accepts the next run
    monkeypatch.undo()
    widget._on_run(SKELETONIZE)
    assert len(widget._results) == 3


# -- several masks ------------------------------------------------------------


@pytest.fixture
def two_masks(viewer):
    viewer.add_layer(Labels(two_object_mask(), name="vessels"))
    w = MaskAnalysisWidget(viewer)
    w._use_threads = False
    w.mask_widget.reset_choices()
    yield w
    w.close()


def _run_mask(w, name):
    w.mask_widget.value = name
    w._on_run(SKELETONIZE)


def test_each_mask_gets_its_own_layers(two_masks, viewer):
    _run_mask(two_masks, "cells")
    _run_mask(two_masks, "vessels")
    names = set(_names(viewer))
    for name in ("cells", "vessels"):
        assert {
            f"{name}_skeleton",
            f"{name}_skeleton_cleaned",
            f"{name}_branches",
        } <= names


def test_inputs_can_be_picked_by_name(two_masks, viewer):
    _run_mask(two_masks, "cells")
    _run_mask(two_masks, "vessels")
    assert sorted(_choices(two_masks.skeleton_widget)) == [
        "cells_skeleton",
        "vessels_skeleton",
    ]
    two_masks.skeleton_widget.native.setCurrentText("cells_skeleton")
    two_masks._on_run(POSTPROCESS)
    assert "cells_skeleton_cleaned [1]" in _names(viewer)
    assert "vessels_skeleton_cleaned [1]" not in _names(viewer)


def test_deleted_layers_leave_the_input_lists(two_masks, viewer):
    _run_mask(two_masks, "cells")
    viewer.layers.remove("cells_skeleton")
    two_masks._reset_input_choices()
    assert "cells_skeleton" not in _choices(two_masks.skeleton_widget)


# -- export, loading, recipes -------------------------------------------------


def test_export_writes_voxel_lists_and_tables(widget, tmp_path):
    widget._on_run(SKELETONIZE)
    widget._output_dir = tmp_path
    widget.write_branch_csv_widget.value = True
    written = {p.name for p in widget._on_export()}
    assert {
        "cells_voxels.h5",
        "cells_voxels_post.h5",
        "cells_summary.csv",
        "cells_branches.csv",
    } <= written


def test_export_of_a_numbered_result_has_numbered_files(widget, tmp_path):
    widget._on_run(SKELETONIZE)
    widget._on_run(SKELETONIZE)
    widget._output_dir = tmp_path
    written = {p.name for p in widget._on_export()}
    assert {
        "cells_1_voxels.h5",
        "cells_1_voxels_post.h5",
        "cells_1_summary.csv",
    } <= written


def test_load_saved_skeleton_continues_at_cleanup(widget, tmp_path):
    widget.prune_spurs_widget.value = True
    widget._on_run(SKELETONIZE)
    widget._output_dir = tmp_path
    widget._on_export()

    other = FakeViewer()
    w = MaskAnalysisWidget(other)
    w._use_threads = False
    result = w.load_skeleton(tmp_path / "cells" / "cells_voxels.h5")
    assert result.stage == SKELETONIZE
    assert _selected(w.skeleton_widget) == "cells_skeleton"
    assert w.prune_spurs_widget.value is True  # settings taken from the file
    assert not w.stage_run_buttons[SKELETONIZE].enabled
    assert w.stage_run_buttons[POSTPROCESS].enabled
    assert "loaded from cells_voxels.h5" in _status(w, POSTPROCESS)

    w._on_run(POSTPROCESS)
    assert {"cells_skeleton_cleaned", "cells_branches"} <= set(_names(other))


def test_loading_a_file_twice_numbers_it(widget, viewer, tmp_path):
    widget._on_run(SKELETONIZE)
    widget._output_dir = tmp_path
    widget._on_export()
    widget.load_skeleton(tmp_path / "cells" / "cells_voxels_post.h5")
    assert "cells_skeleton_cleaned [1]" in _names(viewer)
    assert _selected(widget.cleaned_widget) == "cells_skeleton_cleaned [1]"


def test_recipe_roundtrip(widget, tmp_path):
    widget.fill_holes_widget.value = True
    widget.closing_radius_widget.value = 2
    widget.prune_spurs_widget.value = True
    widget.min_spur_length_widget.value = 4.0
    widget.include_mask_radius_widget.value = True
    widget.write_graphml_widget.value = True
    config = widget._get_current_pipeline_config()
    path = tmp_path / "recipe.json"
    save_pipeline_config(config, path)

    fresh = widget._get_current_pipeline_config()
    fresh = dataclasses.replace(fresh, preprocessing=PipelineConfig().preprocessing)
    widget._set_pipeline_config(fresh)
    assert widget.fill_holes_widget.value is False
    widget._set_pipeline_config(load_pipeline_config(path))
    assert widget._get_current_pipeline_config() == config


def test_setting_a_recipe_does_not_trigger_live_preview(widget):
    widget._on_run(SKELETONIZE)
    config = widget._get_current_pipeline_config()
    config.postprocessing.prune_spurs = True
    widget._set_pipeline_config(config)
    assert not widget._live_timer.isActive()
    assert widget.live_preview_widget.value is True


def test_threaded_run_finishes_and_queues_a_second_request(widget, viewer):
    import time

    from qtpy.QtWidgets import QApplication

    widget._use_threads = True
    widget._on_run(SKELETONIZE)
    assert widget._worker is not None
    # a request while running waits for the current run
    widget._on_run(SKELETONIZE)
    assert widget._pending is not None
    deadline = time.monotonic() + 60
    while (widget._worker is not None or widget._pending is not None) and (
        time.monotonic() < deadline
    ):
        QApplication.processEvents()
        time.sleep(0.01)
    assert widget._worker is None
    assert {"cells_branches", "cells_branches [1]"} <= set(_names(viewer))


# -- stage indicator ----------------------------------------------------------------


def test_run_all_and_indicator_sit_right_under_the_logo(widget):
    layout = widget._content_native.layout()
    order = [layout.itemAt(i).widget() for i in range(4)]
    assert order == [
        widget.logo,
        widget.run_all_btn.native,
        widget.stage_indicator,
        widget.keep_previous_widget.native,
    ]
    assert widget.run_all_btn.text == "Run all 3 stages"


def _phases_during(widget, stage):
    seen = []
    original = widget._on_stage_event

    def spy(event):
        original(event)
        if event[0] == "started":
            seen.append(widget.stage_indicator.phase)

    widget._on_stage_event = spy
    widget._on_run(stage)
    return seen


def test_indicator_follows_each_stage_then_clears(widget):
    indicator = widget.stage_indicator
    assert indicator.phase == IDLE and indicator.text == ""
    assert _phases_during(widget, SKELETONIZE) == [SKELETONIZE, POSTPROCESS, FEATURES]
    assert indicator.phase == IDLE and indicator.text == ""


def test_indicator_starts_at_the_stage_a_run_starts_at(widget):
    widget._on_run(SKELETONIZE)
    assert _phases_during(widget, FEATURES) == [FEATURES]


def test_live_preview_leaves_the_indicator_alone(widget):
    widget._on_run(SKELETONIZE)
    phases = []
    widget.stage_indicator.set_phase = phases.append
    widget.prune_spurs_widget.value = True
    widget._live_timer.stop()
    widget._run_live_preview()
    assert phases == []


def test_indicator_names_the_running_stage(widget):
    indicator = widget.stage_indicator
    for stage, verb in {
        SKELETONIZE: "1/3 Skeletonizing…",
        POSTPROCESS: "2/3 Cleaning…",
        FEATURES: "3/3 Measuring…",
    }.items():
        indicator.set_phase(stage)
        assert indicator.text == verb
        assert not indicator.icon.pixmap().isNull()
    indicator.set_phase(IDLE)
    assert indicator.text == ""


# ---------------------------------------------------------------------------
# Reviewer requests: progress per object, tooltips, intensity, longest path,
# folder runs
# ---------------------------------------------------------------------------


def test_every_control_has_a_tooltip(widget):
    from magicgui.widgets import Container, Label

    def controls(container):
        for w in container:
            if isinstance(w, Container):
                yield from controls(w)
            elif not isinstance(w, Label):
                yield w

    missing = [
        w.label or getattr(w, "text", "") for w in controls(widget) if not w.tooltip
    ]
    assert missing == []


def test_indicator_counts_objects_within_a_stage(widget):
    texts = []
    original = widget._on_stage_event

    def spy(event):
        original(event)
        if event[0] == "progress":
            texts.append(widget.stage_indicator.text)

    widget._on_stage_event = spy
    widget._on_run(SKELETONIZE)
    assert "1/3 Skeletonizing… 2/2 objects" in texts
    assert "3/3 Measuring… 2/2 objects" in texts
    assert widget.stage_indicator.text == ""


def test_intensity_image_is_measured_and_part_of_the_settings(widget, viewer):
    from napari.layers import Image

    viewer.add_layer(Image(np.full((40, 80), 5.0), name="signal"))
    widget.intensity_widget.reset_choices()
    widget.intensity_widget.value = "signal"
    widget._on_run(SKELETONIZE)
    result = widget._selected_measurement()
    assert all(f.summary["mean_intensity"] == 5.0 for f in result.data)
    assert result.settings["intensity_image"] == "signal"
    # Another intensity image counts as other settings in the status
    widget.intensity_widget.value = None
    config = widget._get_current_pipeline_config()
    status = widget._status_text(FEATURES, result.parent, config)
    assert "other settings" in status and "intensity_image" in status


def test_without_intensity_image_the_columns_are_na(widget):
    widget._on_run(SKELETONIZE)
    result = widget._selected_measurement()
    assert all(np.isnan(f.summary["mean_intensity"]) for f in result.data)


def test_longest_path_layer_needs_the_measurement(widget, viewer):
    assert not widget.show_longest_path_widget.enabled
    widget.longest_path_widget.value = True
    assert widget.show_longest_path_widget.enabled
    widget._on_run(SKELETONIZE)
    widget.show_longest_path_widget.value = True
    layer = viewer.layers["cells_longest_path"]
    assert len(layer.data) == 2  # one path per object
    lengths = layer.features["longest_shortest_path"].to_numpy()
    assert (lengths > 0).all()


def test_run_recipe_on_a_folder(widget, viewer, tmp_path):
    import tifffile

    masks = tmp_path / "masks"
    masks.mkdir()
    tifffile.imwrite(masks / "a.tif", two_object_mask().astype(np.uint8))
    tifffile.imwrite(masks / "b.tif", two_object_mask().astype(np.uint8))
    (masks / "notes.txt").write_text("not an image")
    phases = []
    original = widget.stage_indicator.set_phase
    widget.stage_indicator.set_phase = lambda p: (phases.append(p), original(p))
    widget.write_branch_csv_widget.value = True
    before = _names(viewer)
    widget.run_folder(masks, tmp_path / "out")
    written = {p.name for p in (tmp_path / "out").iterdir()}
    assert {"a_summary.csv", "a_branches.csv", "b_summary.csv"} <= written
    assert phases == ["Folder 1/2: a.tif", "Folder 2/2: b.tif", IDLE]
    assert _names(viewer) == before  # nothing added to the viewer
