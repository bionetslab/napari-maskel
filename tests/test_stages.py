"""The Qt-free stage logic: results, their lineage and settings, and loading saved skeletons."""

import dataclasses

import numpy as np
import pytest
from maskel.config import PipelineConfig
from maskel.io.voxels import write_voxels

from napari_maskel import _stages
from napari_maskel._stages import (
    FEATURES,
    POSTPROCESS,
    SKELETONIZE,
    Mask,
    load_result,
    run_stage,
    settings_diff,
    stage_settings,
)


def _with(config, block, **changes):
    return dataclasses.replace(
        config, **{block: dataclasses.replace(getattr(config, block), **changes)}
    )


def _run_all(mask, config):
    return [
        r for kind, _, r in _stages.run(Mask("cells", mask), config, SKELETONIZE) if r
    ]


class TestRun:
    def test_runs_every_stage_and_reports_progress(self, mask):
        events = list(_stages.run(Mask("cells", mask), PipelineConfig(), SKELETONIZE))
        assert [(kind, stage) for kind, stage, _ in events] == [
            ("started", 0),
            ("finished", 0),
            ("started", 1),
            ("finished", 1),
            ("started", 2),
            ("finished", 2),
        ]
        measured = events[-1][2]
        assert {f.object_id for f in measured.data} == {1, 2}

    def test_each_result_knows_what_it_was_made_from(self, mask):
        skeleton, cleaned, measured = _run_all(mask, PipelineConfig())
        assert isinstance(skeleton.parent, Mask)
        assert cleaned.parent is skeleton
        assert measured.parent is cleaned
        assert measured.chain() == [skeleton, cleaned, measured]
        assert measured.of_stage(SKELETONIZE) is skeleton
        assert measured.voxels is cleaned.data

    def test_features_always_include_branches_nodes_and_summary(self, mask):
        *_, measured = _run_all(mask, PipelineConfig())
        for result in measured.data:
            assert result.summary
            assert result.branch_records
            assert result.nodes is not None

    def test_skeleton_is_in_global_image_coordinates(self, mask):
        skeleton, *_ = _run_all(mask, PipelineConfig())
        coords = skeleton.data.coords
        assert np.all(mask[tuple(coords.T)] == skeleton.data.label)

    def test_results_are_snapshots(self, mask):
        config = PipelineConfig()
        skeleton, cleaned, _ = _run_all(mask, config)
        pruned = _with(config, "postprocessing", prune_spurs=True, min_spur_length=5.0)
        other = run_stage(POSTPROCESS, skeleton, pruned)
        assert other is not cleaned
        assert len(other.data.coords) < len(cleaned.data.coords)
        assert cleaned.settings["prune_spurs"] is False

    def test_stage_needs_the_previous_stage_result(self, mask):
        skeleton, cleaned, _ = _run_all(mask, PipelineConfig())
        with pytest.raises(ValueError, match="needs the result of skeletonize"):
            run_stage(POSTPROCESS, cleaned, PipelineConfig())
        with pytest.raises(ValueError, match="needs an input mask"):
            run_stage(SKELETONIZE, skeleton, PipelineConfig())


class TestSettings:
    def test_each_stage_has_only_its_own_settings(self):
        config = PipelineConfig()
        assert "spacing" in stage_settings(config, SKELETONIZE)
        assert "fill_holes" in stage_settings(config, SKELETONIZE)
        assert "prune_spurs" in stage_settings(config, POSTPROCESS)
        assert set(stage_settings(config, FEATURES)) == {
            "fractal_dimension",
            "radius_features",
        }

    def test_display_only_settings_are_left_out(self):
        config = PipelineConfig()
        changed = _with(config, "preprocessing", show_preprocessed=True)
        changed = _with(changed, "feature_extraction", branch_text=True)
        for stage in (SKELETONIZE, POSTPROCESS, FEATURES):
            assert stage_settings(changed, stage) == stage_settings(config, stage)

    def test_diff_lists_changed_settings(self):
        config = PipelineConfig(spacing=(1.0, 1.0))
        changed = _with(config, "postprocessing", prune_spurs=True, min_spur_length=4.0)
        diff = settings_diff(
            stage_settings(config, POSTPROCESS), stage_settings(changed, POSTPROCESS)
        )
        assert diff == ["min_spur_length: 10 -> 4", "prune_spurs: off -> on"]
        assert settings_diff(stage_settings(config, 0), stage_settings(config, 0)) == []

    def test_diff_ignores_float_error_from_stepping(self):
        made_with = {"cleanup_threshold_factor": 3.7}
        assert (
            settings_diff(made_with, {"cleanup_threshold_factor": 3.700000000000001})
            == []
        )
        assert settings_diff(
            {"cleanup_threshold_factor": 2.5},
            {"cleanup_threshold_factor": 3.700000000000001},
        ) == ["cleanup_threshold_factor: 2.5 -> 3.7"]


class TestPreprocessedMask:
    def test_none_without_preprocessing(self, mask):
        assert _stages.preprocessed_mask(mask, PipelineConfig()) is None

    def test_fills_holes_per_label(self):
        ring = np.zeros((20, 20), dtype=np.int32)
        ring[5:15, 5:15] = 3
        ring[8:12, 8:12] = 0
        config = _with(PipelineConfig(), "preprocessing", fill_holes=True)
        out = _stages.preprocessed_mask(ring, config)
        assert np.all(out[5:15, 5:15] == 3)

    def test_run_keeps_it_only_when_asked(self):
        ring = np.zeros((20, 20), dtype=np.int32)
        ring[5:15, 5:15] = 1
        ring[8:12, 8:12] = 0
        config = _with(
            PipelineConfig(), "preprocessing", fill_holes=True, show_preprocessed=True
        )
        result = run_stage(SKELETONIZE, Mask("ring", ring), config)
        assert result.preprocessed is not None


class TestLoadResult:
    def _write(self, tmp_path, voxels, stem, config):
        voxels.attrs["config"] = config.to_dict()
        path = tmp_path / f"{stem}.h5"
        write_voxels(path, voxels)
        return path

    def test_stage1_file_is_a_skeleton(self, mask, tmp_path):
        config = _with(
            PipelineConfig(spacing=(1.0, 1.0)), "postprocessing", prune_spurs=True
        )
        skeleton = run_stage(SKELETONIZE, Mask("cells", mask), config)
        loaded = load_result(
            self._write(tmp_path, skeleton.data, "cells_voxels", config)
        )
        assert loaded.stage == SKELETONIZE
        assert loaded.mask_name == "cells"
        assert loaded.parent is None
        assert loaded.config.postprocessing.prune_spurs is True
        cleaned = run_stage(POSTPROCESS, loaded, config)
        assert cleaned.chain() == [loaded, cleaned]

    def test_stage2_file_is_a_cleaned_skeleton(self, mask, tmp_path):
        config = PipelineConfig()
        _, cleaned, _ = _run_all(mask, config)
        loaded = load_result(
            self._write(tmp_path, cleaned.data, "cells_voxels_post", config)
        )
        assert loaded.stage == POSTPROCESS
        assert run_stage(FEATURES, loaded, config).data

    def test_rejects_a_file_without_stage(self, mask, tmp_path):
        skeleton = run_stage(SKELETONIZE, Mask("x", mask), PipelineConfig())
        skeleton.data.attrs = {}
        path = tmp_path / "x_voxels.h5"
        write_voxels(path, skeleton.data)
        with pytest.raises(ValueError, match="not a maskel voxel list"):
            load_result(path)
