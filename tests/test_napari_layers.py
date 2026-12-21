from types import SimpleNamespace

import numpy as np
import pytest
from conftest import cross_mask, two_object_mask
from maskel.config import PipelineConfig

from napari_maskel import _stages
from napari_maskel._stages import Mask
from napari_maskel.napari_layers import (
    _POINT_CANVAS_SIZE_LIMITS,
    OUTPUT_METADATA_KEY,
    DisplayOptions,
    _proportional_edge_width,
    branch_edge_color,
    feature_layers,
    parse_spacing_input,
    shared_color_limits,
    skeleton_layers,
)


def _session(mask, config=None):
    """The cleaned skeleton and features of a full run of *mask*."""
    *_, (_, _, measured) = _stages.run(
        Mask("test", mask), config or PipelineConfig(), 0
    )
    return SimpleNamespace(cleaned=measured.voxels, features=measured.data)


def _by_name(layers):
    return {meta["name"]: (data, meta, kind) for data, meta, kind in layers}


class TestParseSpacingInput:
    def test_valid_2d(self):
        assert parse_spacing_input("1.0,0.5", ndim=2) == ((1.0, 0.5), None)

    def test_valid_3d(self):
        assert parse_spacing_input("1.0,0.5,0.5", ndim=3) == ((1.0, 0.5, 0.5), None)

    def test_tolerates_extra_whitespace(self):
        assert parse_spacing_input(" 1.0 , 2.0 ", ndim=2) == ((1.0, 2.0), None)

    def test_blank_string_is_valid_no_override(self):
        assert parse_spacing_input("", ndim=2) == (None, None)
        assert parse_spacing_input("   ", ndim=2) == (None, None)

    def test_wrong_length_is_invalid(self):
        spacing, error = parse_spacing_input("1.0,1.0", ndim=3)
        assert spacing is None
        assert "2" in error and "3" in error

    def test_unparsable_text_is_invalid(self):
        spacing, error = parse_spacing_input("abc,def", ndim=2)
        assert spacing is None
        assert "comma-separated numbers" in error


class TestSkeletonLayers:
    def test_skeleton_labels_layer_holds_label_ids(self):
        session = _session(two_object_mask())
        layers = _by_name(skeleton_layers("test", session.cleaned))
        data, meta, kind = layers["test_skeleton"]
        assert kind == "labels"
        assert set(np.unique(data)) == {0, 1, 2}
        assert meta["metadata"][OUTPUT_METADATA_KEY] is True

    def test_preprocessed_layer_only_when_given(self):
        session = _session(two_object_mask())
        assert "test_preprocessed" not in _by_name(
            skeleton_layers("test", session.cleaned)
        )
        layers = skeleton_layers("test", session.cleaned, np.ones((40, 80), int))
        assert "test_preprocessed" in _by_name(layers)

    def test_layers_use_the_spacing_as_scale(self):
        session = _session(two_object_mask(), PipelineConfig(spacing=(2.0, 0.5)))
        for _, meta, _ in skeleton_layers("test", session.cleaned) + feature_layers(
            "test", session.cleaned, session.features, DisplayOptions(nodes=True)
        ):
            assert meta["scale"] == (2.0, 0.5)

    def test_no_scale_without_spacing(self):
        session = _session(two_object_mask())
        for _, meta, _ in skeleton_layers("test", session.cleaned):
            assert "scale" not in meta


class TestFeatureLayers:
    @pytest.fixture
    def session(self):
        return _session(two_object_mask())

    def test_default_shows_branches_and_summary(self, session):
        names = set(_by_name(feature_layers("test", session.cleaned, session.features)))
        assert names == {"test_branches", "test_summary"}

    def test_every_option(self, session):
        display = DisplayOptions(branch_text=True, nodes=True, radius=True)
        names = set(
            _by_name(feature_layers("test", session.cleaned, session.features, display))
        )
        assert names == {
            "test_branches",
            "test_branch_text",
            "test_branch_and_end_nodes",
            "test_summary",
            "test_radius",
        }

    def test_nothing_when_all_off(self, session):
        display = DisplayOptions(branches=False, summary=False)
        assert feature_layers("test", session.cleaned, session.features, display) == []

    def test_branch_paths_lie_on_the_mask(self, session):
        mask = two_object_mask()
        data, meta, _ = _by_name(
            feature_layers("test", session.cleaned, session.features)
        )["test_branches"]
        for path in data:
            idx = np.round(path).astype(int)
            assert np.all(mask[tuple(idx.T)] > 0)
        assert set(meta["properties"]["object_id"]) == {1, 2}

    def test_summary_has_one_point_per_object(self, session):
        data, meta, _ = _by_name(
            feature_layers("test", session.cleaned, session.features)
        )["test_summary"]
        assert len(data) == 2
        assert sorted(meta["properties"]["object_id"]) == [1, 2]

    def test_node_layer_excludes_pass_through_nodes(self, session):
        _, meta, _ = _by_name(
            feature_layers(
                "test", session.cleaned, session.features, DisplayOptions(nodes=True)
            )
        )["test_branch_and_end_nodes"]
        assert 2 not in set(meta["properties"]["degree"])
        assert set(meta["properties"]["object_id"]) == {1, 2}

    def test_branch_colour_falls_back_without_spread(self):
        assert branch_edge_color({"x": [1.0, 1.0]}, "x") == {"edge_color": "#30d5c8"}
        assert branch_edge_color({"x": [1.0, 2.0]}, "x")["edge_color"] == "x"

    def test_shared_colour_limits_span_all_layers(self):
        tables = [{"x": [1.0, 1.0]}, {"x": [0.5, 3.0, float("nan")]}, None]
        assert shared_color_limits(tables, "x") == (0.5, 3.0)
        assert shared_color_limits([{"x": [2.0]}, {"x": [2.0]}], "x") is None
        # a layer without spread of its own is still coloured on the shared scale
        kwargs = branch_edge_color({"x": [1.0, 1.0]}, "x", (0.5, 3.0))
        assert kwargs["edge_contrast_limits"] == (0.5, 3.0)


class TestLayerMarkerScale:
    def test_proportional_edge_width_floors_at_one_for_small_images(self):
        assert _proportional_edge_width((32, 32)) == 1.0
        assert _proportional_edge_width((400, 400)) == 1.0

    def test_proportional_edge_width_scales_with_image_size(self):
        assert _proportional_edge_width((2000, 2000)) == pytest.approx(4.0)

    def test_branch_layer_edge_width_matches_helper(self):
        mask = cross_mask(32)
        session = _session(mask)
        _, meta, _ = _by_name(
            feature_layers("test", session.cleaned, session.features)
        )["test_branches"]
        assert meta["edge_width"] == _proportional_edge_width(mask.shape)

    def test_point_layers_have_canvas_size_limits(self):
        session = _session(two_object_mask())
        layers = _by_name(
            feature_layers(
                "test", session.cleaned, session.features, DisplayOptions(nodes=True)
            )
        )
        for name in ("test_summary", "test_branch_and_end_nodes"):
            assert layers[name][1]["canvas_size_limits"] == _POINT_CANVAS_SIZE_LIMITS

    def test_points_supports_canvas_size_limits_detects_real_napari_points(self):
        from napari.layers import Points

        from napari_maskel.napari_layers import _points_supports_canvas_size_limits

        assert _points_supports_canvas_size_limits(Points) is True

    def test_points_supports_canvas_size_limits_false_for_older_signature(self):
        from napari_maskel.napari_layers import _points_supports_canvas_size_limits

        class _FakeOldPoints:
            def __init__(self, data, *, size=10, symbol="o"):
                pass

        assert _points_supports_canvas_size_limits(_FakeOldPoints) is False
