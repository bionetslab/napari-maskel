"""Folder runs and the synthetic sample masks."""

import numpy as np
import pytest
import tifffile
from conftest import two_object_mask
from maskel.config import FeatureConfig, PipelineConfig, PreprocessingConfig
from maskel.features import analyze
from maskel.skeletonize import skeletonize

from napari_maskel._batch import folder_inputs, run_folder
from napari_maskel._sample_data import make_sample_2d, make_sample_3d


def test_folder_inputs_are_the_readable_images_sorted(tmp_path):
    for name in ("b.tif", "a.png", "c.h5", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "sub").mkdir()
    assert [p.name for p in folder_inputs(tmp_path)] == ["a.png", "b.tif", "c.h5"]


def test_run_folder_reports_each_image_and_writes_its_tables(tmp_path):
    paths = []
    for name in ("x.tif", "y.tif"):
        tifffile.imwrite(tmp_path / name, two_object_mask().astype(np.uint8))
        paths.append(tmp_path / name)
    events = list(run_folder(paths, tmp_path / "out", PipelineConfig()))
    assert [(i, n, p.name) for i, n, p in events] == [(1, 2, "x.tif"), (2, 2, "y.tif")]
    assert (tmp_path / "out" / "y_summary.csv").is_file()


def test_run_folder_names_the_image_that_failed(tmp_path):
    (tmp_path / "broken.tif").write_bytes(b"not a tiff")
    with pytest.raises(RuntimeError, match="broken.tif"):
        list(run_folder([tmp_path / "broken.tif"], tmp_path / "out", PipelineConfig()))


@pytest.mark.parametrize("make", [make_sample_2d, make_sample_3d])
def test_samples_are_two_branching_objects(make):
    ((labels, meta, kind),) = make()
    assert kind == "labels" and meta["name"].startswith("maskel sample")
    assert set(np.unique(labels)) == {0, 1, 2}
    voxels = skeletonize(labels, PreprocessingConfig())
    results = list(analyze(voxels, FeatureConfig()))
    assert all(r.summary["num_edges"] > 3 for r in results)  # they branch
