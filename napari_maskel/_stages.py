"""The three maskel stages as the plugin runs them, without any Qt or napari.

maskel splits its pipeline into stage 1 (mask -> voxel list), stage 2
(voxel list -> cleaned voxel list) and stage 3 (voxel list -> features).
Every run of a stage gives a `Result`: a snapshot that remembers what it was
made from (its ``parent``: the `Mask` or the `Result` of the stage before)
and the settings of its own stage. Results are never changed afterwards, so
the results of different settings can be kept side by side and compared;
`settings_diff` says how a result's settings differ from others.
"""

from __future__ import annotations

import dataclasses
import queue
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from maskel.config import PipelineConfig
from maskel.features import analyze
from maskel.io.voxels import VoxelList, read_voxels
from maskel.pipeline import POSTPROCESSED_SUFFIX, SKELETON_SUFFIX
from maskel.postprocessing import postprocess
from maskel.preprocessing import crop_pad, preprocess_binary
from maskel.skeletonize import skeletonize
from scipy import ndimage as ndi

SKELETONIZE, POSTPROCESS, FEATURES = 0, 1, 2
STAGES = (SKELETONIZE, POSTPROCESS, FEATURES)
STAGE_NAMES = ("Skeletonize", "Cleanup", "Measurements")


def stage_settings(config: PipelineConfig, stage: int) -> dict[str, Any]:
    """The settings of *stage* alone that its result depends on, as a flat dict.

    Display-only settings (``show_preprocessed``, branch colouring, labels)
    are left out. The spacing belongs to stage 1: later stages take it from
    their input voxel list.
    """
    if stage == SKELETONIZE:
        settings = dataclasses.asdict(config.preprocessing)
        settings.pop("show_preprocessed", None)
        return {
            "spacing": None if config.spacing is None else list(config.spacing),
            **settings,
        }
    if stage == POSTPROCESS:
        return dataclasses.asdict(config.postprocessing)
    return {
        "fractal_dimension": config.feature_extraction.fractal_dimension,
        "radius_features": config.feature_extraction.radius_features,
    }


def settings_diff(made_with: dict[str, Any], now: dict[str, Any]) -> list[str]:
    """``"name: old -> new"`` for every setting that differs."""
    return [
        f"{key}: {_fmt(made_with.get(key))} -> {_fmt(now.get(key))}"
        for key in sorted(set(made_with) | set(now))
        if not _same(made_with.get(key), now.get(key))
    ]


# Significant digits floats are compared and shown with: spin boxes that are
# stepped (2.5 + 0.1 + ...) collect float error such as 3.700000000000001
_FLOAT_DIGITS = 6


def _round(value: Any) -> Any:
    if isinstance(value, float):
        return float(f"{value:.{_FLOAT_DIGITS}g}")
    if isinstance(value, (list, tuple)):
        return [_round(v) for v in value]
    return value


def _same(a: Any, b: Any) -> bool:
    return _round(a) == _round(b)


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, float):
        return f"{value:.{_FLOAT_DIGITS}g}"
    if isinstance(value, (list, tuple)):
        return ",".join(_fmt(v) for v in value)
    return str(value)


@dataclass(eq=False)
class Mask:
    """An input mask: the labels data of a layer, under the layer's name."""

    name: str
    image: np.ndarray


@dataclass(eq=False)
class Result:
    """One run of one stage.

    ``data`` is a VoxelList for stages 1 and 2 and a list of LabelFeatures
    for stage 3. ``parent`` is what it was made from: the `Mask` for stage
    1, the previous stage's `Result` otherwise, or None if it was loaded from
    ``source_file``. ``config`` is the whole recipe it was made with.
    """

    stage: int
    mask_name: str
    data: Any
    settings: dict[str, Any]
    config: PipelineConfig
    parent: Mask | Result | None = None
    source_file: Path | None = None
    preprocessed: np.ndarray | None = None  # stage 1 display extra
    meta: dict[str, Any] = field(default_factory=dict)  # for the caller

    @property
    def voxels(self) -> VoxelList | None:
        """The voxel list this result is, or (stage 3) was measured on."""
        if self.stage < FEATURES:
            return self.data
        return self.parent.data if isinstance(self.parent, Result) else None

    def chain(self) -> list[Result]:
        """This result and the results it was made from, earliest first."""
        chain: list[Result] = []
        result: Any = self
        while isinstance(result, Result):
            chain.insert(0, result)
            result = result.parent
        return chain

    def of_stage(self, stage: int) -> Result | None:
        """The result of *stage* in this result's chain."""
        return next((r for r in self.chain() if r.stage == stage), None)


def run_stage(
    stage: int,
    source: Mask | Result,
    config: PipelineConfig,
    *,
    intensity: Mask | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> Result:
    """Run *stage* on *source* (a `Mask` for stage 1, the previous stage's `Result` otherwise).

    *intensity* (an image named like a mask) is measured along the skeleton
    in stage 3. *progress(done, total)* is called after every object in
    stages 1 and 3.
    """
    settings = stage_settings(config, stage)
    if stage == SKELETONIZE:
        if not isinstance(source, Mask):
            raise ValueError("Skeletonize needs an input mask.")
        voxels = skeletonize(
            source.image,
            config.preprocessing,
            spacing=config.spacing,
            progress=progress,
        )
        voxels.attrs = {"stage": "skeletonize", "source": source.name}
        preprocessed = (
            preprocessed_mask(source.image, config)
            if config.preprocessing.show_preprocessed
            else None
        )
        return Result(
            stage,
            source.name,
            voxels,
            settings,
            config,
            source,
            preprocessed=preprocessed,
        )
    if not isinstance(source, Result) or source.stage != stage - 1:
        raise ValueError(
            f"{STAGE_NAMES[stage]} needs the result of "
            f"{STAGE_NAMES[stage - 1].lower()} as its input."
        )
    if stage == POSTPROCESS:
        cleaned = postprocess(source.data, config.postprocessing)
        cleaned.attrs = {**source.data.attrs, "stage": "postprocess"}
        return Result(stage, source.mask_name, cleaned, settings, config, source)
    # Always compute every table: which ones are shown or written is then a
    # display/export choice that needs no re-run.
    features = list(
        analyze(
            source.data,
            config.feature_extraction,
            summary=True,
            branches=True,
            nodes=True,
            intensity=None if intensity is None else np.asarray(intensity.image),
            progress=progress,
        )
    )
    settings["intensity_image"] = None if intensity is None else intensity.name
    return Result(stage, source.mask_name, features, settings, config, source)


def run(
    source: Mask | Result,
    config: PipelineConfig,
    start: int,
    stop: int = FEATURES,
    *,
    intensity: Mask | None = None,
    progress: bool = False,
) -> Iterator[tuple[str, int, Any]]:
    """Run the stages *start* to *stop*, each on the result of the one before.

    Yields ``("started", stage, None)`` before and ``("finished", stage,
    result)`` after every stage, so a caller (e.g. a worker thread) can
    report progress and show each result as soon as it is there. With
    *progress*, also ``("progress", stage, (done, total))`` after every
    object of stages 1 and 3.
    """
    for stage in range(start, stop + 1):
        yield "started", stage, None
        if not progress:
            source = run_stage(stage, source, config, intensity=intensity)
        else:
            source = yield from _with_progress(stage, source, config, intensity)
        yield "finished", stage, source


def _with_progress(stage, source, config, intensity):
    """Run *stage* in a helper thread, yielding its progress events; return its result."""
    events: queue.Queue = queue.Queue()

    def report(done: int, total: int) -> None:
        events.put((done, total))

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            run_stage, stage, source, config, intensity=intensity, progress=report
        )
        while not (future.done() and events.empty()):
            try:
                yield "progress", stage, events.get(timeout=0.05)
            except queue.Empty:
                pass
        return future.result()


def preprocessed_mask(image: np.ndarray, config: PipelineConfig) -> np.ndarray | None:
    """The labels image after maskel's per-label preprocessing, or None if no preprocessing is set.

    Mirrors the cropping of `maskel.skeletonize.skeletonize`, so what is
    shown is exactly what gets thinned.
    """
    pre = config.preprocessing
    if not (pre.fill_holes or pre.opening_radius or pre.closing_radius):
        return None
    mask = np.asarray(image)
    if not np.issubdtype(mask.dtype, np.integer):
        mask = mask.astype(np.int64)
    out = np.zeros(mask.shape, dtype=mask.dtype)
    pad = crop_pad(pre)
    for index, box in enumerate(ndi.find_objects(mask)):
        if box is None:
            continue
        label = index + 1
        crop = tuple(
            slice(max(s.start - pad, 0), min(s.stop + pad, n))
            for s, n in zip(box, mask.shape, strict=True)
        )
        binary = preprocess_binary(
            (mask[crop] == label).astype(np.uint8),
            opening_radius=pre.opening_radius,
            closing_radius=pre.closing_radius,
            fill_holes=pre.fill_holes,
            max_hole_size=pre.max_hole_size,
        )
        out[crop][binary.astype(bool)] = label
    return out


def load_result(path: Path | str) -> Result:
    """A stage-1 or stage-2 result from a voxel list written by maskel.

    ``*_voxels.h5`` (stage 1) can be cleaned up and measured; ``*_voxels_post.h5``
    (stage 2) can be measured. Its settings are those stored in the file.
    """
    path = Path(path)
    voxels = read_voxels(path)
    name = path.stem
    for suffix in (POSTPROCESSED_SUFFIX, SKELETON_SUFFIX):
        name = name.removesuffix(suffix)

    stage_attr = voxels.attrs.get("stage")
    if stage_attr not in ("skeletonize", "postprocess"):
        raise ValueError(
            f"'{path.name}' is not a maskel voxel list (stage attribute: {stage_attr!r})."
        )
    stored = voxels.attrs.get("config")
    config = PipelineConfig.from_dict(stored) if stored else PipelineConfig()
    # The file's own spacing wins over whatever its config says
    config.spacing = voxels.spacing
    stage = SKELETONIZE if stage_attr == "skeletonize" else POSTPROCESS
    return Result(
        stage,
        name,
        voxels,
        stage_settings(config, stage),
        config,
        None,
        source_file=path,
    )


def skeleton_labels(voxels: VoxelList) -> np.ndarray:
    """A dense labels image of *voxels*: each skeleton voxel holds its label, 0 elsewhere."""
    image = np.zeros(voxels.shape, dtype=np.int64)
    if len(voxels.coords):
        image[tuple(voxels.coords.T)] = voxels.label
    return image


def skeleton_radii(voxels: VoxelList) -> np.ndarray:
    """A dense float image of *voxels*' radii, NaN off the skeleton."""
    image = np.full(voxels.shape, np.nan, dtype=np.float32)
    if len(voxels.coords):
        image[tuple(voxels.coords.T)] = voxels.radius
    return image
