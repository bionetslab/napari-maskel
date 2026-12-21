"""Running a recipe on every image of a folder, as `maskel run` does (Reviewer 1).

No Qt here: the widget runs `run_folder` in a worker thread and shows its events.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from maskel.config import PipelineConfig
from maskel.io.images import HDF5_EXTENSIONS, IMAGE_EXTENSIONS
from maskel.pipeline import run


def folder_inputs(folder: Path) -> list[Path]:
    """The images maskel can read directly in *folder*, sorted by name."""
    extensions = IMAGE_EXTENSIONS | HDF5_EXTENSIONS
    return sorted(
        p
        for p in Path(folder).iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    )


def run_folder(
    paths: list[Path], out_dir: Path, config: PipelineConfig
) -> Iterator[tuple[int, int, Path]]:
    """Run all three stages on every path, writing what *config* asks for to *out_dir*.

    Yields ``(index, total, path)`` before each image (index from 1). Outputs
    are named after the file stem, numbered from the second repeat on. An
    image that fails stops the run with its name in the error.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seen: dict[str, int] = {}
    for index, path in enumerate(paths, start=1):
        yield index, len(paths), path
        seen[path.stem] = seen.get(path.stem, 0) + 1
        name = path.stem if seen[path.stem] == 1 else f"{path.stem}_{seen[path.stem]}"
        try:
            run(path, out_dir, config, name=name)
        except Exception as e:  # report which image failed
            raise RuntimeError(f"{path.name}: {e}") from e
