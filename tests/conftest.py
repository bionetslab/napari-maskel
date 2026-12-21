import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest


def cross_mask(size: int = 32) -> np.ndarray:
    """A single cross: one junction and four end branches."""
    img = np.zeros((size, size), dtype=np.uint8)
    img[size // 2, 2 : size - 2] = 1
    img[2 : size - 2, size // 2] = 1
    return img


def two_object_mask() -> np.ndarray:
    """Two crosses with labels 1 and 2, the first with a short extra spur."""
    img = np.zeros((40, 80), dtype=np.int32)
    img[20, 4:36] = 1
    img[4:36, 20] = 1
    img[10:13, 20] = 1
    img[14, 21:24] = 1  # short spur off the vertical arm
    img[20, 44:76] = 2
    img[4:36, 60] = 2
    return img


@pytest.fixture
def mask():
    return two_object_mask()
