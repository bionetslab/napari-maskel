"""A small wiggling biceps and the running stage, shown under the run button.

While a stage runs it reads "1/3 Skeletonizing…", "2/3 Cleaning…" or
"3/3 Measuring…", next to the maskel arm (``resources/biceps.png``, made by
``scripts/make_biceps_icon.py``) tilting back and forth. When idle it is empty.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import QPixmap, QTransform
from qtpy.QtWidgets import QHBoxLayout, QLabel, QWidget

_BICEPS = Path(__file__).parent / "resources" / "biceps.png"
IDLE = "idle"
# What the indicator says while each stage runs
STAGE_VERBS = ("1/3 Skeletonizing…", "2/3 Cleaning…", "3/3 Measuring…")
_FRAME_MS = 40
# The biceps: height in px, wiggle amplitude in degrees, period in s
_ICON_HEIGHT = 20
_WIGGLE_DEG = 14
_WIGGLE_PERIOD = 0.7


class StageIndicator(QWidget):
    """A wiggling biceps and the running stage ("Skeletonizing…"); empty when idle.

    It keeps its height when idle, so the widgets below it do not jump.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        biceps = QPixmap(str(_BICEPS))
        self._biceps = biceps.scaledToHeight(_ICON_HEIGHT, Qt.SmoothTransformation)
        side = int(math.hypot(self._biceps.width(), self._biceps.height())) + 2
        self.icon = QLabel()
        self.icon.setFixedSize(side, side)
        self.icon.setAlignment(Qt.AlignCenter)
        self.label = QLabel()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.icon)
        layout.addWidget(self.label, 1)
        self.setFixedHeight(side)
        self.phase: int | str = IDLE
        self._start = time.monotonic()
        self._timer = QTimer(self)
        self._timer.setInterval(_FRAME_MS)
        self._timer.timeout.connect(self._wiggle)

    @property
    def text(self) -> str:
        return self.label.text()

    def set_phase(self, phase: int | str) -> None:
        self.phase = phase
        if phase == IDLE:
            self._timer.stop()
            self.icon.clear()
            self.label.setText("")
            return
        # A stage number, or any other text (e.g. a folder run's file)
        self.label.setText(STAGE_VERBS[phase] if isinstance(phase, int) else phase)
        self._start = time.monotonic()
        self._wiggle()
        self._timer.start()

    def set_progress(self, done: int, total: int) -> None:
        """Add how many objects of the running stage are done (with more than one object)."""
        if not isinstance(self.phase, int):
            return
        verb = STAGE_VERBS[self.phase]
        self.label.setText(f"{verb} {done}/{total} objects" if total > 1 else verb)

    def _wiggle(self) -> None:
        t = time.monotonic() - self._start
        angle = _WIGGLE_DEG * math.sin(2 * math.pi * t / _WIGGLE_PERIOD)
        turned = self._biceps.transformed(
            QTransform().rotate(angle), Qt.SmoothTransformation
        )
        self.icon.setPixmap(turned)
