"""Trackers v1 et v2 sans caméra : clignements et t_capture dans step(), refus / conseils en fin de
calibration, poids de la recalibration au clic, exposition de la webcam."""
from types import SimpleNamespace

import pytest

pytest.importorskip("mediapipe")
import numpy as np  # noqa: E402

from eyetracker import utils, utils_v2  # noqa: E402
from eyetracker.utils import CAL_HEAD_MIN_SD, GazeModel  # noqa: E402


# --- webcam : exposition --------------------------------------------------------------------------
def test_fixer_exposition():
    import cv2

    class Cap:
        def __init__(self, backend, accepte=True):
            self.backend, self.accepte, self.reglages = backend, accepte, {}

        def getBackendName(self):
            return self.backend

        def set(self, prop, valeur):
            self.reglages[prop] = valeur
            return self.accepte

    cap = Cap("V4L2")
    assert utils.fixer_exposition(cap, 150)
    assert cap.reglages == {cv2.CAP_PROP_AUTO_EXPOSURE: 1, cv2.CAP_PROP_EXPOSURE: 150}
    cap = Cap("DSHOW")
    utils.fixer_exposition(cap, -5)
    assert cap.reglages[cv2.CAP_PROP_AUTO_EXPOSURE] == 0.25
    assert not utils.fixer_exposition(Cap("V4L2", accepte=False), 150)
