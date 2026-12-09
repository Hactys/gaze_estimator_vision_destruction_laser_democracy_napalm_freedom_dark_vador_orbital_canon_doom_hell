"""Trackers v1 et v2 sans caméra : clignements et t_capture dans step(), refus / conseils en fin de
calibration, poids de la recalibration au clic, exposition de la webcam."""
from types import SimpleNamespace

import pytest

pytest.importorskip("mediapipe")
import numpy as np  # noqa: E402

from eyetracker import utils, utils_v2  # noqa: E402
from eyetracker.utils import CAL_HEAD_MIN_SD, GazeModel  # noqa: E402


def vider_commandes(tracker):
    while not tracker._cmds.empty():
        tracker._cmds.get_nowait()()


# --- step() : clignement et t_capture -----------------------------------------------------------
@pytest.fixture
def visage(monkeypatch):
    """Le détecteur voit un visage ; les features (fx, blink) de chaque image sont lues dans une liste."""
    images = []
    points = [SimpleNamespace(x=0.4 + 0.2 * (i % 2), y=0.4 + 0.2 * (i // 2 % 2), z=0.0) for i in range(478)]

    def detect(image, ts):
        return SimpleNamespace(face_landmarks=[points], face_blendshapes=[], facial_transformation_matrixes=[])

    def extract(result, w, h):
        fx, blink = images.pop(0)
        return np.array([fx, 0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.5, 0.5, 0.1]), blink

    for module in (utils, utils_v2):
        monkeypatch.setattr(module, "extract_features", extract)

    def preparer(tracker, sequence):
        tracker.landmarker.detect_for_video = detect
        images.extend(sequence)
    return preparer


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_step_une_image_de_retard_et_t_capture(faux_tracker, visage, version):
    t = faux_tracker(version)
    visage(t, [(0.0, 0.0)] * 4)
    instants = []
    for _ in range(4):
        t.step()
        instants.append(t.now)
        assert t.last_valid is None or t.last_valid == t.now
    assert t.t_capture == instants[-2]                # le regard courant vient de l'image précédente
    assert t.last_valid == instants[-1] and t.usable
    assert len(t.raw_hist) == 3                       # chaque image sort au tour suivant


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_step_jette_l_image_qui_precede_le_clignement(faux_tracker, visage, version):
    t = faux_tracker(version)
    aberrante = 0.3                                    # fallback : x = 0,5 + 3 fx -> 1,4 (hors de l'écran)
    visage(t, [(0.0, 0.0)] * 4 + [(aberrante, 0.4), (0.0, 0.9)] + [(0.0, 0.0)] * 8)
    xs = []
    for _ in range(14):
        t.step()
        xs.append(t.gaze[0])
    assert max(xs) == pytest.approx(0.5)
    assert all(abs(r[0] - 0.5) < 1e-9 for r in t.raw_hist)


def test_reset_efface_t_capture(faux_tracker, visage):
    t = faux_tracker("v1")
    visage(t, [(0.0, 0.0)] * 3)
    for _ in range(3):
        t.step()
    assert t.t_capture is not None
    t.recenter()
    vider_commandes(t)
    assert t.t_capture is None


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
