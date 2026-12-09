import pytest

from eyetracker import actions


@pytest.fixture(autouse=True)
def reglages_actions_isoles():
    """config.charger modifie les réglages globaux de actions (voix, telegram) : on les restaure."""
    avant = actions.etat()
    yield
    actions.configurer(**avant)


@pytest.fixture
def faux_tracker(monkeypatch):
    """Fabrique de GazeTracker v1 / v2 sans webcam ni réseau MediaPipe : la caméra renvoie
    `tracker.cap.image` (gris moyen) et le détecteur ne voit jamais de visage."""
    pytest.importorskip("mediapipe")
    from types import SimpleNamespace

    import cv2
    import numpy as np

    from eyetracker import utils, utils_v2

    class Camera:
        def __init__(self, index):
            self.image = np.full((480, 640, 3), 128, np.uint8)

        def isOpened(self):
            return True

        def set(self, *args):
            return True

        def get(self, prop):
            return {cv2.CAP_PROP_FRAME_WIDTH: 640, cv2.CAP_PROP_FRAME_HEIGHT: 480}.get(prop, 0)

        def read(self):
            return True, self.image.copy()

        def release(self):
            pass

    class Detecteur:
        def detect_for_video(self, image, ts):
            return SimpleNamespace(face_landmarks=[], face_blendshapes=[], facial_transformation_matrixes=[])

        def close(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Camera)
    monkeypatch.setattr(utils.FaceLandmarker, "create_from_options", lambda options: Detecteur())
    for module in (utils, utils_v2):
        monkeypatch.setattr(module, "ensure_model", lambda: None)

    def fabrique(version="v1", **kw):
        return (utils_v2 if version == "v2" else utils).GazeTracker(**kw)
    return fabrique
