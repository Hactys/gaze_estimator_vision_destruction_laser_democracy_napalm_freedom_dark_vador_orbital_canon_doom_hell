"""Résolution de capture : défaut 1280x720, relecture de la résolution obtenue, repli."""
import cv2
import numpy as np
import pytest

from eyetracker import config, utils


def faux_cv(monkeypatch, acceptees, journal=None):
    """VideoCapture factice : n'accepte que les résolutions de `acceptees` (sinon, garde la précédente
    ou, si la résolution demandée est refusée et que `acceptees` est vide, ne donne aucune image)."""
    class Camera:
        def __init__(self, index):
            self.taille = (640, 480)
            self.demandee = None
            if journal is not None:
                journal.append(self)

        def isOpened(self):
            return True

        def set(self, prop, valeur):
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                self.l = int(valeur)
            elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
                self.demandee = (self.l, int(valeur))
                if self.demandee in acceptees:
                    self.taille = self.demandee
            return True

        def get(self, prop):
            return {cv2.CAP_PROP_FRAME_WIDTH: self.taille[0], cv2.CAP_PROP_FRAME_HEIGHT: self.taille[1]}.get(prop, 0)

        def read(self):
            if self.demandee is not None and self.demandee != self.taille and self.demandee[0] > 1280:
                return False, None
            return True, np.zeros((self.taille[1], self.taille[0], 3), np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Camera)


def test_defaut_1280x720():
    assert config.DEFAUTS["avance"]["resolution_camera"] == [1280, 720]
    assert (utils.CAM_WIDTH, utils.CAM_HEIGHT) == (1280, 720)


def test_resolution_obtenue_acceptee(monkeypatch):
    faux_cv(monkeypatch, {(1280, 720)})
    cap = utils.ouvrir_camera(0, (1280, 720))
    assert utils.resolution_obtenue(cap, (1280, 720)) == (1280, 720)


def test_resolution_refusee_est_relue(monkeypatch):
    faux_cv(monkeypatch, set())
    cap = utils.ouvrir_camera(0, (1280, 720))
    assert utils.resolution_obtenue(cap, (1280, 720)) == (640, 480)


def test_message_de_repli(monkeypatch, capsys):
    faux_cv(monkeypatch, set())
    utils.ouvrir_camera(0, (1280, 720))
    sortie = capsys.readouterr().out
    assert "[CAMERA]" in sortie and "1280x720" in sortie and "640x480" in sortie


def test_repli_sans_image_vers_resolution_inferieure(monkeypatch):
    faux_cv(monkeypatch, {(1280, 720)})
    cap = utils.ouvrir_camera(0, (1920, 1080))
    assert utils.resolution_obtenue(cap, (1920, 1080)) == (1280, 720)


def test_resolution_obtenue_valeur_inconnue():
    class Muette:
        def get(self, prop):
            return 0
    assert utils.resolution_obtenue(Muette(), (1280, 720)) == (1280, 720)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_tracker_expose_resolution(faux_tracker, version):
    t = faux_tracker(version, resolution=(1280, 720))
    try:
        assert t.resolution_demandee == (1280, 720)
        assert t.resolution == (640, 480)   # la caméra factice de conftest reste en 640x480
    finally:
        t.cap.release()
