"""Réglages de la webcam : format MJPG, cadence fixe (V4L2), gain. Caméra et ioctl factices."""
import struct

import cv2
import numpy as np
import pytest

from eyetracker import config, utils

MJPG = cv2.VideoWriter_fourcc(*"MJPG")
YUYV = cv2.VideoWriter_fourcc(*"YUYV")


class Camera:
    """VideoCapture factice : journal des `set`, format YUYV au départ, MJPG accepté ou non."""
    instances = []

    def __init__(self, index, mjpg_ok=True):
        self.index, self.mjpg_ok = index, mjpg_ok
        self.journal = []
        self.props = {cv2.CAP_PROP_FOURCC: float(YUYV), cv2.CAP_PROP_FRAME_WIDTH: 640.0,
                      cv2.CAP_PROP_FRAME_HEIGHT: 480.0, cv2.CAP_PROP_FPS: 30.0}
        Camera.instances.append(self)

    def isOpened(self):
        return True

    def set(self, prop, valeur):
        self.journal.append((prop, valeur))
        self.props[prop] = float(valeur)
        return True

    def get(self, prop):
        return self.props.get(prop, 0.0)

    def read(self):
        if int(self.props[cv2.CAP_PROP_FOURCC]) == MJPG and not self.mjpg_ok:
            return False, None
        return True, np.zeros((int(self.props[cv2.CAP_PROP_FRAME_HEIGHT]),
                               int(self.props[cv2.CAP_PROP_FRAME_WIDTH]), 3), np.uint8)

    def release(self):
        pass


@pytest.fixture
def camera(monkeypatch):
    """Remplace cv2.VideoCapture ; retourne une fonction qui règle l'acceptation du MJPG."""
    Camera.instances = []
    etat = {"mjpg_ok": True}
    monkeypatch.setattr(cv2, "VideoCapture", lambda i: Camera(i, etat["mjpg_ok"]))
    appels = []
    monkeypatch.setattr(utils, "desactiver_cadence_dynamique", lambda index: appels.append(index) or True)
    etat["cadence"] = appels
    return etat


def test_mjpg_demande_avant_la_resolution(camera, capsys):
    cap = utils.ouvrir_camera(0, (1280, 720))
    props = [p for p, _ in cap.journal]
    assert (cv2.CAP_PROP_FOURCC, MJPG) in cap.journal
    assert props.index(cv2.CAP_PROP_FOURCC) < props.index(cv2.CAP_PROP_FRAME_WIDTH)
    assert int(cap.get(cv2.CAP_PROP_FOURCC)) == MJPG
    sortie = capsys.readouterr().out
    assert "[CAMERA] 1280x720 MJPG" in sortie and "images/s" in sortie


def test_repli_sur_le_format_d_origine_si_mjpg_refuse(camera):
    camera["mjpg_ok"] = False
    cap = utils.ouvrir_camera(0, (1280, 720))
    assert cap.read()[0] and int(cap.get(cv2.CAP_PROP_FOURCC)) == YUYV
    assert (cv2.CAP_PROP_FOURCC, MJPG) in cap.journal and (cv2.CAP_PROP_FOURCC, YUYV) in cap.journal


def test_cadence_fixe_et_gain(camera, capsys):
    cap = utils.ouvrir_camera(2, (640, 480), gain=90)
    assert camera["cadence"] == [2]                                   # auto-exposition : cadence fixée
    assert (cv2.CAP_PROP_GAIN, 90) in cap.journal
    assert "gain" in capsys.readouterr().out


def test_sans_gain_ni_cadence_fixe(camera):
    cap = utils.ouvrir_camera(0, (640, 480), cadence_fixe=False)
    assert camera["cadence"] == [] and all(p != cv2.CAP_PROP_GAIN for p, _ in cap.journal)


def test_exposition_fixe_rend_la_cadence_inutile(camera, monkeypatch):
    fixees = []
    monkeypatch.setattr(utils, "fixer_exposition", lambda cap, v: fixees.append(v) or True)
    utils.ouvrir_camera(0, (640, 480), exposition=150)
    assert fixees == [150] and camera["cadence"] == []


# --- désactivation de la cadence dynamique (ioctl V4L2) -----------------------------------------
def test_desactiver_cadence_dynamique_ioctl(monkeypatch, capsys):
    import fcntl
    import os
    vus = {}
    monkeypatch.setattr(utils.sys, "platform", "linux")
    monkeypatch.setattr(os, "open", lambda chemin, mode: vus.setdefault("chemin", chemin) and 42)
    monkeypatch.setattr(os, "close", lambda fd: vus.setdefault("ferme", fd))
    monkeypatch.setattr(fcntl, "ioctl", lambda fd, req, arg: vus.update(fd=fd, req=req, arg=bytes(arg)) or 0)
    assert utils.desactiver_cadence_dynamique(3) is True
    assert vus["chemin"] == "/dev/video3" and vus["fd"] == 42 and vus["ferme"] == 42
    assert vus["req"] == utils.VIDIOC_S_CTRL == 0xC008561C
    assert vus["arg"] == struct.pack("Ii", utils.V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0)
    assert "cadence" in capsys.readouterr().out


def test_desactiver_cadence_dynamique_refusee(monkeypatch, capsys):
    import fcntl
    import os
    monkeypatch.setattr(utils.sys, "platform", "linux")
    monkeypatch.setattr(os, "open", lambda chemin, mode: 7)
    monkeypatch.setattr(os, "close", lambda fd: None)

    def refus(fd, req, arg):
        raise OSError(22, "Invalid argument")
    monkeypatch.setattr(fcntl, "ioctl", refus)
    assert utils.desactiver_cadence_dynamique(0) is False
    assert "non disponible" in capsys.readouterr().out
    monkeypatch.setattr(os, "open", lambda chemin, mode: (_ for _ in ()).throw(FileNotFoundError(chemin)))
    assert utils.desactiver_cadence_dynamique(0) is False


def test_desactiver_cadence_dynamique_hors_linux(monkeypatch):
    monkeypatch.setattr(utils.sys, "platform", "win32")
    assert utils.desactiver_cadence_dynamique(0) is False


# --- réglages -----------------------------------------------------------------------------------------
def test_reglages_par_defaut():
    av = config.DEFAUTS["avance"]
    assert av["cadence_fixe"] is True and av["gain_camera"] == 0
    assert config.BORNES["avance.gain_camera"] == (0, 1000)


def test_trackers_transmettent_gain_et_cadence(monkeypatch):
    from eyetracker import utils_v2
    recus = []

    def faux_ouvrir(index, resolution, exposition=0, gain=0, cadence_fixe=True):
        recus.append((exposition, gain, cadence_fixe))
        raise RuntimeError("arrêt")              # on ne va pas plus loin que l'ouverture
    for m in (utils, utils_v2):
        monkeypatch.setattr(m, "ouvrir_camera", faux_ouvrir)
        monkeypatch.setattr(m, "ensure_model", lambda: None)
        with pytest.raises(RuntimeError):
            m.GazeTracker(exposure=5, gain=80, cadence_fixe=False)
    assert recus == [(5, 80, False), (5, 80, False)]


# --- banc : une caméra trop lente est signalée --------------------------------------------------------
def test_banc_signale_une_cadence_trop_basse():
    from eyetracker.banc import analyse
    from eyetracker.banc.protocole import Unites
    r = dict(graine=1, signal=dict(perte_globale=0.0, frequence=10.0, trou_max=0.1), latence={"pipeline": 0.1})
    lim = " ".join(analyse.synthese(r, Unites(1920, 1080))["limites"])
    assert "10 images/s" in lim and "cadence_fixe" in lim
    r["signal"]["frequence"] = 28.0
    assert "images/s" not in " ".join(analyse.synthese(r, Unites(1920, 1080))["limites"])
