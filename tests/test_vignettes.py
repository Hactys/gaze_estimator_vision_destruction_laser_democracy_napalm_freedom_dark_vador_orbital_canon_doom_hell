"""Vignettes des yeux (vignettes.py), leur enregistrement par le tracker v2 (image courante,
échantillons de calibration) et par le banc (yeux.npz)."""
import random
from types import SimpleNamespace

import pytest

pytest.importorskip("mediapipe")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from eyetracker import utils_v2, vignettes  # noqa: E402
from eyetracker.banc import app, protocole  # noqa: E402
from eyetracker.utils import EYE_A, EYE_B  # noqa: E402
from test_banc_app import FauxTracker, fenetre, phase_courte  # noqa: E402,F401
from test_v2_geometrie import cam, regarder, tete  # noqa: E402,F401


def visage_plat():
    """Landmarks (478, 3) : deux yeux horizontaux de 60 px (A à gauche, B à droite), iris 6 px sous
    la ligne des coins ; image grise avec un disque noir sur chaque iris."""
    lmk = np.zeros((478, 3))
    img = np.full((240, 320), 200, np.uint8)
    for eye, (ext, inn) in ((EYE_A, (60, 120)), (EYE_B, (260, 200))):
        lmk[eye["outer"], :2] = (ext, 100)
        lmk[eye["inner"], :2] = (inn, 100)
        cx = (ext + inn) / 2
        lmk[eye["iris"], :2] = (cx + 6 * np.sign(inn - ext), 106)   # vers le coin interne
        cv2.circle(img, (int(lmk[eye["iris"], 0]), 106), 5, 0, -1)
    return lmk, img


def test_transformation_place_les_coins():
    lmk, _ = visage_plat()
    h, w = vignettes.TAILLE
    for eye in (EYE_A, EYE_B):
        m = vignettes.transformation(lmk, eye)
        for coin, x in (("outer", vignettes.COINS_X[0]), ("inner", vignettes.COINS_X[1])):
            np.testing.assert_allclose(m @ [*lmk[eye[coin], :2], 1.0], [x * w, vignettes.CENTRE_Y * h], atol=1e-9)
    assert np.linalg.det(vignettes.transformation(lmk, EYE_A)[:, :2]) > 0    # A : rotation
    assert np.linalg.det(vignettes.transformation(lmk, EYE_B)[:, :2]) < 0    # B : miroir


def test_transformation_invariante_au_roulis_et_a_l_echelle():
    lmk, _ = visage_plat()
    ref = vignettes.transformation(lmk, EYE_A) @ [*lmk[EYE_A["iris"], :2], 1.0]
    a = np.radians(20)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * 1.7
    lmk2 = lmk.copy()
    lmk2[:, :2] = lmk[:, :2] @ rot.T + (30, -10)
    np.testing.assert_allclose(vignettes.transformation(lmk2, EYE_A) @ [*lmk2[EYE_A["iris"], :2], 1.0], ref, atol=1e-9)


def test_coins_confondus():
    lmk = np.zeros((478, 3))
    assert vignettes.transformation(lmk, EYE_A) is None
    assert vignettes.vignettes_yeux(np.zeros((10, 10), np.uint8), lmk) is None


def test_vignettes_yeux_iris_au_meme_endroit_dans_les_deux_yeux():
    lmk, img = visage_plat()
    v = vignettes.vignettes_yeux(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), lmk)
    assert v.shape == (2, *vignettes.TAILLE) and v.dtype == np.uint8
    h, w = vignettes.TAILLE
    s = (vignettes.COINS_X[1] - vignettes.COINS_X[0]) * w / 60
    attendu = (round(h / 2 + 6 * s), round(w / 2 + 6 * s))          # iris décalé vers le coin interne, en bas
    for oeil in v:
        y, x = np.unravel_index(np.argmin(cv2.GaussianBlur(oeil, (5, 5), 0)), oeil.shape)
        assert abs(y - attendu[0]) <= 1 and abs(x - attendu[1]) <= 1


# --- tracker v2 -----------------------------------------------------------------------------------
def test_tracker_v2_enregistre_les_yeux_seulement_si_demande(faux_tracker, monkeypatch):
    lmk, img = visage_plat()
    points = [SimpleNamespace(x=p[0] / 640, y=p[1] / 480, z=0.0) for p in lmk]

    def extract(result, w, h, *a):
        return np.array([0.0, 0.0, 0.0, 0.4, 0.3, 0.0, 0.0, 0.5, 0.5, 0.1]), 0.0
    monkeypatch.setattr(utils_v2, "extract_features", extract)
    t = faux_tracker("v2")
    t.landmarker.detect_for_video = lambda image, ts: SimpleNamespace(
        face_landmarks=[points], face_blendshapes=[], facial_transformation_matrixes=[])
    t.step()
    assert t.yeux is None
    t.enregistrer_yeux = True
    t.step()
    assert t.yeux["vignettes"].shape == (2, *vignettes.TAILLE)
    assert t.yeux["landmarks"].shape == (len(utils_v2.LANDMARKS_UTILES), 3)


def test_calibration_exporte_les_vignettes(tete, cam):
    etat = random.getstate()
    random.seed(0)
    try:
        cal = utils_v2.Calibration3D()
    finally:
        random.setstate(etat)
    rng, t, k = np.random.default_rng(0), 0.0, 0
    while not cal.done:
        lmk = regarder(tete, cal.target, cam, *rng.normal(0, 2.0 if cal.kind == "head" else 0.2, 2))
        vign = None if k % 7 == 0 else np.full((2, 4, 6), k % 250, np.uint8)
        cal.update(t, (lmk, 0.0, 0.3, vign))
        t += 0.04
        k += 1
    cal.fit(cam)
    e = cal.echantillons
    assert e["vignettes"].shape == (len(e["cible"]), 2, 4, 6)
    assert 0 < (~e["vignettes_ok"]).sum() < len(e["cible"])
    assert not e["vignettes"][~e["vignettes_ok"]].any()


def test_calibration_sans_vignettes_n_exporte_rien(tete, cam):
    cal = utils_v2.Calibration3D(head_phase=False)
    rng, t = np.random.default_rng(1), 0.0
    while not cal.done:
        cal.update(t, (regarder(tete, cal.target, cam, *rng.normal(0, 0.2, 2)), 0.0, 0.3))
        t += 0.04
    cal.fit(cam)
    assert "vignettes" not in cal.echantillons


# --- banc -------------------------------------------------------------------------------------------
class TrackerYeux(FauxTracker):
    def step(self):
        super().step()
        self.yeux = {"vignettes": np.full((2, 36, 60), self.frame_id % 250, np.uint8),
                     "landmarks": np.zeros((len(utils_v2.LANDMARKS_UTILES), 3), np.float32)}
        return True


def test_banc_enregistre_les_yeux(fenetre, tmp_path):
    cfg, ecran, rendu = fenetre
    tr = TrackerYeux()
    e = protocole.Essai("fixation", 0, 0.3, cible=protocole.CENTRE)
    p = app.Passation(cfg, ecran, tr, rendu, [phase_courte("fixation", [e])], auto=True, session={})
    p.phase(p.phases[0], 1, 1)
    assert p.lignes and len(p.yeux) == len(p.lignes)
    chemin = app.enregistrer_yeux(tmp_path, p.lignes, p.yeux)
    d = np.load(chemin)
    assert d["vignettes"].shape == (len(p.lignes), 2, 36, 60)
    np.testing.assert_allclose(d["t"], [li["t"] for li in p.lignes])
    assert d["ligne"].tolist() == list(range(len(p.lignes)))
    assert d["indices"].tolist() == list(utils_v2.LANDMARKS_UTILES)
    assert app.enregistrer_yeux(tmp_path / "vide", p.lignes, []) is None
