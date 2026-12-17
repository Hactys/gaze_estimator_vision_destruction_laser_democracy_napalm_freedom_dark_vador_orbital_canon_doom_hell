"""Évaluation hors ligne des sources d'apparence (banc/yeux.py) sur une passation synthétique : tête
3D de test_v2_geometrie, vignettes rendues par banc/oeil_synthetique depuis les vrais angles, et un
iris dont la position verticale est faussée à chaque cible (comme une paupière qui masque le haut de
l'iris). La géométrie de la v2 en souffre, l'apparence non : la chaîne doit le voir."""
import random

import pytest

pytest.importorskip("mediapipe")
import numpy as np  # noqa: E402

from eyetracker import utils_v2 as v2  # noqa: E402
from eyetracker.banc import analyse, oeil_synthetique, yeux  # noqa: E402
from eyetracker.utils import EYE_A, EYE_B  # noqa: E402
from test_v2_geometrie import angles_pour, cam, image, pose, tete  # noqa: E402,F401

BIAIS_IRIS_PX = 0.4     # biais vertical de l'iris, tiré pour chaque cible (pixels caméra, ~2° de regard)


def vue(tete, cam, cible, rng, biais, sd_deg=0.2, sd_cm=0.1):
    rot, pos = pose(*rng.normal(0, sd_deg, 2), rng.normal(0, sd_cm, 3))
    ang = angles_pour(tete, rot, pos, cible)
    lmk = image(tete, rot, pos, ang, cam)
    for eye in (EYE_A, EYE_B):
        lmk[eye["iris"], 1] += biais + rng.normal(0, 0.2)
    return lmk, oeil_synthetique.rendre_yeux(*ang, rng=rng)


def passation_synthetique(dossier, tete, cam, graine=0):
    rng = np.random.default_rng(graine)
    etat = random.getstate()
    random.seed(graine)
    try:
        cal = v2.Calibration3D()
    finally:
        random.setstate(etat)
    t, biais = 0.0, {}
    while not cal.done:
        b = biais.setdefault(cal.idx, rng.normal(0, BIAIS_IRIS_PX))
        tete_bouge = cal.kind == "head"
        lmk, vign = vue(tete, cam, cal.target, rng, b, *((3.0, 1.0) if tete_bouge else (0.2, 0.1)))
        cal.update(t, (lmk, 0.0, 0.3, vign))
        t += 0.12          # ~16 images par cible fixe, comme une vraie calibration à 30 images/s après rejets
    head, *_ = cal.fit(cam)
    np.savez_compressed(dossier / "echantillons_calibration.npz", **cal.echantillons)
    np.savez_compressed(dossier / "calibration.npz", pts=head.pts, eyes=head.eyes, f_ratio=np.array(cam.f / cam.w))

    essais, lignes, ligne_yeux, vignettes, landmarks = [], [], [], [], []
    for i, cible in enumerate([(0.5, 0.5), (0.2, 0.2), (0.8, 0.8), (0.2, 0.8), (0.8, 0.2), (0.5, 0.1), (0.4, 0.9)]):
        essais.append({"phase": "fixation", "index": i, "duree": 1.0, "cible": list(cible), "trajectoire": None,
                       "zone": None, "exclusion": 0.1, "debut": float(i), "guide": None, "fin": i + 1.0})
        b = rng.normal(0, BIAIS_IRIS_PX)
        for k in range(15):
            lmk, vign = vue(tete, cam, cible, rng, b)
            tt = i + 0.2 + 0.04 * k
            lignes.append({"t": tt, "phase": "fixation", "essai": i, "valide": 1, "gx": cible[0], "gy": cible[1],
                           "rx": cible[0], "ry": cible[1], "yaw": 0.0, "pitch": 0.0, "dist": 50.0, "t_capture": tt,
                           "t_sortie": tt, "t_affiche": tt, "ap": 0.3, "fl": 0.0, "bv": 0.0, "lum": 100.0})
            ligne_yeux.append(len(lignes) - 1)
            vignettes.append(vign)
            landmarks.append(lmk[v2.LANDMARKS_UTILES])
    session = {"ecran": {"w": 1000, "h": 1000}, "phases": [
        {"nom": "fixation", "titre": "Fixations", "consigne": [], "essais": essais}]}
    analyse.enregistrer(dossier, session, lignes)
    np.savez_compressed(dossier / "yeux.npz", ligne=np.array(ligne_yeux), t=np.array([li["t"] for li in lignes]),
                        vignettes=np.array(vignettes), landmarks=np.array(landmarks, dtype=np.float32),
                        indices=np.array(v2.LANDMARKS_UTILES))


@pytest.fixture(scope="module")
def dossier(tmp_path_factory, tete, cam):
    d = tmp_path_factory.mktemp("yeux")
    passation_synthetique(d, tete, cam)
    return d


def test_rendu_synthetique_suit_le_regard():
    rng = np.random.default_rng(0)
    bas = oeil_synthetique.rendre(0.0, 0.3, bruit=0, rng=rng).astype(float)
    haut = oeil_synthetique.rendre(0.0, -0.3, bruit=0, rng=rng).astype(float)
    ys = np.arange(bas.shape[0])
    sombre_bas = ((255 - bas[:, 25:35]).sum(axis=1) * ys).sum() / (255 - bas[:, 25:35]).sum()
    sombre_haut = ((255 - haut[:, 25:35]).sum(axis=1) * ys).sum() / (255 - haut[:, 25:35]).sum()
    assert sombre_bas > sombre_haut
    paires = oeil_synthetique.rendre_yeux(0.3, 0.0, bruit=0, rng=rng)
    assert paires.shape == (2, 36, 60) and paires.dtype == np.uint8
    colonne = [np.argmin(p[18].astype(float)) for p in paires]   # l'iris part à droite dans A, à gauche dans B
    assert colonne[0] > 30 > colonne[1]


def test_charger(dossier, tete, cam):
    cal = yeux.charger_calibration(dossier)
    assert cal["vignettes"].shape[1:] == (2, 36, 60) and len(cal["vignettes"]) == len(cal["cible"])
    fix = yeux.charger_fixations_yeux(dossier, yeux.tete_de_calibration(dossier, (cam.w, cam.h)))
    assert len(fix["cible"]) == 7 * 15 and fix["vignettes"].shape == (105, 2, 36, 60)


def test_l_apparence_bat_une_geometrie_faussee(dossier):
    res = yeux.evaluer(dossier, cnn=False)
    v2_logo, pix_logo = res["logo"]["v2"][0], res["logo"]["pixels (ridge sur ACP)"][0]
    assert pix_logo < 0.6 * v2_logo
    v2_tr, pix_tr = res["transfert"]["v2"][0], res["transfert"]["pixels (ridge sur ACP)"][0]
    assert pix_tr < 0.6 * v2_tr
    assert all(0 < c < 50 for c in res["cout_ms"].values())
    assert "pixels (ridge sur ACP)" in yeux.texte(res)


def test_sans_vignettes(monkeypatch, tmp_path):
    monkeypatch.setattr(yeux.vertical, "charger_calibration", lambda d: {"cible": np.zeros((3, 2))})
    assert yeux.charger_calibration(tmp_path) is None
    with pytest.raises(ValueError, match="enregistrer-yeux"):
        yeux.evaluer(tmp_path)
    assert yeux.charger_fixations_yeux(tmp_path, None) is None
