"""Ancrage de l'échelle du modèle v2 sur la taille physique de l'écran, terme d'ouverture réservé aux
calibrations avec cibles à plisser, et mesures de diagnostic (position de la tête, landmarks) pour le
rejeu hors ligne. Monde synthétique de test_v2_geometrie (fenêtre de 30 x 18 cm), graines fixes."""
import random
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mediapipe")

from eyetracker import utils_v2 as v2  # noqa: E402

import test_v2_geometrie as g  # noqa: E402

LARGEUR_CM, HAUTEUR_CM = 30.0, 18.0
TAILLE = (1800, 1080)       # pixels carrés : 30 x 18 cm


# --- echelle_fenetre / a priori ----------------------------------------------------------------------
def test_echelle_fenetre():
    sx, sy, sig = v2.echelle_fenetre(TAILLE, LARGEUR_CM, 0.2)
    assert sx == pytest.approx(1 / LARGEUR_CM) and sy == pytest.approx(1 / HAUTEUR_CM) and sig == 0.2
    for taille, largeur, sigma in ((TAILLE, LARGEUR_CM, 0), (None, LARGEUR_CM, 0.2), (TAILLE, None, 0.2),
                                   (TAILLE, 0.0, 0.2), ((0, 1080), LARGEUR_CM, 0.2), (TAILLE, LARGEUR_CM, -1)):
        assert v2.echelle_fenetre(taille, largeur, sigma) is None


def test_a_priori_echelle():
    assert v2.a_priori_echelle(None)(np.zeros(v2.N_PARAMS)).size == 0
    ech = v2.echelle_fenetre(TAILLE, LARGEUR_CM, 0.1)
    p = np.zeros(v2.N_PARAMS)
    p[0], p[4] = ech[0], ech[1]
    np.testing.assert_allclose(v2.a_priori_echelle(ech)(p), 0.0, atol=1e-12)
    p[4] = 2 * ech[1]                     # échelle verticale doublée : 10 écarts-types
    assert v2.a_priori_echelle(ech)(p)[3] == pytest.approx(10.0)


# --- ajustement --------------------------------------------------------------------------------------------
def obs_ambigues(rng, n=200):
    """Tête immobile à 50 cm : l'échelle de l'affine et le gain des angles ne se distinguent pas."""
    ang = rng.uniform(-0.2, 0.2, (n, 2))
    return {"O": np.tile([0.0, 0.0, 50.0], (n, 1)), "R": np.tile(np.eye(3), (n, 1, 1)), "ang": ang,
            "bv": np.zeros(n), "ap": np.zeros(n)}


def test_fit_avec_ancrage_tient_l_echelle_physique():
    rng = np.random.default_rng(0)
    obs = obs_ambigues(rng)
    vrai = np.zeros(v2.N_PARAMS)
    # vérité : échelle 3 fois trop grande compensée par un gain des angles 3 fois trop petit
    vrai[v2.P_SCREEN:v2.P_SCREEN + 6] = [3 / LARGEUR_CM, 0, 0.5, 0, 3 / HAUTEUR_CM, 0.5]
    vrai[v2.P_TH + 1] = vrai[v2.P_PH + 2] = -2 / 3
    cibles = v2.GeoGazeModel.predict_with(vrai, obs)
    poids = np.ones(len(cibles))
    ech = v2.echelle_fenetre(TAILLE, LARGEUR_CM, 0.05)
    m = v2.GeoGazeModel().fit(obs, cibles, poids, echelle=ech)
    assert m.p[0] * LARGEUR_CM == pytest.approx(1.0, abs=0.1)
    assert m.p[4] * HAUTEUR_CM == pytest.approx(1.0, abs=0.1)
    # les cibles restent atteintes : les gains (et la focale) prennent le relais
    assert np.abs(m.predict(obs) - cibles).max() < 0.01


def test_fit_sans_ancrage_inchange():
    rng = np.random.default_rng(1)
    obs = obs_ambigues(rng)
    vrai = np.zeros(v2.N_PARAMS)
    vrai[v2.P_SCREEN:v2.P_SCREEN + 6] = [0.03, 0, 0.5, 0, 0.05, 0.5]
    cibles = v2.GeoGazeModel.predict_with(vrai, obs)
    a = v2.GeoGazeModel().fit(obs, cibles, np.ones(len(cibles)))
    b = v2.GeoGazeModel().fit(obs, cibles, np.ones(len(cibles)), echelle=None)
    np.testing.assert_array_equal(a.p, b.p)


@pytest.fixture(scope="module")
def calibration():
    tete, cam = g.forme_tete(np.random.default_rng(0)), v2.Camera(g.W, g.H)
    etat = random.getstate()
    random.seed(0)
    try:
        cal = g.remplir(v2.Calibration3D(), tete, np.random.default_rng(1), cam)
    finally:
        random.setstate(etat)
    return cal, tete, cam


def test_calibration_ancree_reste_exacte_et_suit_la_tete(calibration):
    """Monde bien posé : l'ancrage ne coûte rien en exactitude, et une tête déplacée de 1 cm vers le bas
    ne déplace pas le regard estimé."""
    cal, tete, cam = calibration
    ech = v2.echelle_fenetre(TAILLE, LARGEUR_CM, 0.1)
    head, model, train, cv, *_ = cal.fit(cam, ech)
    assert np.all(cv < 5e-3)
    assert model.p[0] * LARGEUR_CM == pytest.approx(1.0, abs=0.1)
    for cible in [(0.2, 0.3), (0.7, 0.7)]:
        o = head.observe(g.regarder(tete, cible, cam, 0, 0, (0, 1.0, 0)))
        assert model.predict(v2.stack_obs([o], [0.0]))[0] == pytest.approx(cible, abs=0.01)


# --- terme d'ouverture -----------------------------------------------------------------------------------
def remplir_avec_ouverture(cal, tete, cam, rng):
    """Calibration où l'ouverture suit le regard (la paupière descend quand on regarde en bas)."""
    t = 0.0
    while not cal.done:
        sd_deg, sd_cm = (3.0, 1.0) if cal.kind == "head" else (0.3, 0.1)
        lmk = g.regarder(tete, cal.target, cam, *rng.normal(0, sd_deg, 2), rng.normal(0, sd_cm, 3))
        cal.update(t, (lmk, 0.0, 0.40 - 0.08 * cal.target[1] + rng.normal(0, 0.003)))
        t += g.DT
    return cal


@pytest.mark.parametrize("plisser, force, actif", [(0, None, False), (3, None, True), (0, True, True),
                                                    (3, False, False)])
def test_terme_d_ouverture_seulement_avec_cibles_a_plisser(calibration, plisser, force, actif):
    _, tete, cam = calibration
    random.seed(2)
    cal = v2.Calibration3D(plisser=plisser)
    cal.terme_ouverture = force
    head, model, *_, bouge = remplir_avec_ouverture(cal, tete, cam, np.random.default_rng(2)).fit(cam)
    coef = model.p[v2.P_PH + v2.P_AP]
    if actif:
        assert model.ap_ref > 0.3
    else:
        assert coef == 0.0 and model.ap_ref == 0.0
    assert bouge["ouverture"][0] == pytest.approx(0.36, abs=0.01)    # mesurée dans tous les cas
    assert list(cal.echantillons["plisse"]) == sorted(cal.plisse)
    assert cal.echantillons["ap"].mean() == pytest.approx(0.36, abs=0.01)


# --- tracker -----------------------------------------------------------------------------------------------
def test_tracker_passe_l_ancrage_a_la_calibration(faux_tracker, monkeypatch):
    t = faux_tracker("v2", ancrage_echelle=0.2)
    assert t.ancrage_echelle == 0.2
    appels = []

    class Faux:
        skipped, plisse = 0, set()

        def fit(self, cam, *echelle):
            appels.append(echelle)
            return None
    for taille, largeur, attendu in ((TAILLE, LARGEUR_CM, (v2.echelle_fenetre(TAILLE, LARGEUR_CM, 0.2),)),
                                     (None, None, ())):
        t.taille_ecran, t.largeur_ecran_cm = taille, largeur
        t.cal = Faux()
        t._finish_calibration()
        assert appels[-1] == attendu
    t.ancrage_echelle = 0.0
    t.taille_ecran, t.largeur_ecran_cm = TAILLE, LARGEUR_CM
    t.cal = Faux()
    t._finish_calibration()
    assert appels[-1] == ()
    t.close()


def test_texte_echelle(faux_tracker):
    t = faux_tracker("v2")
    assert t._texte_echelle() == ""
    p = np.zeros(v2.N_PARAMS)
    p[0], p[4] = 2 / LARGEUR_CM, 3 / HAUTEUR_CM
    t.model = v2.GeoGazeModel(p)
    assert t._texte_echelle() == ""                       # taille inconnue
    t.taille_ecran, t.largeur_ecran_cm = TAILLE, LARGEUR_CM
    assert t._texte_echelle() == " | echelle / physique x 2.00 y 3.00"
    t.close()


def test_diag_porte_la_position_de_la_tete_et_les_landmarks(faux_tracker, monkeypatch):
    tete, cam = g.forme_tete(np.random.default_rng(0)), v2.Camera(640, 480)
    t = faux_tracker("v2", plisser=0)
    lmk = g.regarder(tete, (0.4, 0.6), cam, 5, -3, (1, 2, 0))
    t.landmarker.detect_for_video = lambda image, ts: g.resultat(lmk, 640, 480)
    t.cam = cam
    t.head = v2.HeadModel.build([lmk], cam)
    assert t.step()
    d = t.diag
    assert d["lmk"].shape == (len(v2.LANDMARKS_UTILES), 3) and d["lmk"].dtype == np.float32
    o = t.head.observe(lmk)
    assert (d["ox"], d["oy"]) == pytest.approx(tuple(o["O"][:2]), abs=1e-3)
    assert d["roll"] == pytest.approx(v2.euler_deg(o["R"])[2], abs=1e-3)
    t.close()


def test_main_transmet_l_ancrage(faux_tracker):
    from eyetracker import config, main
    from eyetracker.chemins import DOSSIER_CONFIG
    av = config.charger(config.chercher(DOSSIER_CONFIG)).avance
    assert av.ancrage_echelle == pytest.approx(0.2)
    t = main.creer_tracker(av, True)
    assert t.ancrage_echelle == pytest.approx(0.2)
    main.appliquer_au_tracker(t, SimpleNamespace(**{**vars(av), "ancrage_echelle": 0.0}), None)
    assert t.ancrage_echelle == 0.0
    t.close()


def test_main_largeur_physique(monkeypatch):
    from eyetracker import main
    from eyetracker.banc import app
    monkeypatch.setattr(main.pygame.display, "get_desktop_sizes", lambda: [(3840, 2160)])
    monkeypatch.setattr(app, "largeur_ecran_edid", lambda w, h: (29.4, "EDID"))
    assert main.largeur_ecran_physique() == (3840, 29.4)
    monkeypatch.setattr(app, "largeur_ecran_edid", lambda w, h: None)
    assert main.largeur_ecran_physique() is None
    monkeypatch.setattr(main.pygame.display, "get_desktop_sizes", lambda: [])
    assert main.largeur_ecran_physique() is None
