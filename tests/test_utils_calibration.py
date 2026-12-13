"""Tracker v1 sans caméra : features de l'œil et de la tête (landmarks synthétiques), régression ridge
(GazeModel), validation croisée, rejet des aberrants, machine à états Calibration et ajustement de
bout en bout sur des features synthétiques dont on connaît la vérité."""
import math
import random
from types import SimpleNamespace

import pytest

pytest.importorskip("mediapipe")
import numpy as np  # noqa: E402

from eyetracker import utils  # noqa: E402
from eyetracker.utils import (CAL_COLLECT_S, CAL_LEAD_S, CAL_MARGIN, CAL_MIN_POINTS, CAL_MIN_SAMPLES,  # noqa: E402
                              CAL_SETTLE_S, EYE_A, EYE_B, FEATURE_NAMES, HEAD_CLIP_Z, NOSE_TIP, SD_FLOORS,
                              Calibration, GazeModel, design_matrix, distance_cm, extract_features, eye_features,
                              fallback_gaze, group_weights, head_pose, lopo_error, reject_outliers)

W, H = 640, 480
DT = 0.04  # 25 images/s


# --- landmarks synthétiques -------------------------------------------------------------------------
def oeil(lm, eye, centre, largeur=0.1, iris=(0.0, 0.0), ouverture=0.3, roll=0.0, inverse=False):
    """Place les points d'un œil (coordonnées normalisées). iris : décalage (fx, fy) en largeurs d'œil,
    roll : inclinaison de la tête (radians), inverse : coin « outer » à droite au lieu de gauche."""
    c, s = math.cos(roll), math.sin(roll)
    l_px = largeur * W

    def placer(i, dx, dy):  # dx, dy en pixels dans le repère de l'œil, tournés de roll
        x, y = centre[0] * W + c * dx - s * dy, centre[1] * H + s * dx + c * dy
        lm[i] = SimpleNamespace(x=x / W, y=y / H, z=0.0)
    gauche, droite = (eye["inner"], eye["outer"]) if inverse else (eye["outer"], eye["inner"])
    placer(gauche, -l_px / 2, 0)
    placer(droite, l_px / 2, 0)
    placer(eye["top"], 0, -ouverture * l_px / 2)
    placer(eye["bottom"], 0, ouverture * l_px / 2)
    placer(eye["iris"], iris[0] * l_px, iris[1] * l_px)


def visage(iris=(0.0, 0.0), inverse=False, **kw):
    """Coins externes vers l'extérieur du visage (33 à gauche, 263 à droite), sauf si inverse."""
    lm = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]
    oeil(lm, EYE_A, (0.40, 0.45), iris=iris, inverse=inverse, **kw)
    oeil(lm, EYE_B, (0.60, 0.45), iris=iris, inverse=not inverse, **kw)
    lm[NOSE_TIP] = SimpleNamespace(x=0.51, y=0.55, z=0.0)
    return lm


def resultat(lm, blendshapes=None, matrice=None):
    bs = [] if blendshapes is None else [[SimpleNamespace(category_name=k, score=v) for k, v in blendshapes.items()]]
    return SimpleNamespace(face_landmarks=[lm], face_blendshapes=bs,
                           facial_transformation_matrixes=[] if matrice is None else [matrice])


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


# --- eye_features -----------------------------------------------------------------------------------
def test_eye_features_iris_dans_le_repere_de_l_oeil():
    lm = visage(iris=(0.1, 0.05))
    fx, fy, fl, ap = eye_features(lm, EYE_A, W, H)
    assert (fx, fy) == pytest.approx((0.1, 0.05))     # en largeurs d'œil, y vers le bas
    assert fl == pytest.approx(0.05)                  # paupières symétriques : même valeur que fy
    assert ap == pytest.approx(0.3)


def test_eye_features_paupieres_decalees():
    """fl est mesuré par rapport au milieu des paupières, fy par rapport au milieu des coins."""
    lm = visage()
    lm[EYE_A["top"]].y -= 0.02 * 64 / H              # paupière haute remontée de ~0,02 largeur
    lm[EYE_A["bottom"]].y -= 0.02 * 64 / H
    fx, fy, fl, _ = eye_features(lm, EYE_A, W, H)
    assert fy == pytest.approx(0.0, abs=1e-9)
    assert fl == pytest.approx(0.02, abs=1e-6)


def test_eye_features_coins_dans_n_importe_quel_ordre():
    a = eye_features(visage(iris=(0.08, -0.03)), EYE_A, W, H)
    b = eye_features(visage(iris=(0.08, -0.03), inverse=True), EYE_A, W, H)
    assert a == pytest.approx(b)


def test_eye_features_invariant_a_l_inclinaison_de_la_tete():
    droit = eye_features(visage(iris=(0.1, 0.05)), EYE_A, W, H)
    penche = eye_features(visage(iris=(0.1, 0.05), roll=math.radians(20)), EYE_A, W, H)
    assert penche == pytest.approx(droit, abs=1e-9)


def test_eye_features_oeil_degenere():
    lm = visage()
    lm[EYE_A["inner"]] = SimpleNamespace(x=lm[EYE_A["outer"]].x, y=lm[EYE_A["outer"]].y, z=0.0)
    assert eye_features(lm, EYE_A, W, H) is None
    assert extract_features(resultat(lm), W, H) is None     # un seul œil dégénéré suffit


# --- head_pose ---------------------------------------------------------------------------------------
def matrice(rot, echelle=1.0):
    m = np.eye(4)
    m[:3, :3] = rot * echelle
    m[:3, 3] = (1.0, 2.0, -40.0)
    return m


def test_head_pose_sans_matrice_ou_degeneree():
    assert head_pose(SimpleNamespace(facial_transformation_matrixes=[])) == (0.0, 0.0, 0.0)
    assert head_pose(SimpleNamespace(facial_transformation_matrixes=None)) == (0.0, 0.0, 0.0)
    assert head_pose(SimpleNamespace(facial_transformation_matrixes=[np.zeros((4, 4))])) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("rot, attendu", [
    (np.eye(3), (0, 0, 0)),
    (rot_y(math.radians(15)), (15, 0, 0)),
    (rot_x(math.radians(-10)), (0, -10, 0)),
    (rot_x(math.radians(170)), (0, -10, 0)),          # matrice « retournée » : pitch ramené dans ±90°
    (rot_x(math.radians(-170)), (0, 10, 0)),
])
def test_head_pose_angles(rot, attendu):
    yaw, pitch, roll = head_pose(SimpleNamespace(facial_transformation_matrixes=[matrice(rot, echelle=3.7)]))
    assert (yaw, pitch, roll) == pytest.approx(attendu, abs=1e-9)   # l'échelle de la matrice est ignorée


# --- extract_features --------------------------------------------------------------------------------
def test_extract_features_avec_blendshapes():
    bs = {"eyeBlinkLeft": 0.2, "eyeBlinkRight": 0.4, "eyeLookDownLeft": 0.5, "eyeLookDownRight": 0.3,
          "eyeLookUpLeft": 0.1, "eyeLookUpRight": 0.1}
    feats, blink = extract_features(resultat(visage(iris=(0.1, 0.05)), bs, matrice(rot_y(math.radians(12)))), W, H)
    assert feats.shape == (len(FEATURE_NAMES),)
    f = dict(zip(FEATURE_NAMES, feats))
    assert blink == pytest.approx(0.3)
    assert f["bv"] == pytest.approx(0.4 - 0.1)
    assert (f["fx"], f["fy"], f["ap"]) == pytest.approx((0.1, 0.05, 0.3))
    assert f["yaw"] == pytest.approx(12) and f["pitch"] == pytest.approx(0, abs=1e-9)
    assert (f["hx"], f["hy"]) == pytest.approx((0.51, 0.55))
    assert f["hs"] == pytest.approx(0.30)             # coins externes : 0,35 -> 0,65 de la largeur


def test_extract_features_sans_blendshapes_clignement_par_l_ouverture():
    _, ouvert = extract_features(resultat(visage(ouverture=0.3)), W, H)
    feats, ferme = extract_features(resultat(visage(ouverture=0.05)), W, H)
    assert ouvert == 0.0 and ferme == 1.0
    assert feats[FEATURE_NAMES.index("bv")] == 0.0


def test_distance_cm():
    assert distance_cm(0.15) == pytest.approx(9.0 / (2 * math.tan(math.radians(30)) * 0.15))
    assert distance_cm(0.1) > distance_cm(0.2)        # visage plus petit = plus loin
    assert math.isfinite(distance_cm(0.0))            # pas de division par zéro


def test_design_matrix_et_fallback():
    feats = np.arange(20, dtype=float).reshape(2, 10)
    x = design_matrix(feats)
    assert x.shape == (2, 13) and len(SD_FLOORS) == 13
    np.testing.assert_allclose(x[:, 10:], np.column_stack([feats[:, 0] ** 2, feats[:, 1] ** 2,
                                                           feats[:, 0] * feats[:, 1]]))
    assert fallback_gaze(np.zeros(10)) == pytest.approx((0.5, 0.5))
    assert fallback_gaze(np.array([0.1, -0.05] + [0] * 8)) == pytest.approx((0.8, 0.2))


# --- GazeModel --------------------------------------------------------------------------------------
def donnees_lineaires(n=300, graine=0):
    rng = np.random.default_rng(graine)
    feats = rng.normal(size=(n, 10)) * np.array([0.05, 0.03, 0.03, 0.2, 0.02, 3, 3, 0.02, 0.02, 0.01])
    cibles = np.column_stack([0.5 + 3 * feats[:, 0] + 0.01 * feats[:, 5],
                              0.5 + 6 * feats[:, 1] - 0.01 * feats[:, 6]])
    return feats, cibles


def test_gaze_model_retrouve_une_relation_lineaire():
    feats, cibles = donnees_lineaires()
    model = GazeModel(1e-6).fit(feats, cibles)
    test, vrai = donnees_lineaires(50, graine=1)
    np.testing.assert_allclose(model.predict(test), vrai, atol=2e-3)
    np.testing.assert_allclose(model.predict(test[0]), vrai[:1], atol=2e-3)   # un seul vecteur accepté


def test_gaze_model_regularisation_ramene_vers_la_moyenne():
    feats, cibles = donnees_lineaires()
    fort = GazeModel(1e4).fit(feats, cibles)
    assert np.abs(fort.predict(feats) - cibles.mean(axis=0)).max() < 0.01


def test_gaze_model_echelle_des_poids_sans_effet():
    feats, cibles = donnees_lineaires()
    w = np.random.default_rng(3).random(len(feats))
    a = GazeModel(0.05).fit(feats, cibles, w)
    b = GazeModel(0.05).fit(feats, cibles, 1000 * w)
    np.testing.assert_allclose(a.predict(feats), b.predict(feats))


def test_gaze_model_poids_nul_ignore_l_echantillon():
    feats, cibles = donnees_lineaires()
    cibles_fausses = cibles.copy()
    cibles_fausses[:10] = 5.0
    w = np.ones(len(feats))
    w[:10] = 0.0
    a = GazeModel(0.01).fit(feats[10:], cibles[10:])
    b = GazeModel(0.01).fit(feats, cibles_fausses, w)
    np.testing.assert_allclose(a.predict(feats), b.predict(feats), atol=1e-9)


def test_gaze_model_feature_constante_sans_nan():
    feats, cibles = donnees_lineaires()
    feats[:, 5:10] = (0.0, 0.0, 0.5, 0.5, 0.1)        # tête strictement immobile pendant la calibration
    model = GazeModel(0.01).fit(feats, cibles)
    assert np.all(model.sd[5:10] == SD_FLOORS[5:10])
    assert np.all(np.isfinite(model.w))


def test_gaze_model_tete_bornee_en_suivi():
    feats, cibles = donnees_lineaires()
    model = GazeModel(0.01).fit(feats, cibles)
    borne = feats[:1].copy()
    borne[0, 5] = model.mu[5] + HEAD_CLIP_Z * model.sd[5]
    extreme = borne.copy()
    extreme[0, 5] = 1000.0                            # yaw aberrant : pas d'extrapolation folle
    np.testing.assert_allclose(model.predict(extreme), model.predict(borne))
    oeil_loin = borne.copy()
    oeil_loin[0, 0] = 10.0                            # les features de l'œil, elles, ne sont pas bornées
    assert not np.allclose(model.predict(oeil_loin), model.predict(borne))


def test_group_weights_chaque_cible_compte_autant():
    groupes = np.array([0, 0, 0, 0, 1, 1, 2])
    w = group_weights(groupes)
    for g in (0, 1, 2):
        assert w[groupes == g].sum() == pytest.approx(1.0)


def test_lopo_error():
    feats, cibles = donnees_lineaires(200)
    groupes = np.repeat(np.arange(10), 20)
    err = lopo_error(feats, cibles, groupes, 1e-4)
    assert err.shape == (2,) and np.all(err < 0.01)
    # chaque pli n'a que 15 échantillons d'entraînement (< 20) : pas d'erreur calculable
    nan = lopo_error(feats[:30], cibles[:30], np.repeat([0, 1], 15), 1e-4)
    assert np.all(np.isnan(nan))


def test_reject_outliers():
    rng = np.random.default_rng(0)
    s = np.zeros((30, 10))
    s[:, :2] = rng.normal(0, 0.01, (30, 2))
    s[5, 0] = 0.5                                     # clignement partiel / saccade
    gardes = reject_outliers(s)
    assert len(gardes) == 29 and 0.5 not in gardes[:, 0]
    # échantillons identiques : l'écart minimal (0,01) évite de tout rejeter
    identiques = np.zeros((20, 10))
    identiques[3, 0] = 0.04
    assert len(reject_outliers(identiques)) == 20


# --- Calibration : machine à états ------------------------------------------------------------------
@pytest.fixture
def sans_melange(monkeypatch):
    monkeypatch.setattr(random, "shuffle", lambda x: None)


def test_calibration_grille_de_cibles():
    cal = Calibration()
    assert len(cal.targets) == 16 and len(set(cal.targets)) == 16
    xs = sorted({x for x, _ in cal.targets})
    assert xs[0] == pytest.approx(CAL_MARGIN) and xs[-1] == pytest.approx(1 - CAL_MARGIN)
    assert not cal.done and cal.phase_time(12.0) == 0.0


def test_calibration_preparation_seulement_avant_la_premiere_cible(sans_melange):
    cal = Calibration()
    assert cal.settle == pytest.approx(CAL_LEAD_S + CAL_SETTLE_S)
    t = 0.0
    while cal.idx == 0:
        cal.update(t, np.zeros(10))
        t += DT
    assert cal.settle == pytest.approx(CAL_SETTLE_S)


def test_calibration_images_de_placement_jetees(sans_melange):
    cal = Calibration()
    for k in range(int((CAL_LEAD_S + CAL_SETTLE_S) / DT)):
        cal.update(k * DT, np.ones(10))
    assert cal.cur == []                              # l'œil n'a pas encore atteint la cible
    cal.update(CAL_LEAD_S + CAL_SETTLE_S + 0.01, np.ones(10))
    cal.update(CAL_LEAD_S + CAL_SETTLE_S + 0.05, None)  # image inexploitable : ignorée
    assert len(cal.cur) == 1


def test_calibration_cible_refaite_puis_ignoree():
    cal = Calibration()
    premiere = cal.target
    t = 0.0
    for essai in range(3):
        fin = t + cal.settle + CAL_COLLECT_S
        cal.update(t, None)                           # visage perdu pendant toute la cible
        cal.update(fin + 1e-6, None)
        t = fin + 1e-6
        if essai < 2:
            assert cal.idx == 0 and cal.retries == essai + 1 and cal.target == premiere
    assert cal.idx == 1 and cal.skipped == 1 and cal.retries == 0


def test_calibration_trop_d_aberrants_cible_refaite():
    cal = Calibration()
    cal.cur = [np.r_[0.3 * (k % 2) * (k > 3), np.zeros(9)] for k in range(CAL_MIN_SAMPLES)]
    cal._finish_point(10.0)                           # après le rejet il reste < CAL_MIN_SAMPLES images
    assert cal.idx == 0 and cal.retries == 1 and cal.feats == []


def test_calibration_vide():
    cal = Calibration()
    assert cal.distance() is None
    assert cal.head_motion().tolist() == [0.0, 0.0]
    assert cal.fit() is None


# --- Calibration : ajustement de bout en bout -------------------------------------------------------
def features_pour(cible, rng, bruit=0.002, sd_tete=2.0):
    """Features synthétiques d'un sujet qui regarde `cible` en bougeant doucement la tête.
    Vérité : x = 0,5 + 3 (fx - 0,004 yaw), y = 0,5 + 6 (fy - 0,003 pitch)."""
    yaw, pitch = rng.normal(0, sd_tete, 2)
    fx = (cible[0] - 0.5) / 3 + 0.004 * yaw + rng.normal(0, bruit)
    fy = (cible[1] - 0.5) / 6 + 0.003 * pitch + rng.normal(0, bruit)
    return np.array([fx, fy, fy + rng.normal(0, bruit), 4 * fy + rng.normal(0, 0.05), 0.3 + rng.normal(0, 0.01),
                     yaw, pitch, 0.5 + rng.normal(0, 0.01), 0.5 + rng.normal(0, 0.01), 0.12 + rng.normal(0, 0.002)])


def vraie_cible(f):
    return np.array([0.5 + 3 * (f[0] - 0.004 * f[5]), 0.5 + 6 * (f[1] - 0.003 * f[6])])


def jouer(cal, rng, aberrants=0.0, **kw):
    t = 0.0
    while not cal.done:
        f = features_pour(cal.target, rng, **kw)
        if rng.random() < aberrants:
            f[:2] += rng.choice([-1, 1], 2) * 0.3         # saccade / clignement partiel non détecté
        cal.update(t, f)
        t += DT
    return cal


def test_calibration_complete_retrouve_la_verite():
    random.seed(0)
    rng = np.random.default_rng(0)
    cal = jouer(Calibration(), rng)
    assert cal.skipped == 0 and len(cal.feats) == 16
    assert all(len(f) >= CAL_MIN_SAMPLES for f in cal.feats)
    model, train, cv, tete = cal.fit()
    assert np.all(cv < 0.02) and np.all(train <= cv + 0.005)
    assert tete == pytest.approx((2.0, 2.0), abs=0.4)
    assert cal.distance() == pytest.approx(distance_cm(0.12), rel=0.02)
    # généralisation : nouvelles poses de tête, nouvelles cibles
    test = np.array([features_pour(c, rng, bruit=0.0) for c in rng.random((40, 2)) * 0.8 + 0.1])
    assert np.abs(model.predict(test) - np.array([vraie_cible(f) for f in test])).max() < 0.03


def test_calibration_robuste_aux_aberrants():
    random.seed(1)
    rng = np.random.default_rng(1)
    model, _, cv, _ = jouer(Calibration(), rng, aberrants=0.08).fit()
    assert np.all(cv < 0.03)
    test = np.array([features_pour(c, rng, bruit=0.0) for c in rng.random((40, 2)) * 0.8 + 0.1])
    assert np.abs(model.predict(test) - np.array([vraie_cible(f) for f in test])).max() < 0.04


def test_calibration_trop_peu_de_cibles():
    random.seed(2)
    rng = np.random.default_rng(2)
    cal = Calibration()
    t = 0.0
    while not cal.done:
        perdu = cal.idx >= CAL_MIN_POINTS - 1         # visage perdu à partir de la 10e cible
        cal.update(t, None if perdu else features_pour(cal.target, rng))
        t += DT
    assert len(cal.feats) == CAL_MIN_POINTS - 1 and cal.skipped == 16 - (CAL_MIN_POINTS - 1)
    assert cal.fit() is None


def test_calibration_tete_immobile_detectee():
    random.seed(3)
    rng = np.random.default_rng(3)
    _, _, _, tete = jouer(Calibration(), rng, sd_tete=0.1).fit()
    assert tete.max() < utils.CAL_HEAD_MIN_SD


# --- calibration_state (interface) ------------------------------------------------------------------
def test_calibration_state(faux_tracker, monkeypatch, sans_melange):
    horloge = SimpleNamespace(t=100.0)
    monkeypatch.setattr(utils, "time", SimpleNamespace(monotonic=lambda: horloge.t))
    t = faux_tracker("v1")
    assert t.calibration_state() is None
    t.cal = Calibration()
    t.cal.t0 = 100.0
    cible, frac, collecte, idx, total, info = t.calibration_state()
    assert cible == t.cal.targets[0] and frac == 0 and not collecte and (idx, total) == (1, 16)
    assert "Fixe chaque point" in info[0]             # consigne pendant la préparation
    horloge.t = 100.0 + CAL_LEAD_S + CAL_SETTLE_S + 0.1
    _, frac, collecte, _, _, info = t.calibration_state()
    assert collecte and 0 < frac < 1 and "Garde les yeux" in info[0]
    t.cal.idx, t.cal.t0 = 3, 100.0                   # plus de préparation après la 1re cible
    horloge.t = 100.0 + 0.1
    _, _, collecte, idx, _, info = t.calibration_state()
    assert not collecte and idx == 4 and info == ("", "")
    horloge.t = 1000.0
    assert t.calibration_state()[1] == 1.0
    t.close()
