"""Tracker v2 (géométrique) sans caméra : une tête 3D synthétique est projetée avec une caméra sténopé
comme le ferait MediaPipe (u, v exacts, z relatif). On vérifie la géométrie (Procrustes, pose, globe
oculaire), l'optimiseur, le modèle de regard, la machine à états Calibration3D, un ajustement de bout
en bout (avec généralisation à des poses de tête jamais vues) et la recalibration au clic."""
import math
import random

import pytest

pytest.importorskip("mediapipe")
import numpy as np  # noqa: E402

from eyetracker import utils_v2 as v2  # noqa: E402
from eyetracker.utils import CAL_COLLECT_S, CAL_MIN_POINTS, CAL_MIN_SAMPLES, CAL_SETTLE_S, EYE_A, EYE_B  # noqa: E402

W, H = 640, 480
DT = 0.04
T0 = np.array([0.0, 6.0, 50.0])     # tête à 50 cm, un peu sous la caméra


# --- tête synthétique ---------------------------------------------------------------------------------
def forme_tete(rng):
    """Points 3D (cm, repère tête : x droite, y bas, z arrière) des 478 landmarks + centres des globes."""
    pts = np.zeros((478, 3))
    for i in v2.RIGID_IDX:
        x, y = rng.uniform(-6, 6), rng.uniform(-8, 6)
        pts[i] = (x, y, 0.02 * (x * x + y * y) + rng.normal(0, 0.2))
    for i, x in {EYE_A["outer"]: -4.5, EYE_A["inner"]: -1.8, EYE_B["inner"]: 1.8, EYE_B["outer"]: 4.5}.items():
        pts[i] = (x, 0.0, 0.0)                         # milieux des yeux distants de 6,3 cm (IPD)
    oeils = np.array([[-3.15, 0.0, v2.EYE_DEPTH_CM], [3.15, 0.0, v2.EYE_DEPTH_CM]])
    for eye, c in ((EYE_A, oeils[0]), (EYE_B, oeils[1])):
        pts[eye["top"]] = c + (0, -0.5, -1.0)
        pts[eye["bottom"]] = c + (0, 0.5, -1.0)
    return pts, oeils


def direction(ang):
    th, ph = ang
    return np.array([math.cos(ph) * math.sin(th), math.sin(ph), -math.cos(ph) * math.cos(th)])


def projeter(pc, cam):
    """Points caméra (cm) -> landmarks (N, 3) en pixels, z relatif à l'échelle f / Z0 (comme MediaPipe)."""
    z0 = pc[v2.RIGID_IDX, 2].mean()
    return np.column_stack([pc[:, 0] / pc[:, 2] * cam.f + cam.c[0], pc[:, 1] / pc[:, 2] * cam.f + cam.c[1],
                            (pc[:, 2] - z0) * cam.f / z0])


def image(tete, rot, pos, ang, cam):
    """Landmarks (pixels) d'une tête de pose (rot, pos) dont les yeux suivent la direction ang (repère tête)."""
    pts, oeils = tete
    p = pts.copy()
    for eye, c in ((EYE_A, oeils[0]), (EYE_B, oeils[1])):
        p[eye["iris"]] = c + v2.EYE_RADIUS_CM * direction(ang)
    return projeter(p @ rot.T + pos, cam)


def ecran(cible):
    """Vérité : la fenêtre occupe 30 x 18 cm du plan de la caméra, sous celle-ci."""
    return np.array([30 * (cible[0] - 0.5), 2 + 18 * cible[1], 0.0])


def angles_pour(tete, rot, pos, cible):
    o = pos + rot @ tete[1].mean(axis=0)
    g = rot.T @ ((ecran(cible) - o) / np.linalg.norm(ecran(cible) - o))
    return math.atan2(g[0], -g[2]), math.atan2(g[1], math.hypot(g[0], g[2]))


def pose(yaw_deg=0.0, pitch_deg=0.0, decalage=(0, 0, 0)):
    return v2.rot_y(math.radians(yaw_deg)) @ v2.rot_x(math.radians(pitch_deg)), T0 + np.asarray(decalage, float)


def regarder(tete, cible, cam, yaw_deg=0.0, pitch_deg=0.0, decalage=(0, 0, 0)):
    rot, pos = pose(yaw_deg, pitch_deg, decalage)
    return image(tete, rot, pos, angles_pour(tete, rot, pos, cible), cam)


def remplir(cal, tete, rng, cam, bruit_px=0.0):
    """Parcourt une Calibration3D : tête quasi immobile sur les cibles fixes, petits cercles ensuite."""
    t = 0.0
    while not cal.done:
        sd_deg, sd_cm = (3.0, 1.0) if cal.kind == "head" else (0.3, 0.1)
        lmk = regarder(tete, cal.target, cam, *rng.normal(0, sd_deg, 2), rng.normal(0, sd_cm, 3))
        if bruit_px:
            lmk[:, :2] += rng.normal(0, bruit_px, (len(lmk), 2))
        cal.update(t, (lmk, 0.0))
        t += DT
    return cal


@pytest.fixture(scope="module")
def tete():
    return forme_tete(np.random.default_rng(0))


@pytest.fixture(scope="module")
def cam():
    return v2.Camera(W, H)


@pytest.fixture(scope="module")
def calibre(tete, cam):
    """Calibration3D complète (sans bruit) et son ajustement, calculés une fois pour le module."""
    etat = random.getstate()
    random.seed(0)
    try:
        cal = remplir(v2.Calibration3D(), tete, np.random.default_rng(1), cam)
    finally:
        random.setstate(etat)
    return cal, cal.fit(cam)


# --- géométrie de base ------------------------------------------------------------------------------
def rotation_aleatoire(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def test_umeyama_retrouve_une_similarite():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 3))
    rot, s, t = rotation_aleatoire(rng), 2.5, np.array([1.0, -2.0, 3.0])
    s2, r2, t2 = v2.umeyama(x, s * x @ rot.T + t)
    assert s2 == pytest.approx(s) and np.allclose(r2, rot) and np.allclose(t2, t)


def test_umeyama_jamais_de_reflexion():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(20, 3))
    miroir = x * np.array([1, 1, -1])                 # meilleure « rotation » = une réflexion
    _, r, _ = v2.umeyama(x, miroir)
    assert np.linalg.det(r) == pytest.approx(1.0)


def test_umeyama_poids_nul_ignore_un_point():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(20, 3))
    rot = rotation_aleatoire(rng)
    y = x @ rot.T
    y[0] += 50.0
    w = np.ones(20)
    w[0] = 0.0
    s, r, t = v2.umeyama(x, y, w)
    assert s == pytest.approx(1.0) and np.allclose(r, rot) and np.allclose(t, 0, atol=1e-9)


@pytest.mark.parametrize("rot, attendu", [
    (np.eye(3), (0, 0, 0)),
    (v2.rot_y(math.radians(20)), (-20, 0, 0)),        # visage tourné vers la gauche de l'image
    (v2.rot_x(math.radians(15)), (0, 15, 0)),         # tête baissée
])
def test_euler_deg(rot, attendu):
    assert v2.euler_deg(rot) == pytest.approx(attendu, abs=1e-9)


def test_camera_rayon_et_retroprojection(cam):
    assert cam.f == pytest.approx(320 / math.tan(math.radians(30)))
    assert cam.ray(cam.c) == pytest.approx((0, 0, 1))
    rng = np.random.default_rng(3)
    pc = rng.normal(size=(478, 3)) * 5 + (0, 0, 60)   # points caméra quelconques
    q = cam.backproject(projeter(pc, cam))
    z0 = pc[v2.RIGID_IDX, 2].mean()
    np.testing.assert_allclose(q, pc[v2.RIGID_IDX] / z0)   # exact, à l'échelle 1 / Z0 près
    assert v2.Camera(W, H, f=300.0).f == 300.0


def test_landmarks_array():
    from types import SimpleNamespace
    lm = [SimpleNamespace(x=0.5, y=0.25, z=-0.1)]
    np.testing.assert_allclose(v2.landmarks_array(lm, 640, 480), [[320, 120, -64]])


# --- modèle de tête -----------------------------------------------------------------------------------
def test_pose_exacte(tete, cam):
    pts, oeils = tete
    head = v2.HeadModel(pts[v2.RIGID_IDX], oeils, cam)
    rot, pos = pose(12, -8, (3, -2, 5))
    r, centre, s = head.pose(image(tete, rot, pos, (0, 0), cam))
    np.testing.assert_allclose(r, rot, atol=1e-9)
    np.testing.assert_allclose(centre, pos, atol=1e-6)
    assert s > 0


def test_pose_robuste_a_un_landmark_aberrant(tete, cam):
    pts, oeils = tete
    head = v2.HeadModel(pts[v2.RIGID_IDX], oeils, cam)
    rot, pos = pose(10, 5)
    lmk = image(tete, rot, pos, (0, 0), cam)
    lmk[v2.RIGID_IDX[:3], :2] += 40.0                 # 3 points mal placés de 40 px
    r, centre, _ = head.pose(lmk)
    angle = math.degrees(math.acos(np.clip((np.trace(r.T @ rot) - 1) / 2, -1, 1)))
    assert angle < 0.5 and np.linalg.norm(centre - pos) < 0.5


@pytest.mark.parametrize("ang", [(0.0, 0.0), (0.2, -0.1), (-0.3, 0.25)])
def test_observe_angles_oeil_tete_independants_de_la_pose(tete, cam, ang):
    pts, oeils = tete
    head = v2.HeadModel(pts[v2.RIGID_IDX], oeils, cam)
    for yaw, pitch, dec in [(0, 0, (0, 0, 0)), (15, -10, (5, 3, -8)), (-20, 12, (-4, -2, 10))]:
        rot, pos = pose(yaw, pitch, dec)
        o = head.observe(image(tete, rot, pos, ang, cam))
        assert o["ang"] == pytest.approx(ang, abs=1e-6)
        np.testing.assert_allclose(o["R"], rot, atol=1e-9)
        np.testing.assert_allclose(o["O"], pos + rot @ oeils.mean(axis=0), atol=1e-6)


def test_observe_iris_inverses(tete, cam):
    """Sécurité : chaque iris est associé à l'œil le plus proche, même si les indices sont permutés."""
    pts, oeils = tete
    head = v2.HeadModel(pts[v2.RIGID_IDX], oeils, cam)
    rot, pos = pose(5, 5)
    lmk = image(tete, rot, pos, (0.15, 0.1), cam)
    lmk[[v2.IRIS_A, v2.IRIS_B]] = lmk[[v2.IRIS_B, v2.IRIS_A]]
    assert head.observe(lmk)["ang"] == pytest.approx((0.15, 0.1), abs=1e-6)


def test_observe_rayon_qui_manque_le_globe(tete, cam):
    pts, oeils = tete
    head = v2.HeadModel(pts[v2.RIGID_IDX], oeils, cam)
    lmk = regarder(tete, (0.5, 0.5), cam)
    lmk[[v2.IRIS_A, v2.IRIS_B], 1] += 60.0            # iris (aberrant) hors du globe, vers le bas
    o = head.observe(lmk)
    assert np.all(np.isfinite(o["ang"])) and o["ang"][1] > 1.0   # point du globe le plus proche du rayon


def alignement(a, b):
    """Écart résiduel (cm) entre deux nuages après la meilleure similarité."""
    s, r, t = v2.umeyama(a, b)
    return np.abs(s * a @ r.T + t - b).max()


def test_build_retrouve_la_forme_et_l_echelle(tete, cam):
    pts, oeils = tete
    rng = np.random.default_rng(4)
    lmks = [regarder(tete, (0.5, 0.5), cam, *rng.normal(0, 5, 2), rng.normal(0, 2, 3)) for _ in range(30)]
    head = v2.HeadModel.build(lmks, cam)
    assert head.pts.shape == (len(v2.RIGID_IDX), 3)
    assert alignement(head.pts, pts[v2.RIGID_IDX]) < 1e-6
    assert np.linalg.norm(head.eyes[1] - head.eyes[0]) == pytest.approx(v2.IPD_CM)   # échelle métrique
    assert head.eyes[0][0] < head.eyes[1][0]          # œil A à gauche (x du repère tête vers la droite)
    assert np.allclose(head.pts.mean(axis=0), 0, atol=1e-9)
    # la mesure d'une image avec ce modèle reconstruit est juste (à un décalage constant près)
    o0 = head.observe(regarder(tete, (0.5, 0.5), cam))
    o1 = head.observe(regarder(tete, (0.5, 0.5), cam, 15, -10, (4, 2, 5)))
    np.testing.assert_allclose(o0["O"], T0 + oeils.mean(axis=0), atol=0.1)   # repère reconstruit ≈ vrai
    assert np.linalg.norm(o1["O"] - o0["O"]) > 4.0


def test_build_robuste_a_une_image_aberrante_et_sous_echantillonne(tete, cam):
    pts, _ = tete
    rng = np.random.default_rng(5)
    lmks = [regarder(tete, (0.5, 0.5), cam, *rng.normal(0, 3, 2)) for _ in range(v2.MODEL_MAX_FRAMES + 50)]
    lmks[1] = lmks[1] + rng.normal(0, 30, lmks[1].shape)   # une image complètement fausse
    head = v2.HeadModel.build(lmks, cam)
    assert alignement(head.pts, pts[v2.RIGID_IDX]) < 0.05


# --- optimiseur et modèle de regard ---------------------------------------------------------------------
def test_levenberg_marquardt():
    x = np.linspace(0, 2, 30)
    y = 3.0 * np.exp(-1.3 * x) + 0.5

    def res(p):
        return p[0] * np.exp(-p[1] * x) + p[2] - y
    p = v2.levenberg_marquardt(res, np.array([1.0, 0.1, 0.0]))
    assert p == pytest.approx((3.0, 1.3, 0.5), abs=1e-5)
    deja = np.array([3.0, 1.3, 0.5])
    np.testing.assert_array_equal(v2.levenberg_marquardt(res, deja.copy()), deja)   # coût nul : inchangé
    nan = np.array([1.0, 0.1, 0.0])
    np.testing.assert_array_equal(v2.levenberg_marquardt(lambda p: res(p) * np.nan, nan.copy()), nan)


def obs_simple(angs, o=(0.0, 0.0, 50.0), r=np.eye(3)):
    angs = np.atleast_2d(angs).astype(float)
    n = len(angs)
    return {"O": np.tile(o, (n, 1)), "R": np.tile(r, (n, 1, 1)), "ang": angs, "bv": np.zeros(n)}


def params(affine=(1, 0, 0, 0, 1, 0)):
    p = np.zeros(v2.N_PARAMS)
    p[:6] = affine
    return p


def test_predict_geometrie_du_rayon():
    th = np.array([0.0, 0.1, -0.2])
    out = v2.GeoGazeModel(params()).predict(obs_simple(np.column_stack([th, np.zeros(3)])))
    np.testing.assert_allclose(out[:, 0], 50 * np.tan(th))      # intersection avec le plan z = 0
    np.testing.assert_allclose(out[:, 1], 0, atol=1e-12)
    p = params()
    p[v2.P_KF] = math.log(2)                          # focale x2 : distance x2
    np.testing.assert_allclose(v2.GeoGazeModel.predict_with(p, obs_simple([0.1, 0.0]))[0, 0], 100 * math.tan(0.1))
    p = params()
    p[v2.P_TH] = 0.1                                  # offset kappa sur θ
    np.testing.assert_allclose(v2.GeoGazeModel.predict_with(p, obs_simple([0.0, 0.0]))[0, 0], 50 * math.tan(0.1))
    # tête tournée (rot_y(0,1) : visage vers -x), œil tourné de +0,1 dans la tête : regard droit devant
    np.testing.assert_allclose(v2.GeoGazeModel(params()).predict(obs_simple([0.1, 0.0], r=v2.rot_y(0.1))),
                               [[0.0, 0.0]], atol=1e-12)


def test_predict_regard_qui_s_eloigne_de_l_ecran_reste_fini():
    out = v2.GeoGazeModel(params()).predict(obs_simple([math.pi, 0.0]))
    assert np.all(np.isfinite(out))


def test_fit_retrouve_le_modele():
    rng = np.random.default_rng(6)
    vrai = params((1 / 30, 0, 0.5, 0, 1 / 18, -0.1))
    vrai[v2.P_TH], vrai[v2.P_PH + 2] = 0.03, 0.1      # kappa et gain vertical
    obs = obs_simple(rng.uniform(-0.3, 0.3, (200, 2)))
    obs["O"] = obs["O"] + rng.normal(0, 3, obs["O"].shape)   # la tête bouge : le gain devient identifiable
    cibles = v2.GeoGazeModel.predict_with(vrai, obs)
    model = v2.GeoGazeModel().fit(obs, cibles, np.ones(200))
    test = obs_simple(rng.uniform(-0.3, 0.3, (50, 2)), o=(2.0, -1.0, 45.0))
    assert np.abs(model.predict(test) - v2.GeoGazeModel.predict_with(vrai, test)).max() < 1e-3


def test_fit_robuste_aux_aberrants():
    rng = np.random.default_rng(7)
    vrai = params((1 / 30, 0, 0.5, 0, 1 / 18, 0.3))
    obs = obs_simple(rng.uniform(-0.3, 0.3, (200, 2)))
    cibles = v2.GeoGazeModel.predict_with(vrai, obs)
    cibles[:15] += 0.5                                # 7 % d'échantillons faux (perte soft-L1)
    model = v2.GeoGazeModel().fit(obs, cibles, np.ones(200))
    err = np.abs(model.predict(obs) - v2.GeoGazeModel.predict_with(vrai, obs))[15:]
    assert np.median(err) < 0.01


def test_stack_obs_subset_group_weights():
    o = {"O": np.zeros(3), "R": np.eye(3), "ang": np.array([0.1, 0.2]), "dirs": None}
    obs = v2.stack_obs([o, o, o], [0.0, 1.0, 2.0])
    assert set(obs) == {"O", "R", "ang", "bv", "ap"} and obs["R"].shape == (3, 3, 3)
    assert v2.subset(obs, np.array([False, True, True]))["bv"].tolist() == [1.0, 2.0]
    groupes = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    types = np.array(["fix"] * 6 + ["head"] * 2)
    w = v2.group_weights(groupes, types)
    assert w.mean() == pytest.approx(1.0)
    assert w[groupes == 0].sum() == pytest.approx(w[groupes == 1].sum())
    assert w[groupes == 2].sum() == pytest.approx(v2.HEAD_GROUP_WEIGHT * w[groupes == 0].sum())


# --- Calibration3D : machine à états ----------------------------------------------------------------
def test_calibration3d_etapes():
    cal = v2.Calibration3D()
    kinds = [k for _, k in cal.steps]
    assert kinds == ["fix"] * 16 + ["head"] * len(v2.CAL_HEAD_TARGETS)
    assert [t for t, k in cal.steps if k == "head"] == v2.CAL_HEAD_TARGETS
    assert cal.durations() == (CAL_SETTLE_S, CAL_COLLECT_S)
    cal.idx = 16
    assert cal.kind == "head" and cal.durations() == (v2.CAL_HEAD_SETTLE_S, v2.CAL_HEAD_COLLECT_S)
    assert len(v2.Calibration3D(head_phase=False).steps) == 16


def test_calibration3d_collecte_retries_et_annonce(capsys):
    cal = v2.Calibration3D()
    cal.update(0.0, ("lmk", 0.0))                     # pendant le placement : jeté
    cal.update(CAL_SETTLE_S + 0.1, ("lmk", 0.0))
    cal.update(CAL_SETTLE_S + 0.2, None)
    assert len(cal.cur) == 1
    cal.update(CAL_SETTLE_S + CAL_COLLECT_S, None)    # 1 image < CAL_MIN_SAMPLES : cible refaite
    assert cal.idx == 0 and cal.retries == 1 and cal.cur == []
    cal.idx, cal.retries = 15, 0                      # dernière cible fixe, réussie
    cal.cur = [("lmk", 0.0)] * CAL_MIN_SAMPLES
    capsys.readouterr()
    cal._finish_point(10.0)
    assert cal.idx == 16 and len(cal.samples) == CAL_MIN_SAMPLES
    assert cal.samples[0][3:5] == (15, "fix")
    assert "bouge doucement la tête" in capsys.readouterr().out   # annonce de la phase « tête »
    cal.cur = [("lmk", 0.0)] * CAL_MIN_SAMPLES        # assez pour une cible fixe, pas pour « tête »
    cal._finish_point(20.0)
    assert cal.idx == 16 and cal.retries == 1
    cal.cur = [("lmk", 0.0)] * v2.CAL_HEAD_MIN_SAMPLES
    capsys.readouterr()
    cal._finish_point(30.0)
    assert cal.idx == 17 and cal.samples[-1][3:5] == (16, "head")
    assert capsys.readouterr().out == ""              # pas d'annonce entre deux cibles « tête »
    for _ in range(3):
        cal._finish_point(40.0)
    assert cal.idx == 18 and cal.skipped == 1


def test_calibration3d_trop_peu_de_cibles(cam):
    cal = v2.Calibration3D()
    cal.samples = [(None, 0.0, (0.5, 0.5), g, "fix") for g in range(CAL_MIN_POINTS - 1) for _ in range(20)]
    assert cal.fit(cam) is None


# --- Calibration3D : ajustement de bout en bout ------------------------------------------------------
def test_calibration3d_precision(calibre):
    cal, res = calibre
    assert cal.skipped == 0
    head, model, train, cv, head_err, bouge = res
    assert np.all(train < 1e-3) and np.all(cv < 2e-3) and np.all(head_err < 2e-3)
    assert bouge["distance"] == pytest.approx(51.0, abs=1.0)
    assert np.all(bouge["fix"][:2] < 0.5) and np.all(bouge["head"][:2] > 2.0) and bouge["head"][2] > 0.5
    assert v2.defauts_mouvement(bouge["fix"], bouge["head"]) == []


@pytest.mark.parametrize("yaw, pitch, decalage", [
    (10, 0, (0, 0, 0)), (0, -8, (0, 0, 0)), (0, 0, (6, -3, 10)), (-12, 6, (-5, 2, -8)),
])
def test_calibration3d_generalise_aux_mouvements_de_tete(calibre, tete, cam, yaw, pitch, decalage):
    """La promesse de la v2 : une pose de tête jamais vue pendant la calibration ne fausse pas le regard."""
    head, model = calibre[1][:2]
    for cible in [(0.15, 0.2), (0.85, 0.3), (0.5, 0.9), (0.3, 0.6)]:
        o = head.observe(regarder(tete, cible, cam, yaw, pitch, decalage))
        assert model.predict(v2.stack_obs([o], [0.0]))[0] == pytest.approx(cible, abs=5e-3)


def test_calibration3d_avec_bruit(tete, cam):
    random.seed(3)
    cal = remplir(v2.Calibration3D(head_phase=False), tete, np.random.default_rng(3), cam, bruit_px=0.1)
    head, model, train, cv, head_err, bouge = cal.fit(cam)
    assert head_err is None and bouge["head"] is None
    assert np.all(cv < 0.03) and np.all(train <= cv + 0.005)


# --- recalibration au clic (tracker v2) ---------------------------------------------------------------
def vider_commandes(tracker):
    while not tracker._cmds.empty():
        tracker._cmds.get_nowait()()


@pytest.fixture
def tracker_calibre(faux_tracker, calibre):
    t = faux_tracker("v2")
    t.cam = v2.Camera(W, H)
    t.head, model = calibre[1][:2]
    t.model = t.base_model = v2.GeoGazeModel(model.p.copy())
    yield t
    t.close()


def ajouter_clics(t, tete, cam, cibles, biais, t0=0.0):
    """Le regard mesuré est décalé de `biais` (rad) sur les angles œil/tête (ex. kappa qui a changé)."""
    instant = t0
    for cible in cibles:
        for k in range(10):
            o = t.head.observe(regarder(tete, cible, cam, 3 * math.sin(k), 2 * math.cos(k)))
            o["ang"] = o["ang"] + biais
            t._recent.append((instant, o, 0.0))
            instant += 0.04
        t.add_calibration_point(cible, t=instant - 0.04)
        vider_commandes(t)
        instant += 1.0


def erreur_biaisee(t, tete, cam, biais):
    errs = []
    for cible in [(0.2, 0.2), (0.8, 0.5), (0.4, 0.8)]:
        o = t.head.observe(regarder(tete, cible, cam, 8, -5))
        o["ang"] = o["ang"] + biais
        errs.append(np.abs(t.model.predict(v2.stack_obs([o], [0.0]))[0] - cible).max())
    return max(errs)


def test_recal_v2_corrige_un_biais_des_angles(tracker_calibre, tete, cam):
    t = tracker_calibre
    biais = np.array([0.03, -0.02])
    p_calibration = t.base_model.p.copy()
    avant = erreur_biaisee(t, tete, cam, biais)
    ajouter_clics(t, tete, cam, [(0.2, 0.3), (0.7, 0.2), (0.5, 0.8), (0.8, 0.7), (0.3, 0.6)], biais)
    assert len(t.recal_points) == 5
    assert t.model is not t.base_model
    assert t.recal_delta[:2] == pytest.approx(-biais, abs=0.005)   # offsets θ, φ
    assert erreur_biaisee(t, tete, cam, biais) < avant / 4
    np.testing.assert_array_equal(t.base_model.p, p_calibration)    # la calibration reste l'ancre


def test_recal_v2_ignore_et_reset(tracker_calibre, tete, cam):
    t = tracker_calibre
    base = t.base_model
    t.add_calibration_point((0.5, 0.5), t=1.0, poids=0)          # poids nul : rien n'est mis en file
    assert t._cmds.empty()
    t.add_calibration_point((0.5, 0.5), t=1.0)                   # aucune image récente
    vider_commandes(t)
    assert len(t.recal_points) == 0 and t.model is base
    ajouter_clics(t, tete, cam, [(0.3, 0.3)], np.array([0.05, 0.0]))
    assert t.model is not base
    t._clear_recal()                                             # ex. nouvelle calibration
    assert t.model is base and np.all(t.recal_delta == 0) and len(t._recent) == 0
    t.reset()
    vider_commandes(t)
    assert not t.calibrated and t.head is None and t.base_model is None


def test_recal_v2_erreur_d_ajustement_garde_le_modele(tracker_calibre, tete, cam, monkeypatch):
    t = tracker_calibre
    base = t.base_model

    def echec(*args, **kw):
        raise np.linalg.LinAlgError("singulière")
    monkeypatch.setattr(v2, "levenberg_marquardt", echec)
    ajouter_clics(t, tete, cam, [(0.3, 0.3)], np.array([0.05, 0.0]))
    assert t.model is base and np.all(t.recal_delta == 0)


# --- tracker v2 : step() avec une tête synthétique, horloge simulée -------------------------------------
PW, PH = 64, 48     # petite image : step() rapide (les landmarks sont normalisés, la géométrie est la même)


@pytest.fixture
def horloge(monkeypatch):
    from types import SimpleNamespace
    h = SimpleNamespace(t=1000.0)
    monkeypatch.setattr(v2, "time", SimpleNamespace(monotonic=lambda: h.t))
    return h


def resultat(lmk, w, h):
    from types import SimpleNamespace
    pts = [SimpleNamespace(x=u / w, y=v / h, z=z / w) for u, v, z in lmk]
    return SimpleNamespace(face_landmarks=[pts], face_blendshapes=[], facial_transformation_matrixes=[])


@pytest.fixture
def scene(faux_tracker, horloge, tete):
    """Tracker v2 dont le détecteur voit la tête synthétique : pendant une calibration elle suit la
    consigne (immobile puis petits cercles), sinon elle regarde scene.cible avec la pose demandée."""
    from types import SimpleNamespace
    cam_p = v2.Camera(PW, PH)
    rng = np.random.default_rng(8)
    s = SimpleNamespace(cible=(0.5, 0.5), yaw=0.0, pitch=0.0, decalage=(0, 0, 0), derive=(0.0, 0.0), trackers=[])

    def brancher(t):
        t.cap.image = np.full((PH, PW, 3), 128, np.uint8)

        def detect(image, ts):
            if t.cal is not None:
                sd_deg, sd_cm = (3.0, 1.0) if t.cal.kind == "head" else (0.3, 0.1)
                lmk = regarder(tete, t.cal.target, cam_p, *rng.normal(0, sd_deg, 2), rng.normal(0, sd_cm, 3))
            elif t.ctrl is not None and t.ctrl.target is not None:   # contrôle de dérive : cible + dérive simulée
                lmk = regarder(tete, (t.ctrl.target[0] + s.derive[0], t.ctrl.target[1] + s.derive[1]), cam_p)
            else:
                lmk = regarder(tete, s.cible, cam_p, s.yaw, s.pitch, s.decalage)
            return resultat(lmk, PW, PH)
        t.landmarker.detect_for_video = detect
        s.trackers.append(t)
        return t

    def avancer(t, n=1):
        for _ in range(n):
            horloge.t += DT
            assert t.step()
    # plisser=0 : la scène synthétique a une ouverture des yeux constante (pas de consigne à suivre) ;
    # protocole « grille » par défaut ici (la calibration riche a ses propres tests)
    s.nouveau = lambda **kw: brancher(faux_tracker("v2", **{"plisser": 0, "protocole": "grille", **kw}))
    s.avancer, s.cam = avancer, cam_p
    yield s
    for t in s.trackers:
        t.close()


def test_v2_calibration_complete_par_step(scene, tete, tmp_path, monkeypatch):
    """C -> 16 cibles fixes + 3 cibles « tête » parcourues par step() -> modèle juste, sauvegardé, qui
    suit le regard quand la tête bouge, et ignore une tête trop tournée."""
    monkeypatch.setattr(random, "shuffle", lambda x: None)
    fichier = tmp_path / "calibration_v2.npz"
    t = scene.nouveau(calibration_file=fichier)
    t.start_calibration()
    hints = set()
    for _ in range(3000):
        scene.avancer(t)
        if not t.calibrating:
            break
        hints.add(t.calibration_hint)
    # consigne « immobile », puis les trois consignes de la phase « tête », puis la pause de contrôle
    assert "Fixe le point, tête immobile" in hints and "Détends-toi et regarde l'écran normalement" in hints
    assert {"Garde les yeux sur le point et " + c for c in v2.CAL_HEAD_CONSIGNES} <= hints
    assert t.calibrated, t.status
    assert not t.calibration_a_refaire, t.message_calibration
    assert t.status.startswith("CALIBRE 3D") and "ATTENTION" not in t.status
    assert np.all(t.erreur_calibration < 5e-3)
    assert t.distance_calibration == pytest.approx(51.0, abs=1.0)
    assert fichier.exists() and t.base_model is t.model
    assert t.controle_calibration is not None and not t.controle_calibration["depasse"]
    assert t.echantillons_calibration()["landmarks"].shape[0] > 500

    scene.cible, scene.yaw, scene.pitch, scene.decalage = (0.2, 0.3), 10.0, -6.0, (3, -2, 6)
    scene.avancer(t, 5)
    assert t.usable and t.gaze == pytest.approx((0.2, 0.3), abs=0.01)
    yaw, pitch, _, dist = t.head_pose
    # repère de la tête reconstruit par Procrustes : à ~1,5° près du vrai
    assert (yaw, pitch) == pytest.approx((-10, -6), abs=2.0) and dist == pytest.approx(57, abs=1.0)
    assert len(t._recent) > 0 and t._recent[-1][1]["ang"].shape == (2,)   # gardé pour la recalibration

    t._qualite.delai = 0
    scene.yaw = 60.0                                  # au-delà de MAX_HEAD_ANGLE_DEG
    scene.avancer(t)                                  # sort encore l'image précédente (tampon d'une image)
    avant = t.gaze.copy()
    scene.avancer(t, 3)
    assert not t.usable and np.all(t.gaze == avant)
    assert abs(t.head_pose[0]) > v2.MAX_HEAD_ANGLE_DEG
    assert t.qualite == "Tête trop tournée"

    # la calibration sauvegardée redonne le même regard au lancement suivant
    t2 = scene.nouveau()
    t2.load_calibration(fichier)
    assert t2.calibrated and t2.status == "CALIBRE 3D (chargee)"
    scene.yaw = 0.0
    scene.avancer(t2)                                 # 1re image : focale remise à l'échelle de l'image reçue
    assert t2.cam.f == pytest.approx(t.cam.f)
    lmk = regarder(tete, (0.7, 0.6), scene.cam)
    o1, o2 = t.head.observe(lmk), t2.head.observe(lmk)
    np.testing.assert_allclose(t2.model.predict(v2.stack_obs([o2], [0.1])),
                               t.model.predict(v2.stack_obs([o1], [0.1])), atol=1e-9)


def test_v2_changement_de_resolution_met_la_focale_a_l_echelle(scene, calibre):
    t = scene.nouveau()
    t.cam = v2.Camera(PW * 2, PH * 2, f=300.0)
    t.head = v2.HeadModel(calibre[1][0].pts, calibre[1][0].eyes, t.cam)
    t.model = t.base_model = calibre[1][1]
    scene.avancer(t)
    assert (t.cam.w, t.cam.h) == (PW, PH) and t.cam.f == pytest.approx(150.0)
    assert t.head.cam is t.cam


def test_v2_mesure_geometrique_en_echec(scene, calibre):
    t = scene.nouveau()
    t.cam = v2.Camera(PW, PH)
    t.head, t.model = calibre[1][0], calibre[1][1]

    class TeteCassee:
        cam = t.cam

        def observe(self, lmk):
            raise np.linalg.LinAlgError("SVD")
    t.head = TeteCassee()
    scene.avancer(t, 3)
    assert t.head_pose is None and not t.usable and t.last_valid is None


def test_v2_annotation_sans_erreur(scene, calibre):
    from types import SimpleNamespace
    t = scene.nouveau(annotate=True)
    scene.avancer(t)                                  # pas encore de modèle de tête
    t.cam = v2.Camera(PW, PH)
    t.head, t.model = v2.HeadModel(calibre[1][0].pts, calibre[1][0].eyes, t.cam), calibre[1][1]
    scene.avancer(t)
    assert t.head_pose is not None
    t.landmarker.detect_for_video = lambda image, ts: SimpleNamespace(
        face_landmarks=[], face_blendshapes=[], facial_transformation_matrixes=[])
    scene.avancer(t)                                  # « Pas de visage »
    assert t.frame is not None


def test_v2_fin_de_calibration_en_echec(scene):
    from types import SimpleNamespace
    t = scene.nouveau()
    t.cam = v2.Camera(PW, PH)

    def echec(cam):
        raise np.linalg.LinAlgError("singulière")
    for fit in (echec, lambda cam: None):
        t.cal = SimpleNamespace(fit=fit, skipped=0)
        t._finish_calibration()
        assert not t.calibrated and not t.calibrating
        assert t.calibration_a_refaire and "échouée" in t.message_calibration


def test_v2_calibration_hint_et_state(scene):
    t = scene.nouveau()
    assert t.calibration_hint is None and t.calibration_state() is None
    t.start_calibration()
    scene.avancer(t)
    assert t.calibration_hint == "Fixe le point, tête immobile"
    cible, frac, collecte, idx, total, *_ = t.calibration_state()
    assert (idx, total) == (1, 19) and not collecte and 0 <= frac < 1
    t.cal.idx = 16
    t.cal.t0 = v2.time.monotonic() - v2.CAL_HEAD_SETTLE_S - 0.5
    assert t.calibration_hint.startswith("Garde les yeux sur le point et ")
    cible, frac, collecte, idx, *_ = t.calibration_state()
    assert cible == v2.CAL_HEAD_TARGETS[0] and collecte and idx == 17
    t.cancel_calibration()
    scene.avancer(t)
    assert not t.calibrating and t.message_calibration == "Calibration annulée"


def test_v2_recentrage(scene, calibre):
    t = scene.nouveau()
    t.cam = v2.Camera(PW, PH)
    t.head = v2.HeadModel(calibre[1][0].pts, calibre[1][0].eyes, t.cam)
    t.model = t.base_model = calibre[1][1]
    scene.cible = (0.3, 0.7)
    scene.avancer(t, 5)
    t.recenter()
    scene.avancer(t, 4)
    assert t.offset == pytest.approx((0.2, -0.2), abs=0.01)
    assert t.gaze == pytest.approx((0.5, 0.5), abs=0.01)


def test_recal_v2_ignoree_sans_calibration_ou_pendant_la_calibration(tracker_calibre, tete, cam):
    t = tracker_calibre
    t.cal = v2.Calibration3D()
    ajouter_clics(t, tete, cam, [(0.3, 0.3)], np.zeros(2))
    assert len(t.recal_points) == 0
    t.cal, t.base_model = None, None
    modele = t.model
    t.recal_points.append(("obs", (0.5, 0.5), 1.0))
    t._refit_recal()                                  # pas de calibration de référence : rien à corriger
    assert t.model is modele
