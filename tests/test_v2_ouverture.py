"""Ouverture des yeux (`ap`) comme covariable de la correction de φ dans le modèle v2.

Données synthétiques à graine fixe : le φ réel dépend de l'ouverture (paupières), et on vérifie que
le modèle avec covariable réduit l'erreur validée (LOPO) et l'erreur à une ouverture différente de
celle de la calibration, que le terme reste ~0 sans variation d'ouverture, que le fichier de
calibration fait l'aller-retour (et qu'un ancien fichier est refusé) et que la calibration
signale un plissement insuffisant."""
import numpy as np
import pytest

pytest.importorskip("mediapipe")

from eyetracker import utils_v2 as v2  # noqa: E402
from eyetracker.utils import ErreurCalibration, ecrire_calibration  # noqa: E402

COEF_VRAI = 0.15          # rad de φ par 0,1 d'ouverture (échelle AP_ECHELLE)
AP_MOY = 0.30


def jeu(rng, ap_sd, ap_moy=AP_MOY, groupes=16, par_groupe=20, coef=COEF_VRAI, bruit_ap=0.002):
    """Observations synthétiques (tête de face à 50 cm) : 16 cibles, ouverture ap_moy ± ap_sd par cible.
    Le regard affiché dépend de φ + coef · (ap − AP_MOY) / 0,1 : les paupières déplacent le regard."""
    ang_c = np.column_stack([rng.uniform(-0.25, 0.25, groupes), rng.uniform(-0.2, 0.2, groupes)])
    grp = np.repeat(np.arange(groupes), par_groupe)
    ang = ang_c[grp] + rng.normal(0, 0.003, (len(grp), 2))
    # ouverture : une valeur propre à chaque cible + un petit bruit image par image
    ap = ap_moy + rng.normal(0, ap_sd, groupes)[grp] + rng.normal(0, bruit_ap, len(grp))
    obs = {"O": np.tile([0.0, 0.0, 50.0], (len(grp), 1)), "R": np.tile(np.eye(3), (len(grp), 1, 1)),
           "ang": ang, "bv": np.zeros(len(grp)), "ap": ap}
    vrai = np.zeros(v2.N_PARAMS)
    vrai[v2.P_SCREEN:v2.P_SCREEN + 6] = [0.01, 0, 0.5, 0, 0.01, 0.5]
    vrai[v2.P_PH + 7] = coef
    cibles = v2.GeoGazeModel.predict_with(vrai, obs, ap_ref=AP_MOY)
    return obs, cibles + rng.normal(0, 0.001, cibles.shape), grp, vrai


def lopo(obs, cibles, grp, sans_ap=False):
    """Erreur moyenne de validation croisée « une cible laissée de côté »."""
    o = dict(obs)
    if sans_ap:
        o["ap"] = np.full(len(grp), obs["ap"].mean())
    poids = np.ones(len(grp))
    modele = v2.GeoGazeModel().fit(o, cibles, poids)
    erreurs = []
    for g in np.unique(grp):
        w = poids.copy()
        w[grp == g] = 0.0
        m = v2.GeoGazeModel().fit(o, cibles, w, p0=modele.p.copy(), iters=3, ap_ref=modele.ap_ref)
        te = grp == g
        erreurs.append(np.abs(m.predict(v2.subset(o, te)) - cibles[te]).mean())
    return float(np.mean(erreurs))


# --- la covariable réduit l'erreur -----------------------------------------------------------------
def test_ap_reduit_l_erreur_lopo():
    obs, cibles, grp, _ = jeu(np.random.default_rng(10), ap_sd=0.03)
    avec, sans = lopo(obs, cibles, grp), lopo(obs, cibles, grp, sans_ap=True)
    assert avec < 0.5 * sans
    assert avec < 0.004


def test_ap_reduit_l_erreur_a_ouverture_differente():
    """Calibré à 0,30 ± 0,03 ; utilisé yeux plus fermés (relâchés) : 0,24."""
    rng = np.random.default_rng(11)
    obs, cibles, grp, _ = jeu(rng, ap_sd=0.03)
    avec = v2.GeoGazeModel().fit(obs, cibles, np.ones(len(grp)))
    o_sans = dict(obs, ap=np.full(len(grp), obs["ap"].mean()))
    sans = v2.GeoGazeModel().fit(o_sans, cibles, np.ones(len(grp)))
    test, cibles_t, _, _ = jeu(np.random.default_rng(12), ap_sd=0.0, ap_moy=0.24, par_groupe=5)
    err_avec = np.abs(avec.predict(test) - cibles_t).mean()
    test_sans = dict(test, ap=np.full(len(cibles_t), obs["ap"].mean()))
    err_sans = np.abs(sans.predict(test_sans) - cibles_t).mean()
    assert err_avec < 0.3 * err_sans
    assert err_avec < 0.004
    assert avec.p[v2.P_PH + 7] == pytest.approx(COEF_VRAI, abs=0.06)   # un peu rétréci par l'a priori


def test_sans_variation_d_ap_le_terme_reste_nul():
    """Ouverture constante : rien n'identifie le coefficient, l'a priori le garde près de 0."""
    obs, cibles, grp, _ = jeu(np.random.default_rng(13), ap_sd=0.0, ap_moy=AP_MOY, bruit_ap=0.0005)
    m = v2.GeoGazeModel().fit(obs, cibles, np.ones(len(grp)))
    assert abs(m.p[v2.P_PH + 7]) < 0.05 and abs(m.p[v2.P_TH + 7]) < 0.01
    assert np.abs(m.predict(obs) - cibles).mean() < 0.004


def test_ap_centre_ne_decale_pas_le_modele_a_l_ouverture_moyenne():
    obs, cibles, grp, _ = jeu(np.random.default_rng(14), ap_sd=0.03)
    m = v2.GeoGazeModel().fit(obs, cibles, np.ones(len(grp)))
    assert m.ap_ref == pytest.approx(obs["ap"].mean())
    p0 = m.p.copy()
    p0[v2.P_PH + 7] = 0.0
    a_la_moyenne = dict(obs, ap=np.full(len(grp), m.ap_ref))
    np.testing.assert_allclose(m.predict(a_la_moyenne),
                               v2.GeoGazeModel.predict_with(p0, a_la_moyenne, ap_ref=m.ap_ref), atol=1e-12)


def test_obs_sans_ap_reste_accepte():
    """Anciennes observations (sans clé « ap ») : le terme est nul."""
    o = {"O": np.zeros((1, 3)), "R": np.eye(3)[None], "ang": np.array([[0.1, 0.2]]), "bv": np.zeros(1)}
    p = np.zeros(v2.N_PARAMS)
    p[[0, 4]] = 1.0
    p[v2.P_PH + 7] = 5.0
    assert np.all(np.isfinite(v2.GeoGazeModel.predict_with(p, o)))


def test_stack_obs_porte_ap():
    o = {"O": np.zeros(3), "R": np.eye(3), "ang": np.array([0.1, 0.2]), "ap": 0.31, "dirs": None}
    assert v2.stack_obs([o, o], [0.0, 0.0])["ap"].tolist() == [0.31, 0.31]
    assert v2.stack_obs([o], [0.0], [0.5])["ap"].tolist() == [0.5]


def test_indices_de_recalibration_suivent_la_base():
    assert v2.N_BASIS == 8 and v2.N_PARAMS == 25
    assert list(v2.RECAL_PARAMS) == [v2.P_TH, v2.P_PH, v2.P_TH + 1, v2.P_PH + 2]
    assert v2.PRIOR_SIGMA[v2.P_TH + 7] < 0.01 and 0 < v2.PRIOR_SIGMA[v2.P_PH + 7] < 1


# --- consigne « plisse les yeux » ---------------------------------------------------------------------
def test_plisser_choix_des_cibles():
    assert v2.Calibration3D().plisse == set()
    cal = v2.Calibration3D(plisser=3)
    assert len(cal.plisse) == 3 and 0 not in cal.plisse and all(0 <= i < 16 for i in cal.plisse)
    assert len(v2.Calibration3D(plisser=99).plisse) == 15            # jamais la première cible
    assert v2.Calibration3D(plisser=[2, 5, 40]).plisse == {2, 5}     # choix explicite, hors grille ignoré
    assert v2.Calibration3D(plisser=0).plisse == set()


@pytest.mark.parametrize("graine", range(20))
def test_plisser_cibles_reparties_sur_lignes_et_colonnes(graine):
    """Les cibles à plisser sont choisies par position (lignes et colonnes toutes différentes, une
    au centre), quel que soit le mélange de la grille : l'ouverture ne doit pas varier qu'au bord."""
    import random
    random.seed(graine)
    for n in (2, 3, 4):
        cal = v2.Calibration3D(plisser=n)
        assert len(cal.plisse) == n and 0 not in cal.plisse
        cibles = [cal.steps[i][0] for i in cal.plisse]
        assert len({round(x, 6) for x, _ in cibles}) == n and len({round(y, 6) for _, y in cibles}) == n
        assert any(0.25 < x < 0.75 and 0.25 < y < 0.75 for x, y in cibles)   # une cible centrale
        assert sorted(t for t, _ in cal.steps[:16]) == sorted(t for t, _ in v2.Calibration3D().steps[:16])


def test_cases_a_plisser_pas_en_diagonale():
    for n in (3, 4):
        a = np.array(v2.cases_a_plisser(n), dtype=float)
        assert abs(np.corrcoef(a.T)[0, 1]) <= 0.5        # pas alignées : pas confondues avec θφ
    assert len(set(v2.cases_a_plisser(16))) == 16 and v2.cases_a_plisser(0) == []


def test_plisser_cibles_beaucoup():
    cal = v2.Calibration3D(plisser=15)
    assert len(cal.plisse) == 15 and 0 not in cal.plisse


def test_plisser_consigne_et_annonce(capsys):
    cal = v2.Calibration3D(plisser=[1])
    assert not cal.plisser_actuel
    cal.idx = 1
    assert cal.plisser_actuel and cal.kind == "fix"
    cal.idx = 2
    assert not cal.plisser_actuel
    cal.idx, cal.t0 = 1, None
    capsys.readouterr()
    cal.update(0.0, None)
    assert "plisse" in capsys.readouterr().out


def test_hint_du_tracker_plisse(faux_tracker):
    t = faux_tracker("v2")
    assert t.plisser == v2.CAL_PLISSER
    t.plisser = 0
    t.start_calibration()
    t._cmds.get_nowait()()
    assert "plisse" not in t.calibration_hint.lower()
    t.cal = v2.Calibration3D(plisser=[0])
    assert "plisse légèrement les yeux" in t.calibration_hint
    t.cal.idx = 1
    assert t.calibration_hint == "Fixe le point, tête immobile"


def test_defauts_ouverture():
    assert v2.defauts_ouverture(0.1) == []
    assert v2.defauts_ouverture(0.01) and "ouverture" in v2.defauts_ouverture(0.01)[0]
    assert v2.defauts_ouverture(None) == []


# --- la calibration mesure la variation d'ouverture ---------------------------------------------------------
def ajuster(tete_cam, ap_plisse):
    """Calibration complète sans bruit où l'ouverture vaut 0,30 sauf 0,30 − ap_plisse sur les cibles à plisser."""
    import test_v2_geometrie as g
    tete, cam = tete_cam
    import random
    random.seed(0)
    cal = v2.Calibration3D(head_phase=False, plisser=3)
    rng = np.random.default_rng(5)
    t = 0.0
    while not cal.done:
        lmk = g.regarder(tete, cal.target, cam, *rng.normal(0, 0.3, 2), rng.normal(0, 0.1, 3))
        ap = 0.30 - (ap_plisse if cal.plisser_actuel else 0.0)
        cal.update(t, (lmk, 0.0, ap))
        t += g.DT
    return cal.fit(cam)


@pytest.fixture(scope="module")
def tete_cam():
    import test_v2_geometrie as g
    return g.forme_tete(np.random.default_rng(0)), v2.Camera(g.W, g.H)


def test_variation_d_ap_mesuree_et_sans_avertissement(tete_cam):
    bouge = ajuster(tete_cam, 0.08)[5]
    moy, cv = bouge["ouverture"]
    assert 0.25 < moy < 0.30 and cv > v2.CAL_AP_MIN_CV
    assert v2.defauts_ouverture(cv) == []


def test_avertissement_si_pas_de_plissement(tete_cam):
    cv = ajuster(tete_cam, 0.0)[5]["ouverture"][1]
    assert cv < v2.CAL_AP_MIN_CV
    assert "ouverture" in v2.defauts_ouverture(cv)[0]


def test_modele_de_calibration_garde_ap_ref(tete_cam):
    model = ajuster(tete_cam, 0.08)[1]
    assert 0.25 < model.ap_ref < 0.30


# --- fichier : aller-retour et ancien format -------------------------------------------------------------------
def tableaux(**plus):
    t = {"pts": np.zeros((len(v2.RIGID_IDX), 3)), "eyes": np.zeros((2, 3)), "f_ratio": 0.9,
         "params": np.zeros(v2.N_PARAMS), "ap_ref": 0.29}
    t.update(plus)
    return t


def test_aller_retour_du_fichier_garde_ap_ref(faux_tracker, tmp_path):
    t = faux_tracker("v2")
    p = np.random.default_rng(0).normal(size=v2.N_PARAMS) * 0.01
    t.cam = v2.Camera(640, 480)
    t.head = v2.HeadModel(np.zeros((len(v2.RIGID_IDX), 3)), np.zeros((2, 3)), t.cam)
    t.model = t.base_model = v2.GeoGazeModel(p, ap_ref=0.287)
    t._save_now(tmp_path / "c.npz")
    t2 = faux_tracker("v2")
    t2.load_calibration(tmp_path / "c.npz")
    assert t2.model.ap_ref == pytest.approx(0.287)
    np.testing.assert_allclose(t2.model.p, p)


def test_ancienne_calibration_sans_ap_refusee_proprement(faux_tracker, tmp_path):
    t = tableaux()
    del t["ap_ref"]
    ecrire_calibration(tmp_path / "c.npz", "v2", 0, (640, 480), **t)
    with pytest.raises(ErreurCalibration, match="autre version"):
        faux_tracker("v2").load_calibration(tmp_path / "c.npz")


def test_ancienne_calibration_23_parametres_refusee(faux_tracker, tmp_path):
    ecrire_calibration(tmp_path / "c.npz", "v2", 0, (640, 480), **tableaux(params=np.zeros(23)))
    with pytest.raises(ErreurCalibration, match="autre version"):
        faux_tracker("v2").load_calibration(tmp_path / "c.npz")
