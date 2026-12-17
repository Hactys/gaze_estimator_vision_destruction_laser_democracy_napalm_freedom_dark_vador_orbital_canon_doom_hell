"""Analyse hors ligne des signaux verticaux (banc/vertical.py) : fiches de signaux, ridge en
validation croisée, transfert calibration -> passation, de bout en bout sur une passation
synthétique (tête 3D de test_v2_geometrie, mesures de fixation fabriquées)."""
import math

import pytest

pytest.importorskip("mediapipe")
import numpy as np  # noqa: E402

from eyetracker.banc import analyse, vertical  # noqa: E402
from eyetracker.utils import EYE_A, EYE_B  # noqa: E402
from test_v2_geometrie import calibre, cam, tete  # noqa: E402,F401

H = 1000.0


def cibles_fixes(n_par_cible=20, rng=None):
    ys = np.repeat([0.1, 0.3, 0.5, 0.7, 0.9, 0.2, 0.8, 0.4], n_par_cible)
    groupes = np.repeat(np.arange(8), n_par_cible)
    return ys, groupes


def test_fiche_signal_pente_bruit_et_erreur():
    rng = np.random.default_rng(0)
    ys, g = cibles_fixes()
    v = 0.002 * ys * H + rng.normal(0, 0.04, len(ys))     # bruit de 20 px équivalents
    f = vertical.fiche_signal(v, ys, g, H)
    assert f["pente"] == pytest.approx(0.002, rel=0.05)
    assert f["bruit_px"] == pytest.approx(20, rel=0.25)
    assert f["erreur_px"] < 10                              # moyennes par cible : bruit / sqrt(20)
    assert f["r"] > 0.99


def test_fiche_signal_sans_information():
    rng = np.random.default_rng(1)
    ys, g = cibles_fixes()
    f = vertical.fiche_signal(rng.normal(0, 1, len(ys)), ys, g, H)
    assert f["erreur_px"] > 150 and f["bruit_px"] > 1000


def test_logo_une_colonne_utile_parmi_du_bruit():
    rng = np.random.default_rng(2)
    ys, g = cibles_fixes()
    utile = 3 * ys + rng.normal(0, 0.01, len(ys))
    x = np.column_stack([utile, rng.normal(0, 1, len(ys))])
    exa, biais, sd = vertical.logo(x, ys, g, H)
    assert exa < 15 and abs(biais) < 15 and sd < 10
    seul_bruit = vertical.logo(x[:, 1:], ys, g, H)
    assert seul_bruit[0] > 100


def test_logo_poids_nuls_exclus_de_l_apprentissage():
    rng = np.random.default_rng(3)
    ys, g = cibles_fixes()
    x = (2 * ys + rng.normal(0, 0.01, len(ys)))[:, None]
    poids = np.ones(len(ys))
    faux = g == 0
    x_faux = x.copy()
    x_faux[faux] += 5.0                     # cible aberrante, mais de poids nul : elle ne biaise rien
    poids[faux] = 0.0
    exa = vertical.logo(x_faux, ys, g, H, poids=poids, evaluer=~faux)[0]
    assert exa < 15


def test_poids_groupes():
    w = vertical.poids_groupes(np.array([0, 0, 1, 1, 1, 2]), np.array(["fix"] * 5 + ["head"]))
    assert w[:2].sum() == pytest.approx(1) and w[2:5].sum() == pytest.approx(1)
    assert w[5] == pytest.approx(vertical.POIDS_TETE)


def oeil_synthetique(lmk, eye, cx, sens, iris_v, haut, bas):
    """Œil horizontal de 30 px de large centré en cx (y = 100)."""
    lmk[eye["outer"], :2] = (cx - sens * 15, 100)
    lmk[eye["inner"], :2] = (cx + sens * 15, 100)
    lmk[eye["iris"], :2] = (cx, 100 + 30 * iris_v)
    lmk[eye["top"], :2] = (cx, 100 + 30 * haut)
    lmk[eye["bottom"], :2] = (cx, 100 + 30 * bas)
    for i, (dx, dy) in zip(eye["contour"], [(4, 0), (0, -4), (-4, 0), (0, 4)]):
        lmk[i, :2] = (cx + dx, 100 + 30 * iris_v + dy)


def test_signaux_landmarks_geometrie_connue():
    lmk = np.zeros((478, 3))
    oeil_synthetique(lmk, EYE_A, 200, 1, 0.1, -0.2, 0.15)
    oeil_synthetique(lmk, EYE_B, 300, -1, 0.1, -0.2, 0.15)
    s = vertical.signaux_landmarks(lmk)
    assert s["iris_v"] == pytest.approx(0.1)
    assert s["paupiere_haut"] == pytest.approx(-0.2)
    assert s["paupiere_bas"] == pytest.approx(0.15)
    assert s["ap_lm"] == pytest.approx(0.35)
    assert s["fl_lm"] == pytest.approx(0.1 - (-0.025))
    assert s["iris_haut"] == pytest.approx(8 / 30)


def test_signaux_landmarks_oeil_degenere():
    s = vertical.signaux_landmarks(np.zeros((478, 3)))
    assert all(math.isnan(v) for v in s.values())


def passation_synthetique(dossier, calibre, rng):
    """Passation : 6 cibles de fixation, φ et bv linéaires en y (bv décalé de +0,05), ry = v2."""
    cal, res = calibre
    np.savez_compressed(dossier / "echantillons_calibration.npz", **cal.echantillons)
    essais, lignes, t = [], [], 0.0
    for i, (x, y) in enumerate([(0.5, 0.5), (0.2, 0.2), (0.8, 0.8), (0.2, 0.8), (0.8, 0.2), (0.5, 0.9)]):
        essais.append({"phase": "fixation", "index": i, "duree": 1.0, "cible": [x, y], "trajectoire": None,
                       "zone": None, "exclusion": 0.2, "debut": t, "guide": None, "fin": t + 1.0})
        for k in range(25):
            tt = t + 0.04 * k
            lignes.append({"t": tt, "phase": "fixation", "essai": i, "valide": 1, "gx": x, "gy": y,
                           "rx": x, "ry": y + 0.02 + rng.normal(0, 0.01), "yaw": 0.0, "pitch": 0.0, "dist": 50.0,
                           "t_capture": tt, "t_sortie": tt, "t_affiche": tt, "ap": 0.3, "fl": 0.0,
                           "bv": 0.6 * y + 0.05 + rng.normal(0, 0.005), "lum": 100.0, "theta": 0.0,
                           "phi": 0.4 * (y - 0.5) + rng.normal(0, 0.003), "paupiere_g": 0.1, "paupiere_d": 0.1})
        t += 1.0
    session = {"ecran": {"w": 1920, "h": 1080}, "phases": [
        {"nom": "fixation", "titre": "Fixations", "consigne": [], "essais": essais}]}
    analyse.enregistrer(dossier, session, lignes)


def test_analyser_de_bout_en_bout(tmp_path, calibre):
    passation_synthetique(tmp_path, calibre, np.random.default_rng(4))
    res = vertical.analyser(tmp_path)
    assert res["v2"]["exactitude_y"] == pytest.approx(0.02 * 1080, abs=5)
    assert res["n_calibration"] > 100
    # signaux de calibration calculés depuis les landmarks (tête synthétique, regard parfait)
    assert set(vertical.SIGNAUX_LANDMARKS) <= set(res["fiches"]["calibration"])
    assert res["fiches"]["calibration"]["phi"]["r"] > 0.95
    # φ linéaire en y dans la passation : erreur LOGO faible
    assert res["combinaisons"]["φ (v2)"]["logo_passation"][0] < 20
    assert res["combinaisons"]["modèle 3D de la v2 (référence)"]["logo_calibration"][0] < 30
    assert "transfert" in res["combinaisons"]["φ (v2)"]
    md = vertical.texte(res)
    assert "Signaux seuls (calibration)" in md and "modèle 3D de la v2" in md


def test_analyser_sans_calibration_ni_diagnostics(tmp_path, calibre):
    passation_synthetique(tmp_path, calibre, np.random.default_rng(5))
    (tmp_path / "echantillons_calibration.npz").unlink()
    res = vertical.analyser(tmp_path)
    assert res["n_calibration"] == 0 and "calibration" not in res["fiches"]
    assert "logo_calibration" not in res["combinaisons"]["φ (v2)"]


def test_main_ecrit_le_json(tmp_path, calibre, capsys):
    passation_synthetique(tmp_path, calibre, np.random.default_rng(6))
    vertical.main([str(tmp_path), "--json", str(tmp_path / "r.json")])
    assert "Combinaisons" in capsys.readouterr().out
    assert (tmp_path / "r.json").exists()


def test_logo_source_phi_vaut_la_v2_et_le_bruit_non(tmp_path, calibre):
    passation_synthetique(tmp_path, calibre, np.random.default_rng(7))
    cal = vertical.charger_calibration(tmp_path)
    ref = vertical.logo_v2(cal, H)[0]
    phi = vertical.logo_source(cal, vertical.colonnes_calibration(cal, ["phi"]), H)[0]
    bruit = vertical.logo_source(cal, np.random.default_rng(0).normal(size=len(cal["cible"])), H)[0]
    assert ref < 20 and phi < 20                 # tête synthétique sans bruit : φ suffit
    assert bruit > 100


def test_analyser_sources_phi(tmp_path, calibre):
    passation_synthetique(tmp_path, calibre, np.random.default_rng(8))
    res = vertical.analyser(tmp_path)
    assert set(vertical.SOURCES_PHI) <= set(res["sources_phi"])
    assert "Sources de φ'" in vertical.texte(res)
