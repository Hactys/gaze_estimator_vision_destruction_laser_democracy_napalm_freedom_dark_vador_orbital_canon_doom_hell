import json
import math
from datetime import datetime

import numpy as np
import pytest

pytest.importorskip("mediapipe")
from eyetracker import utils, utils_v2  # noqa: E402
from eyetracker import qualif as cal  # noqa: E402

# Messages de statut réels (banc du 9/12 et du 14/12/2026)
STATUT_V1 = "CALIBRE - erreur validee: x 4.0% y 7.6% (train x 3.4% y 5.8%) | lambda 0.002 | tete: yaw 2.7 pitch 2.6 deg"
STATUT_V2_ANCIEN = "CALIBRE 3D - erreur validee: x 2.1% y 4.6% (train x 1.6% y 3.2%) | tete en mouvement: x 1.0% y 3.4%"
STATUT_V2 = ("CALIBRE 3D - erreur validee: x 228 px y 220 px (2.1° 2.0°) (train x 169 px y 156 px (1.5° 1.4°)) | "
             "tete en mouvement: x 335 px y 343 px (3.1° 3.1°) | tete fixe: yaw 0.3 pitch 0.5 deg dist 0.1 cm | "
             "tete en mouvement: yaw 7.7 pitch 3.8 deg dist 0.6 cm")


def modele_v2(params):
    eyes = np.array([[-3.15, -0.3, 1.0], [3.15, -0.3, 1.0]])
    return {"pts": np.zeros((len(utils_v2.RIGID_IDX), 3)), "eyes": eyes, "f_ratio": np.array(0.866),
            "params": np.asarray(params, dtype=float)}


def passation(dossier, tracker="v2", statut=STATUT_V2, modele=None, **extra):
    dossier.mkdir(parents=True)
    s = {"version": 2, "tracker": tracker, "date": "2026-12-14 18:37", "calibration": statut, **extra}
    if modele is not None:
        s["modele_calibration"] = {k: np.asarray(v).tolist() for k, v in modele.items()}
    (dossier / "session.json").write_text(json.dumps(s))
    return dossier


# --- statistiques ---------------------------------------------------------------------------------
def test_quantile_student():
    assert math.isnan(cal.quantile_student(0))
    assert cal.quantile_student(1) == 12.706
    assert cal.quantile_student(11) == 2.228            # valeur tabulée inférieure : intervalle un peu large
    assert cal.quantile_student(5000) == 1.960


def test_resumer_valeurs_connues():
    r = cal.resumer([1.0, 2.0, 3.0, None, float("nan")])
    assert r["n"] == 3 and r["moyenne"] == 2.0 and r["mediane"] == 2.0
    assert r["ecart_type"] == pytest.approx(1.0) and r["variance"] == pytest.approx(1.0)
    assert r["ic95"] == pytest.approx(4.303 / math.sqrt(3))
    assert (r["min"], r["max"]) == (1.0, 3.0)


def test_resumer_une_seule_valeur_ou_aucune():
    r = cal.resumer([5.0])
    assert r["moyenne"] == 5.0 and r["ecart_type"] is None and r["variance"] is None and r["ic95"] is None
    assert cal.resumer([]) is None and cal.resumer([None]) is None


# --- lecture --------------------------------------------------------------------------------------
def test_quantites_du_statut():
    q = cal.quantites_du_statut(STATUT_V1)
    assert q == {"erreur x (fraction de fenêtre)": pytest.approx(0.04), "erreur y (fraction de fenêtre)": pytest.approx(0.076),
                 "tête fixe : σ yaw (°)": 2.7, "tête fixe : σ pitch (°)": 2.6}
    q = cal.quantites_du_statut(STATUT_V2_ANCIEN)
    assert q["erreur x (fraction de fenêtre)"] == pytest.approx(0.021) and len(q) == 2  # « x 1.0% » n'est pas un mouvement
    q = cal.quantites_du_statut(STATUT_V2)
    assert "erreur x (fraction de fenêtre)" not in q                                   # en px : relu dans la session
    assert q["tête fixe : σ distance (cm)"] == 0.1 and q["tête en mouvement : σ yaw (°)"] == 7.7
    assert cal.quantites_du_statut(None) == {}


def test_lire_session(tmp_path):
    d = passation(tmp_path / "a", modele=modele_v2(np.arange(23.0)), erreur_calibration=[0.02, 0.03],
                  distance_calibration=51.0, calibration_a_refaire=False)
    f = cal.lire_session(d)
    assert f["tracker"] == "v2" and not f["a_refaire"] and not f["rechargee"]
    assert f["quantites"]["erreur y (fraction de fenêtre)"] == 0.03
    assert f["quantites"]["distance à la caméra (cm)"] == 51.0
    np.testing.assert_array_equal(f["modele"]["params"], np.arange(23.0))


def test_lire_session_sans_calibration_rechargee_ou_a_refaire(tmp_path):
    assert cal.lire_session(passation(tmp_path / "sim", tracker="simulation", statut=None)) is None
    assert cal.lire_session(passation(tmp_path / "v1", tracker="v1", statut=None)) is None   # passation interrompue
    f = cal.lire_session(passation(tmp_path / "re", statut="rechargée (--no-calib), enregistrée le 2026-12-14 18:00"))
    assert f["rechargee"]
    f = cal.lire_session(passation(tmp_path / "att", statut=STATUT_V2 + " | ATTENTION : la tête a bougé"))
    assert f["a_refaire"]                                    # ancienne passation : déduit du message


def test_lire_npz(tmp_path):
    fichier = tmp_path / "calibration_v2.npz"
    utils_v2.ecrire_calibration(fichier, "v2", 0, (640, 480), **modele_v2(np.ones(23)))
    f = cal.lire_npz(fichier)
    assert f["tracker"] == "v2" and f["quantites"] == {}
    assert set(f["modele"]) == {"pts", "eyes", "f_ratio", "params"}


def test_collecter_dossiers_npz_et_doublons(tmp_path):
    racine = tmp_path / "resultats_banc"
    passation(racine / "a", modele=modele_v2(np.ones(23)))
    passation(racine / "b", modele=modele_v2(np.zeros(23)))
    passation(racine / "sim", tracker="simulation", statut=None)
    (racine / "comparaison.html").write_text("")                                   # ignoré
    fichier = tmp_path / "c.npz"
    utils_v2.ecrire_calibration(fichier, "v2", 0, (640, 480), **modele_v2(np.ones(23)))  # = passation a
    fiches = cal.collecter([racine, fichier, racine / "b"])
    assert [f["source"] for f in fiches] == [str(racine / "a"), str(racine / "b")]
    with pytest.raises(FileNotFoundError):
        cal.collecter([tmp_path / "absent"])


# --- analyse --------------------------------------------------------------------------------------
def test_parametres_nommes_v1():
    modele = {"lam": np.array(0.01), "mu": np.arange(13.0), "sd": np.ones(13), "ym": np.array([0.5, 0.4]),
              "w": np.arange(26.0).reshape(13, 2)}
    p = cal.parametres_nommes("v1", modele)
    assert p["lambda ridge"] == 0.01 and p["poids y ← fx"] == 1.0 and p["poids x ← fx·fy"] == 24.0
    assert p["moyenne de yaw"] == 5.0 and p["ordonnée y"] == 0.4
    assert len(cal.NOMS_V2) == utils_v2.N_PARAMS


def test_grandeurs_physiques_v2():
    p = np.zeros(utils_v2.N_PARAMS)
    p[utils_v2.P_TH + 1], p[utils_v2.P_PH + 2] = 0.5, -0.25
    p[utils_v2.P_TH] = math.radians(5)
    p[utils_v2.P_TILT] = math.radians(-10)
    g = cal.grandeurs_physiques_v2(modele_v2(p))
    assert g["gain de l'angle θ de l'œil"] == 1.5 and g["gain de l'angle φ de l'œil"] == 0.75
    assert g["offset θ (kappa horizontal, °)"] == pytest.approx(5)
    assert g["inclinaison écran x (°)"] == pytest.approx(-10)
    assert g["facteur de focale"] == 1.0
    assert g["champ horizontal équivalent (°)"] == pytest.approx(60, abs=0.01)     # f / w = 0,866 : 60°
    assert g["écart des globes (cm)"] == pytest.approx(6.3) and g["profondeur des globes (cm)"] == 1.0


def test_analyser_moyenne_variance_et_a_priori(tmp_path):
    rng = np.random.default_rng(0)
    vecteurs = rng.normal(size=(4, utils_v2.N_PARAMS)) * 0.01
    vecteurs[:, utils_v2.P_TH] = [0.3, 0.4, 0.5, 0.6]           # offset θ : loin de l'a priori (σ 0,15)
    vecteurs[:, utils_v2.P_KF] = [-1.0, 1.0, -1.0, 1.0]           # focale : plus dispersée que l'a priori (σ 0,3)
    for i, v in enumerate(vecteurs):
        passation(tmp_path / f"p{i}", modele=modele_v2(v), erreur_calibration=[0.01 * (i + 1), 0.02],
                  calibration_a_refaire=False)
    passation(tmp_path / "mauvaise", modele=modele_v2(np.full(23, 9.0)), calibration_a_refaire=True)
    passation(tmp_path / "rechargee", statut="rechargée (--no-calib)")
    passation(tmp_path / "v1", tracker="v1", statut=STATUT_V1)

    res = cal.analyser(cal.collecter([tmp_path]))
    assert {e["raison"] for e in res["ecartees"]} == {"calibration à refaire", "calibration rechargée (déjà comptée)"}
    v2 = res["trackers"]["v2"]
    assert v2["n_calibrations"] == v2["n_modeles"] == 4
    assert v2["quantites"]["erreur x (fraction de fenêtre)"]["moyenne"] == pytest.approx(0.025)
    r = v2["parametres"]["correction θ offset"]
    assert r["moyenne"] == pytest.approx(0.45) and r["variance"] == pytest.approx(np.var([0.3, 0.4, 0.5, 0.6], ddof=1))
    np.testing.assert_allclose(v2["suggestion"]["p0"], vecteurs.mean(axis=0))
    np.testing.assert_allclose(v2["suggestion"]["ecart_type"], vecteurs.std(axis=0, ddof=1))
    avis = {a["nom"]: a["avis"] for a in v2["a_priori"]}
    assert len(avis) == utils_v2.N_PARAMS - 6                      # l'affine de l'écran n'a pas d'a priori
    assert avis["correction θ offset"] == ["moyenne à plus d'un σ de l'a priori : le centrer sur la moyenne"]
    assert avis["log facteur de focale"] == ["dispersion plus large que l'a priori : l'élargir"]
    assert avis["correction θ ×φ"] == []
    assert res["trackers"]["v1"]["n_modeles"] == 0 and res["trackers"]["v1"]["parametres"] == {}

    tout = cal.analyser(cal.collecter([tmp_path]), avec_a_refaire=True)
    assert tout["trackers"]["v2"]["n_modeles"] == 5


def test_texte_signale_le_manque_de_donnees(tmp_path):
    passation(tmp_path / "a", modele=modele_v2(np.zeros(23)))
    passation(tmp_path / "b", tracker="v1", statut=STATUT_V1)
    t = cal.texte(cal.analyser(cal.collecter([tmp_path])))
    assert "Tracker v1 : 1 calibration(s), dont 0 avec les paramètres" in t
    assert "Aucun paramètre de modèle enregistré" in t
    assert "1 modèle(s) seulement" in t and "P0_MOYEN = np.array([" in t


# --- archives de calibration/historique/ ----------------------------------------------------------
def archive(dossier, params, a_refaire=False, minute=0, distance=50.0, erreur=(0.02, 0.05), camera=None, ecran=None):
    infos = {"qualite": {"statut": "CALIBRE 3D", "erreur": list(erreur), "distance_cm": distance,
                         "a_refaire": a_refaire, "tete_fixe": [0.2, 0.3, 0.1], "tete_mouvement": [3.0, 2.5, 1.0]},
             "camera": camera or {"index": 0, "nom": "Integrated Camera", "resolution_demandee": [640, 480],
                                  "resolution_image": [640, 480], "exposition": 0},
             "ecran": ecran or {"fenetre_px": [1920, 1080], "bureau_px": [1920, 1080], "largeur_ecran_cm": 34.5},
             "systeme": {"machine": "x86_64"}, "origine": "application",
             "reglages": {"champ_camera_suppose_deg": 60.0}}
    return utils.archiver_calibration(dossier, "v2", 0, (640, 480), infos,
                                      date=datetime(2026, 12, 16, 10, minute), **modele_v2(params))


def test_lire_archive_qualite_et_contexte(tmp_path):
    f = cal.lire_npz(archive(tmp_path, np.ones(23), distance=48.0))
    assert f["tracker"] == "v2" and f["date"] == "2026-12-16 10:00:00" and f["statut"] == "CALIBRE 3D"
    assert set(f["modele"]) == {"pts", "eyes", "f_ratio", "params"}                 # « infos » n'est pas un paramètre
    q = f["quantites"]
    assert q["erreur y (fraction de fenêtre)"] == 0.05 and q["distance à la caméra (cm)"] == 48.0
    assert q["tête en mouvement : σ distance (cm)"] == 1.0
    assert f["contexte"]["camera"]["nom"] == "Integrated Camera" and f["contexte"]["origine"] == "application"
    v = cal.variables_contexte(f)
    assert v["largeur de la fenêtre (cm)"] == 34.5 and v["largeur de l'image caméra (px)"] == 640
    assert v["distance à la caméra (cm)"] == 48.0
    assert cal.nom_configuration(f) == "v2 · Integrated Camera 640×480 · écran 1920×1080 px, 34.5 cm"


def test_largeur_de_la_fenetre_deduite_de_l_ecran(tmp_path):
    f = cal.lire_npz(archive(tmp_path, np.ones(23), ecran={"fenetre_px": [960, 540], "bureau_px": [1920, 1080],
                                                            "largeur_ecran_cm": 34.0}))
    assert cal.variables_contexte(f)["largeur de la fenêtre (cm)"] == 17.0


def test_collecter_historique_et_doublon_avec_la_passation(tmp_path):
    historique = tmp_path / "historique"
    archive(historique, np.ones(23))                                 # même calibration que la passation a
    archive(historique, np.full(23, 2.0), minute=1)
    archive(historique, np.full(23, 3.0), a_refaire=True, minute=2)
    passation(tmp_path / "res" / "a", modele=modele_v2(np.ones(23)))
    res = cal.analyser(cal.collecter([tmp_path / "res", historique]))
    assert len(res["gardees"]) == 2 and res["gardees"][0] == str(tmp_path / "res" / "a")
    assert [e["raison"] for e in res["ecartees"]] == ["calibration à refaire"]
    v2 = res["trackers"]["v2"]
    assert v2["parametres"]["correction θ offset"]["moyenne"] == 1.5
    assert v2["quantites"]["distance à la caméra (cm)"]["n"] == 1     # la passation a n'a pas de distance


def test_configurations_cameras_et_correlations(tmp_path):
    autre = {"index": 1, "nom": "USB Cam", "resolution_demandee": [1280, 720], "resolution_image": [1280, 720],
             "exposition": 150}
    for i, d in enumerate([40.0, 50.0, 60.0, 70.0, 55.0]):
        p = np.zeros(utils_v2.N_PARAMS)
        p[utils_v2.P_TH + 1] = d / 100                                 # gain de l'œil qui croît avec la distance
        archive(tmp_path, p, minute=i, distance=d, erreur=(0.01 + d / 1000, 0.03),
                camera=autre if i == 4 else None)
    res = cal.analyser(cal.collecter([tmp_path]))
    conf = {c["configuration"]: c for c in res["configurations"]}
    assert conf["v2 · Integrated Camera 640×480 · écran 1920×1080 px, 34.5 cm"]["n"] == 4
    assert conf["v2 · USB Cam 1280×720 · écran 1920×1080 px, 34.5 cm"]["distance_cm"] == 55.0
    cams = {c["camera"]: c for c in res["cameras"]}
    assert cams["Integrated Camera 640×480"]["champ_equivalent"]["moyenne"] == pytest.approx(60, abs=0.01)
    assert cams["Integrated Camera 640×480"]["champ_suppose_deg"] == 60.0
    paires = {(c["variable"], c["grandeur"]): c for c in res["correlations"]}
    c = paires[("distance à la caméra (cm)", "gain de l'angle θ de l'œil")]
    assert c["r"] == pytest.approx(1.0) and c["n"] == 5
    assert paires[("distance à la caméra (cm)", "erreur x (fraction de fenêtre)")]["r"] == pytest.approx(1.0)
    assert ("distance à la caméra (cm)", "erreur y (fraction de fenêtre)") not in paires     # constante
    assert all(abs(c["r"]) >= cal.SEUIL_CORRELATION for c in res["correlations"])
    t = cal.texte(res)
    assert "Configurations matérielles" in t and "Champ horizontal des caméras" in t and "r = +1.00" in t


def test_correlation():
    assert cal.correlation([1, 2, 3], [1, 2, 3]) is None                   # trop peu de couples
    assert cal.correlation([1, 2, 3, 4], [5, 5, 5, 5]) is None             # constante
    r, n = cal.correlation([1, 2, None, 3, 4, 5], [2, 4, 9, 6, 8, float("nan")])
    assert r == pytest.approx(1.0) and n == 4


# --- ligne de commande ----------------------------------------------------------------------------
def test_main_qualif(tmp_path, capsys, monkeypatch):
    historique, banc = tmp_path / "historique", tmp_path / "resultats_banc"
    passation(banc / "a", modele=modele_v2(np.ones(23)))
    monkeypatch.setattr(cal, "DOSSIER_HISTORIQUE", historique)        # absent : ignoré
    monkeypatch.setattr(cal, "DOSSIER_RESULTATS_BANC", banc)
    sortie = tmp_path / "qualif.json"
    cal.main(["--sortie", str(sortie)])
    assert "1 calibration(s) retenue(s)" in capsys.readouterr().out
    archive(historique, np.full(23, 2.0))                             # défaut : historique + resultats_banc
    cal.main(["--sortie", str(sortie)])
    assert "2 calibration(s) retenue(s)" in capsys.readouterr().out
    res = json.loads(sortie.read_text())
    assert res["trackers"]["v2"]["suggestion"]["p0"] == [1.5] * 23


def test_main_qualif_sans_source(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cal, "DOSSIER_HISTORIQUE", tmp_path / "h")
    monkeypatch.setattr(cal, "DOSSIER_RESULTATS_BANC", tmp_path / "r")
    with pytest.raises(SystemExit) as e:
        cal.main([])
    assert e.value.code == 1 and "Aucune calibration" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        cal.main([str(tmp_path / "absent")])
    assert e.value.code == 1 and "Lecture des calibrations impossible" in capsys.readouterr().out
