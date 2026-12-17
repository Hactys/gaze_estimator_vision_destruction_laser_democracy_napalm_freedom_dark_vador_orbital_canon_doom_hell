"""Modèles de regard préentraînés (regard/) : géométrie, estimateurs, calibration courte, banc
d'arbitrage. Sans réseau, sans poids, sans torch : données synthétiques et estimateurs factices."""
import builtins
import math

import numpy as np
import pytest

from eyetracker.regard import geometrie as geo
from eyetracker.regard.estimateurs import (MODELES, ErreurModele, EstimateurFactice, Spec, Visage,
                                           creer_estimateur, decoder, pretraiter)
from eyetracker.utils_v2 import Camera, GeoGazeModel, rot_x, rot_y


# --- géométrie ------------------------------------------------------------------------------------
def test_angles_vecteur_aller_retour():
    rng = np.random.default_rng(0)
    pa = rng.uniform(-0.6, 0.6, (50, 2))
    np.testing.assert_allclose(geo.angles(geo.vecteur(pa[:, 0], pa[:, 1])), pa, atol=1e-12)


def test_convention_regard_vers_la_camera_et_vers_le_haut():
    g = geo.vecteur(0.0, 0.0)
    np.testing.assert_allclose(g, [0, 0, -1], atol=1e-12)   # droit vers la caméra
    assert geo.vecteur(0.3, 0.0)[1] < 0                     # pitch > 0 : vers le haut (y image vers le bas)
    assert geo.vecteur(0.0, 0.3)[0] < 0                     # yaw > 0 : vers la gauche de l'image


def test_ecarts_horizontal_vertical_separes():
    a, b = geo.vecteur(0.0, math.radians(3)), geo.vecteur(math.radians(2), 0.0)
    dh, dv = geo.ecarts_h_v(a, b)
    assert dh == pytest.approx(3.0, abs=1e-9) and dv == pytest.approx(-2.0, abs=1e-9)
    assert geo.ecart_angulaire(a, a) == pytest.approx(0.0, abs=1e-6)


def test_rotation_normalisation_vise_le_centre_sans_roulis():
    centre = np.array([5.0, -3.0, 50.0])
    r = geo.rotation_normalisation(centre, [-1.0, 0.1, 0.0])    # axe x retourné : corrigé
    np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(r[2], centre / np.linalg.norm(centre))
    assert r[0, 0] > 0 and r[1, 1] > 0                           # image droite


def test_normaliser_place_le_centre_du_visage_au_milieu():
    k = geo.matrice_camera(640, 480, 600.0)
    centre = np.array([4.0, 2.0, 50.0])
    px = (k @ centre)[:2] / centre[2]
    image = np.zeros((480, 640, 3), np.uint8)
    image[int(round(px[1])) - 2:int(round(px[1])) + 3, int(round(px[0])) - 2:int(round(px[0])) + 3] = 255
    patch, rot = geo.normaliser(image, k, centre, [1, 0, 0], 960.0, 60.0, 224)
    ys, xs = np.nonzero(patch[:, :, 0] > 100)
    assert abs(xs.mean() - 112) < 2 and abs(ys.mean() - 112) < 2
    # le regard normalisé, ramené dans le repère caméra, retrouve le regard d'origine
    g = geo.vecteur(0.1, -0.2)
    np.testing.assert_allclose(rot.T @ (rot @ g), g, atol=1e-12)


def test_angles_tete_conventions_de_la_v2():
    assert np.allclose(geo.angles_tete([0, 0, -1], np.eye(3)), [0, 0])
    th, ph = geo.angles_tete(geo.vecteur(0.0, -0.2), np.eye(3))   # vers la droite de l'image : θ > 0
    assert th > 0 and abs(ph) < 1e-12
    th, ph = geo.angles_tete(geo.vecteur(-0.2, 0.0), np.eye(3))   # vers le bas : φ > 0
    assert ph > 0


def test_recadrer_et_boite():
    lmk = np.array([[100, 50, 0], [200, 50, 0], [100, 150, 0], [200, 150, 0]], float)
    x0, y0, x1, y1 = geo.boite_visage(lmk, 0.1)
    assert (x0, y0, x1, y1) == pytest.approx((90, 40, 210, 160))
    assert geo.recadrer(np.zeros((300, 300, 3), np.uint8), (x0, y0, x1, y1), 64).shape == (64, 64, 3)


# --- estimateurs ----------------------------------------------------------------------------------
def test_registre_complet_et_licences_notees():
    assert {"eth-xgaze-r18", "gazetr", "l2cs-r50", "mobilegaze-mobileone"} <= set(MODELES)
    for s in MODELES.values():
        assert s.entree in ("normalise", "recadre") and s.licence_poids and s.donnees and s.source
        assert s.fichier.name == f"{s.nom}.onnx"


def test_modele_inconnu_message_clair():
    with pytest.raises(ErreurModele, match="inconnu.*eth-xgaze-r18"):
        creer_estimateur("pas-un-modele")


def test_poids_absents_message_clair(tmp_path):
    pytest.importorskip("onnxruntime")
    with pytest.raises(ErreurModele, match="eyetracker-regard preparer eth-xgaze-r18"):
        creer_estimateur("eth-xgaze-r18", fichier=tmp_path / "absent.onnx")


def test_onnxruntime_absent_message_clair(monkeypatch):
    vrai_import = builtins.__import__

    def faux_import(nom, *a, **kw):
        if nom == "onnxruntime":
            raise ImportError(nom)
        return vrai_import(nom, *a, **kw)
    monkeypatch.setattr(builtins, "__import__", faux_import)
    with pytest.raises(ErreurModele, match="onnxruntime"):
        creer_estimateur("eth-xgaze-r18")


def test_decoder_bins_et_angles():
    spec = MODELES["mobilegaze-r18"]
    yaw, pitch = np.full((1, 90), -50.0), np.full((1, 90), -50.0)
    yaw[0, 45] = 50.0      # 45 × 4 - 180 = 0°
    pitch[0, 50] = 50.0    # 50 × 4 - 180 = 20°
    p, y = decoder(spec, [yaw, pitch])
    assert y == pytest.approx(0.0, abs=1e-6) and p == pytest.approx(math.radians(20), abs=1e-6)
    p, y = decoder(MODELES["eth-xgaze-r18"], [np.array([[0.1, -0.2]])])
    assert (p, y) == pytest.approx((0.1, -0.2))
    p, y = decoder(MODELES["gazetr"], [np.array([[0.1, -0.2]])])   # GazeTR : (yaw, pitch)
    assert (p, y) == pytest.approx((-0.2, 0.1))


def _visage():
    cam = Camera(640, 480, 600.0)
    rng = np.random.default_rng(1)
    lmk = np.column_stack([rng.uniform(250, 390, 478), rng.uniform(170, 330, 478), rng.normal(0, 5, 478)])
    return Visage(np.full((480, 640, 3), 120, np.uint8), lmk, cam, (np.eye(3), np.array([0, 0, 50.0]), 1 / 50))


def test_pretraiter_formes_et_normalisation():
    v = _visage()
    for nom in ("eth-xgaze-r18", "gazetr", "l2cs-r50"):
        spec = MODELES[nom]
        x, rot = pretraiter(spec, v)
        assert x.shape == (1, 3, spec.taille, spec.taille) and x.dtype == np.float32
        assert rot is not None
    x, _ = pretraiter(MODELES["gazetr"], v)          # sans moyenne : valeurs entre 0 et 1
    assert 0 <= x.min() and x.max() <= 1
    sans_pose = Visage(v.image, v.lmk, v.camera, None)
    assert pretraiter(MODELES["eth-xgaze-r18"], sans_pose) == (None, None)   # normalisation impossible
    assert pretraiter(MODELES["l2cs-r50"], sans_pose)[0] is not None         # le recadrage s'en passe


def test_estimateur_onnx_minimal(tmp_path):
    """Un vrai fichier ONNX (réseau constant) passe par EstimateurOnnx (saute sans onnx)."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper
    spec = Spec("essai", "essai", "recadre", 32, sortie="angles")
    const = helper.make_tensor("c", TensorProto.FLOAT, [1, 2], [0.1, -0.2])
    graphe = helper.make_graph(
        [helper.make_node("ReduceMean", ["image"], ["m"], keepdims=0),
         helper.make_node("Constant", [], ["regard"], value=const)],
        "g", [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 32, 32])],
        [helper.make_tensor_value_info("regard", TensorProto.FLOAT, [1, 2])])
    f = tmp_path / "essai.onnx"
    onnx.save(helper.make_model(graphe, opset_imports=[helper.make_opsetid("", 17)]), f)
    from eyetracker.regard.estimateurs import EstimateurOnnx
    g = EstimateurOnnx(spec, f).estimer(_visage())
    assert np.linalg.norm(g) == pytest.approx(1.0)


def test_estimateur_factice_normalise():
    e = EstimateurFactice(lambda v: [0, 0, -2])
    assert np.allclose(e.estimer(None), [0, 0, -1]) and e.appels == 1


# --- calibration courte ---------------------------------------------------------------------------
def _obs_synthetiques(n, rng, gain=1.0, offset=(0.0, 0.0)):
    ang = rng.uniform(-0.25, 0.25, (n, 2))
    return {"O": np.tile([0.0, 0.0, 55.0], (n, 1)) + rng.normal(0, 1, (n, 3)),
            "R": np.array([rot_y(a) @ rot_x(b) for a, b in rng.normal(0, 0.05, (n, 2))]),
            "ang": ang * gain + np.array(offset), "bv": np.zeros(n), "ap": np.zeros(n)}, ang


def test_calibration_courte_retrouve_l_ecran_avec_9_points():
    from eyetracker.regard.calibration import PARAMS_COURTS, ajuster_court
    rng = np.random.default_rng(3)
    vrai = np.zeros(25)
    vrai[[0, 2, 4, 5]] = [0.02, 0.5, 0.02, 0.4]   # écran : 50 cm de large, caméra au milieu en haut
    obs, ang = _obs_synthetiques(60, rng)
    cibles = GeoGazeModel.predict_with(vrai, obs)
    biais = dict(obs, ang=obs["ang"] + [0.03, -0.04])    # biais de l'œil (kappa)
    m = ajuster_court({k: v[:9] for k, v in biais.items()}, cibles[:9])
    assert len(PARAMS_COURTS) == 10
    err = np.abs(m.predict({k: v[9:] for k, v in biais.items()}) - cibles[9:])
    assert err.max() < 0.01


# --- banc d'arbitrage -----------------------------------------------------------------------------
def test_choisir_calibration_repartie():
    from eyetracker.regard.arbitrage import choisir_calibration
    rng = np.random.default_rng(0)
    c = np.vstack([rng.uniform(0, 100, (50, 2)), [[0, 0], [100, 0], [0, 100], [100, 100]]])
    idx = choisir_calibration(c, 5)
    assert len(set(idx)) == 5
    assert {50, 51, 52, 53} <= set(idx)        # les quatre coins sont pris


def test_ecran_vers_camera():
    from eyetracker.regard.donnees import ecran_vers_camera
    ecran = {"taille_px": (1000, 500), "taille_mm": (300, 150), "R": np.eye(3), "t": np.array([-150, 10, 0])}
    np.testing.assert_allclose(ecran_vers_camera(ecran, [[500, 250]]), [[0, 85, 0]])


def _lignes_synthetiques(rng, n_sessions=2, par_session=30, bruit_v=0.0):
    """Lignes de mesures comme celles de mesurer_v2, sur un écran et une géométrie connus."""
    ecran = {"taille_px": (1280, 800), "taille_mm": (330, 206), "R": rot_x(math.radians(-10)),
             "t": np.array([-165.0, 10.0, 0.0])}
    from eyetracker.regard.donnees import ecran_vers_camera
    lignes, g = [], []
    for s in range(n_sessions):
        for i in range(par_session):
            cible = rng.uniform([50, 50], [1230, 750])
            fc = np.array([0.0, 40.0, 550.0]) + rng.normal(0, 10, 3)
            p3 = ecran_vers_camera(ecran, cible)[0]
            vrai = (p3 - fc) / np.linalg.norm(p3 - fc)
            r = np.eye(3)
            ang = geo.angles_tete(vrai, r) + [0.0, rng.normal(0, bruit_v)]
            lignes.append({"groupe": f"p00/day{s}", "nom": f"{s}/{i}", "cible_px": cible, "ok": True, "R": r,
                           "O": fc / 10, "ang": ang, "bv": 0.0, "ap": 0.3, "ecran": ecran,
                           "regard_3d": (fc, p3)})
            g.append(vrai)
    return lignes, np.array(g)


def test_evaluer_erreur_faible_sur_donnees_parfaites():
    from eyetracker.regard.arbitrage import angles_methode, evaluer, sans_calibration
    lignes, g = _lignes_synthetiques(np.random.default_rng(4))
    for calib in ("court", "complet"):
        ev = evaluer(lignes, angles_methode(lignes, None, "v2"), 9, calib=calib)
        assert ev["sessions"] == 2 and len(ev["dx_deg"]) == 2 * 21
        assert np.abs(ev["dx_deg"]).mean() < 0.5 and np.abs(ev["dy_deg"]).mean() < 0.5
    h, v, t = sans_calibration(lignes, g)
    assert np.abs(t).max() < 1e-6


def test_hybride_prend_la_verticale_du_modele():
    from eyetracker.regard.arbitrage import angles_methode, evaluer
    rng = np.random.default_rng(5)
    lignes, g = _lignes_synthetiques(rng, bruit_v=0.05)     # v2 bruitée en vertical seulement
    v2 = evaluer(lignes, angles_methode(lignes, None, "v2"), 16)
    hyb = evaluer(lignes, angles_methode(lignes, g, "hybride"), 16)
    assert np.abs(hyb["dy_deg"]).mean() < 0.3 * np.abs(v2["dy_deg"]).mean()


def test_analyser_et_rapport(tmp_path):
    from eyetracker.regard import arbitrage
    rng = np.random.default_rng(6)
    lignes, g = _lignes_synthetiques(rng)
    variantes = [{"i": i, "k": k, "lmk": None, "ang": lignes[i]["ang"] + rng.normal(0, 0.001, 2),
                  "O": lignes[i]["O"], "R": lignes[i]["R"], "bv": 0.0, "ap": 0.3}
                 for i in range(0, len(lignes), 6) for k in range(4)]
    arbitrage._sauver(tmp_path / "mesures_v2.npz", lignes, variantes)
    gv = np.array([g[v["i"]] for v in variantes])
    np.savez_compressed(tmp_path / "regard_eth-xgaze-r18.npz", g=g, gv=gv, temps=np.array([0.01]))
    res = arbitrage.analyser(tmp_path, ["eth-xgaze-r18", "absent"])
    assert set(res["methodes"]) == {"v2", "eth-xgaze-r18", "eth-xgaze-r18+v2"}
    r = res["methodes"]["eth-xgaze-r18"]
    assert r["k16_court"]["v_deg"] < 0.5 and r["sans_calibration"]["tot_deg"] < 1e-3
    assert r["k9_court"]["stabilite_px"]["y"] < 5
    md = arbitrage.rapport_markdown(res, {"eth-xgaze-r18": {1: 20.0, 2: 12.0, 4: 8.0}}, ["eth-xgaze-r18"])
    assert "| eth-xgaze-r18+v2 |" in md and "20 / 12 / 8" in md


def test_source_video(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from eyetracker.regard.donnees import SourceVideo
    f = str(tmp_path / "v.avi")
    w = cv2.VideoWriter(f, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    if not w.isOpened():
        pytest.skip("pas d'encodeur MJPG")
    for _ in range(10):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()
    ech = list(SourceVideo(f, [(0.25, 10, 20, "a"), (0.55, 30, 40, "b")], pas=2))
    assert [e.groupe for e in ech] == ["a", "b", "b"]   # images 4, 6, 8 : la 0 et la 2 précèdent la 1re cible
    assert np.allclose(ech[-1].cible_px, [30, 40])
