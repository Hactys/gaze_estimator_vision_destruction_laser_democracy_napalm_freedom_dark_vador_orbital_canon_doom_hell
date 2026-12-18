"""Tracker « modèle de regard » (regard/tracker.py) et sa sélection (main, banc) : estimateurs
factices, visage synthétique, caméra et MediaPipe factices (fixture faux_tracker)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from eyetracker.regard import geometrie as geo
from eyetracker.regard.estimateurs import ErreurModele, EstimateurFactice

pytest.importorskip("mediapipe")
from eyetracker import utils_v2  # noqa: E402
from eyetracker.regard.tracker import (CalibrationRegard, GazeTrackerModele, TeteRegard,  # noqa: E402
                                       lire_choix)


def visage_synthetique(cam, yaw=0.0, distance=50.0, graine=0):
    """478 landmarks (pixels, z relatif comme MediaPipe) d'un nuage 3D rigide vu par `cam`."""
    rng = np.random.default_rng(graine)
    pts = rng.normal(0, [5, 6, 2], (478, 3))
    yeux = {33: (-4.5, 0, 0), 133: (-1.5, 0, 0), 362: (1.5, 0, 0), 263: (4.5, 0, 0), 468: (-3, 0, -0.5),
            473: (3, 0, -0.5)}
    for i, p in yeux.items():
        pts[i] = p
    pts = pts @ utils_v2.rot_y(yaw).T + [0, 0, distance]
    u = pts[:, :2] / pts[:, 2:] * cam.f + cam.c
    return np.column_stack([u, (pts[:, 2] - distance) * cam.f / distance])


def test_tete_regard_prend_les_angles_du_modele():
    cam = utils_v2.Camera(640, 480)
    lmk = visage_synthetique(cam)
    g = geo.vecteur(math.radians(-5), math.radians(8))
    for fusion in ("modele", "hybride"):
        classe = type("T", (TeteRegard,), {"fusion": fusion})
        tete = classe.build([lmk, lmk, lmk], cam)
        iris = utils_v2.HeadModel.build([lmk], cam).observe(lmk)["ang"]
        o = tete.observe(np.vstack([lmk, g]))
        attendu = geo.angles_tete(g, o["R"])
        assert o["ang"][1] == pytest.approx(attendu[1])
        assert o["ang"][0] == pytest.approx(attendu[0] if fusion == "modele" else iris[0])
        assert tete.observe(np.vstack([lmk, [np.nan] * 3])) is None   # pas de regard : image inutilisable


def test_calibration_regard_courte():
    cal = CalibrationRegard()
    kinds = [k for _, k in cal.steps]
    assert kinds.count("fix") == 9 and kinds.count("head") == 3
    assert cal.min_points == 7 and not cal.plisse
    assert len({t for t, k in cal.steps if k == "fix"}) == 9
    assert CalibrationRegard(head_phase=False).steps[-1][1] == "fix"


def test_lire_choix():
    assert lire_choix("eth-xgaze-r18") == ("eth-xgaze-r18", "modele")
    assert lire_choix("gazetr:hybride") == ("gazetr", "hybride")


def test_tracker_modele_regard_dans_les_landmarks(faux_tracker):
    faux_tracker("v2").close()   # applique les remplacements de la fixture (caméra, MediaPipe)
    est = EstimateurFactice(lambda v: [0.1, 0.0, -1.0], nom="factice")
    tr = GazeTrackerModele(est, fusion="hybride")
    try:
        assert tr.VERSION_CALIBRATION == "regard-factice-hybride"
        assert isinstance(tr.nouvelle_calibration(), CalibrationRegard)
        tr.cam = utils_v2.Camera(640, 480)
        lmk = visage_synthetique(tr.cam)
        for _ in range(29):     # pas encore de modèle de tête provisoire : pas d'estimation
            out = tr.completer_landmarks(lmk, np.zeros((480, 640, 3), np.uint8))
            assert out.shape == (479, 3) and np.isnan(out[-1]).all()
        out = tr.completer_landmarks(lmk, np.zeros((480, 640, 3), np.uint8))
        assert np.allclose(out[-1], np.array([0.1, 0, -1]) / math.hypot(0.1, 1)) and est.appels == 1
        tr.step()               # une image sans visage : rien ne casse
    finally:
        tr.close()
    with pytest.raises(ValueError, match="fusion"):
        GazeTrackerModele(est, fusion="moyenne")


def test_calibration_regard_sauvegardee_a_part(faux_tracker, tmp_path):
    faux_tracker("v2").close()
    tr = GazeTrackerModele(EstimateurFactice(lambda v: [0, 0, -1], nom="factice"))
    cam = utils_v2.Camera(640, 480)
    tr.cam = cam
    lmk = visage_synthetique(cam)
    tr.head = tr.classe_tete.build([lmk] * 3, cam)
    p = np.zeros(utils_v2.N_PARAMS)
    p[[0, 4]] = 1
    tr.model = tr.base_model = utils_v2.GeoGazeModel(p, 0.0)
    f = tmp_path / "cal.npz"
    tr._save_now(f)
    tr.close()
    autre = GazeTrackerModele(EstimateurFactice(lambda v: [0, 0, -1], nom="factice"))
    autre.load_calibration(f)
    assert isinstance(autre.head, TeteRegard) and autre.calibrated
    autre.close()
    v2 = faux_tracker("v2")
    with pytest.raises(utils_v2.ErreurCalibration, match="autre version"):
        v2.load_calibration(f)    # une calibration de modèle n'est pas une calibration v2
    v2.close()


def test_option_modele_et_fichier_de_calibration():
    from eyetracker import main
    assert main.option_modele(["--modele", "gazetr", "a.yaml"]) == ("gazetr", ["a.yaml"])
    assert main.option_modele(["--modele=gazetr:hybride", "--v2"]) == ("gazetr:hybride", ["--v2"])
    assert main.option_modele(["a.yaml"]) == (None, ["a.yaml"])
    av = SimpleNamespace(sauvegarder_calibration=True)
    assert main.fichier_calibration(av, True, "gazetr:hybride").name == "calibration_regard_gazetr_hybride.npz"
    assert main.fichier_calibration(av, True).name == "calibration_v2.npz"
    assert main.fichier_calibration(SimpleNamespace(sauvegarder_calibration=False), True, "gazetr") is None


def test_creer_tracker_modele(faux_tracker, monkeypatch):
    from eyetracker import config, main
    from eyetracker.chemins import DOSSIER_CONFIG
    from eyetracker.regard import estimateurs
    faux_tracker("v2").close()
    av = config.charger(config.chercher(DOSSIER_CONFIG)).avance
    with pytest.raises(ErreurModele, match="inconnu"):
        main.creer_tracker(av, False, None, "pas-un-modele")
    with pytest.raises(ErreurModele, match="Fusion inconnue"):
        main.creer_tracker(av, False, None, "gazetr:moyenne")
    monkeypatch.setattr(estimateurs, "creer_estimateur", lambda nom, *a, **k: EstimateurFactice(lambda v: None, nom))
    tr = main.creer_tracker(av, False, None, "gazetr:hybride")
    try:
        assert isinstance(tr, GazeTrackerModele) and tr.fusion == "hybride" and tr.plisser == 0
    finally:
        tr.close()


def test_banc_modele_absent_message_clair(monkeypatch, capsys):
    """eyetracker-banc --modele avec des poids absents : message clair et sortie propre."""
    from eyetracker.banc import app
    from eyetracker.regard import estimateurs

    def absent(nom, *a, **k):
        raise ErreurModele(f"Poids du modèle « {nom} » absents. Les préparer avec :\n  eyetracker-regard preparer {nom}")
    monkeypatch.setattr(estimateurs, "creer_estimateur", absent)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setattr(app, "_creer_tracker", lambda args, cfg, h=None: absent(args.modele))
    with pytest.raises(SystemExit) as e:
        app.main(["--modele", "eth-xgaze-r18", "--fenetre", "--sans-ouvrir"])
    assert e.value.code == 1
    assert "eyetracker-regard preparer eth-xgaze-r18" in capsys.readouterr().out


def test_calibration_regard_ajuste_sur_le_regard_du_modele():
    """Fin de calibration (Calibration3D.fit) avec le regard du modèle dans les landmarks : le modèle de
    tête est un TeteRegard et l'ajustement court retrouve les cibles."""
    cam = utils_v2.Camera(640, 480)
    cal = CalibrationRegard()
    rng = np.random.default_rng(2)
    for idx, (cible, kind) in enumerate(cal.steps):
        for k in range(16):
            lmk = visage_synthetique(cam, yaw=rng.normal(0, 0.01), graine=0)
            g = geo.vecteur(-(cible[1] - 0.5) * 0.3 + 0.2, -(cible[0] - 0.5) * 0.5)
            cal.samples.append((np.vstack([lmk, g]), 0.0, cible, idx, kind))
            cal.aps.append(0.3)
    head, model, train, cv, head_err, bouge = cal.fit(cam)
    assert isinstance(head, TeteRegard)
    assert np.all(train < 0.02) and np.all(cv < 0.05)


# --- Fusion « fusion » : v2 + modèle, une image sur N -----------------------------------------------
def _echantillons_fusion(cal, cam, une_sur=1, graine=3):
    """Échantillons de calibration : l'iris bouge avec la cible (v2) et le réseau suit la cible
    (modèle) ; le réseau ne donne une estimation qu'une image sur `une_sur`."""
    rng = np.random.default_rng(graine)
    k = 0
    for idx, (cible, kind) in enumerate(cal.steps):
        for _ in range(18):
            lmk = visage_synthetique(cam, yaw=rng.normal(0, 0.01), graine=0)
            d = (np.asarray(cible) - 0.5) * [10.0, 7.0] + rng.normal(0, 0.05, 2)
            lmk[[468, 473], :2] += d                 # iris déplacés : la v2 voit la cible
            g = geo.vecteur(-(cible[1] - 0.5) * 0.3 + 0.2 + rng.normal(0, 0.003),
                            -(cible[0] - 0.5) * 0.5 + rng.normal(0, 0.003))
            if k % une_sur:
                g = np.full(3, np.nan)
            k += 1
            cal.samples.append((np.vstack([lmk, g]), 0.0, cible, idx, kind))
            cal.aps.append(0.3)


def test_tete_fusion_garde_l_iris_et_ajoute_le_reseau():
    from eyetracker.regard.tracker import TeteRegard as T
    cam = utils_v2.Camera(640, 480)
    lmk = visage_synthetique(cam)
    classe = type("T", (T,), {"fusion": "fusion"})
    tete = classe.build([lmk] * 3, cam)
    g = geo.vecteur(math.radians(-5), math.radians(8))
    o = tete.observe(np.vstack([lmk, g]))
    iris = utils_v2.HeadModel.observe(tete, lmk)["ang"]
    assert o["ang"].shape == (4,)
    assert o["ang"][:2] == pytest.approx(iris) and o["ang"][2:] == pytest.approx(geo.angles_tete(g, o["R"]))
    o = tete.observe(np.vstack([lmk, [np.nan] * 3]))     # image sans réseau : la v2 reste exploitable
    assert o is not None and np.isnan(o["ang"][2:]).all() and np.isfinite(o["ang"][:2]).all()


@pytest.mark.parametrize("une_sur", [1, 3])
def test_calibration_fusion_deux_sources_et_ecarts_types(une_sur):
    from eyetracker.regard.tracker import CalibrationFusion, ModeleFusion
    cam = utils_v2.Camera(640, 480)
    cal = CalibrationFusion(classe_tete=type("T", (TeteRegard,), {"fusion": "fusion"}))
    _echantillons_fusion(cal, cam, une_sur)
    head, model, train, cv, head_err, bouge = cal.fit(cam)
    assert isinstance(model, ModeleFusion)
    assert np.all(train < 0.03) and np.all(cv < 0.06)
    for s in ("v2", "modele"):
        assert model.sys[s].shape == (2,) and np.all(np.isfinite(model.sys[s])) and np.all(model.sys[s] > 0)
        assert np.all(np.isfinite(model.bruit[s]))
    # les sources séparément, et la fusion statique sur un lot où le réseau manque parfois
    lmk = [s[0] for s in cal.samples[:6]]
    obs = utils_v2.stack_obs([head.observe(l) for l in lmk], [0.0] * 6, [0.3] * 6)
    p_v2, p_m = model.sources(obs)
    assert np.isfinite(p_v2).all()
    assert np.isfinite(p_m).any() and (une_sur == 1) == np.isfinite(p_m).all()
    assert np.isfinite(model.predict(obs)).all()


def test_tracker_fusion_une_image_sur_n_filtre_et_sauvegarde(faux_tracker, tmp_path):
    from eyetracker.regard.tracker import CalibrationFusion, ModeleFusion
    faux_tracker("v2").close()
    est = EstimateurFactice(lambda v: [0.1, 0.0, -1.0], nom="factice")
    tr = GazeTrackerModele(est, fusion="fusion", une_image_sur=3)
    try:
        assert tr.VERSION_CALIBRATION == "regard-factice-fusion"
        assert isinstance(tr.nouvelle_calibration(), CalibrationFusion)
        tr.cam = utils_v2.Camera(640, 480)
        lmk = visage_synthetique(tr.cam)
        img = np.zeros((480, 640, 3), np.uint8)
        tr.head = tr.classe_tete.build([lmk] * 3, tr.cam)
        lignes = [tr.completer_landmarks(lmk, img)[-1] for _ in range(9)]
        assert est.appels == 3 and [bool(np.isfinite(l).all()) for l in lignes] == [True, False, False] * 3
        # calibration de fusion installée à la main, puis regard image par image
        cal = CalibrationFusion(classe_tete=tr.classe_tete)
        _echantillons_fusion(cal, tr.cam)
        head, model, *_ = cal.fit(tr.cam)
        tr.head, tr.model, tr.base_model = head, model, model
        sorties = []
        for k in range(6):
            ligne = np.full(3, np.nan) if k % 3 else cal.samples[0][0][-1]
            o = head.observe(np.vstack([cal.samples[0][0][:-1], ligne]))
            sorties.append(tr.predire(o, 0.0, k / 30))
        assert all(np.isfinite(s).all() for s in sorties)
        t, p_v2, p_m, poids = tr.sources_regard
        assert p_v2 is not None and p_m is None and poids is not None and np.all((0 <= poids) & (poids <= 1))
        # recalibration au clic : le modèle reste une fusion, les deux sources corrigées
        o = head.observe(cal.samples[0][0])
        tr.recal_points.append((utils_v2.stack_obs([o] * 5, [0.0] * 5, [0.3] * 5), np.array([0.6, 0.5]), 1.0))
        tr._refit_recal()
        assert isinstance(tr.model, ModeleFusion) and tr.model is not tr.base_model
        assert not np.allclose(tr.model.modele.p, model.modele.p)
        # sauvegarde et relecture
        f = tmp_path / "cal.npz"
        tr._save_now(f)
    finally:
        tr.close()
    autre = GazeTrackerModele(EstimateurFactice(lambda v: [0, 0, -1], nom="factice"), fusion="fusion")
    autre.load_calibration(f)
    assert isinstance(autre.model, ModeleFusion)
    assert autre.model.sys["v2"] == pytest.approx(model.sys["v2"])
    assert autre.model.modele.p == pytest.approx(model.modele.p)
    autre.close()
    seul = GazeTrackerModele(EstimateurFactice(lambda v: [0, 0, -1], nom="factice"), fusion="modele")
    with pytest.raises(utils_v2.ErreurCalibration):
        seul.load_calibration(f)          # autre version : regard-factice-modele
    seul.close()


def test_creer_tracker_fusion_et_reglage_a_chaud(faux_tracker, monkeypatch):
    from eyetracker import config, main
    from eyetracker.chemins import DOSSIER_CONFIG
    from eyetracker.regard import estimateurs
    faux_tracker("v2").close()
    cfg = config.charger(config.chercher(DOSSIER_CONFIG))
    av = cfg.avance
    assert av.modele_une_image_sur == 1
    monkeypatch.setattr(estimateurs, "creer_estimateur", lambda nom, *a, **k: EstimateurFactice(lambda v: None, nom))
    tr = main.creer_tracker(av, False, None, "gazetr:fusion")
    try:
        assert tr.fusion == "fusion" and tr.une_image_sur == 1
        main.appliquer_au_tracker(tr, SimpleNamespace(**{**vars(av), "modele_une_image_sur": 4}))
        assert tr.une_image_sur == 4
    finally:
        tr.close()


def test_modele_seul_une_image_sur_n_garde_la_derniere_estimation(faux_tracker):
    faux_tracker("v2").close()
    vals = iter(range(1, 100))
    est = EstimateurFactice(lambda v: [0.01 * next(vals), 0.0, -1.0], nom="factice")
    tr = GazeTrackerModele(est, fusion="modele", une_image_sur=3)
    try:
        tr.cam = utils_v2.Camera(640, 480)
        lmk = visage_synthetique(tr.cam)
        tr.head = tr.classe_tete.build([lmk] * 3, tr.cam)
        img = np.zeros((480, 640, 3), np.uint8)
        lignes = np.array([tr.completer_landmarks(lmk, img)[-1] for _ in range(6)])
        assert est.appels == 2 and np.isfinite(lignes).all()
        assert np.allclose(lignes[0], lignes[1]) and np.allclose(lignes[0], lignes[2])
        assert not np.allclose(lignes[2], lignes[3]) and np.allclose(lignes[3], lignes[5])
    finally:
        tr.close()
