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
