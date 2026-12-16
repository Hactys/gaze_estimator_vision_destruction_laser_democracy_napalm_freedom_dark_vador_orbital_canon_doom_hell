from types import SimpleNamespace

import pytest

pytest.importorskip("mediapipe")
import numpy as np  # noqa: E402

from eyetracker import utils, utils_v2  # noqa: E402
from eyetracker.utils import ErreurCalibration, GazeModel, ecrire_calibration, lire_calibration  # noqa: E402


def vider_commandes(tracker):
    """Exécute les commandes en attente, comme le ferait le thread du tracker."""
    while not tracker._cmds.empty():
        tracker._cmds.get_nowait()()


def modele_v1():
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(200, len(utils.FEATURE_NAMES)))
    return GazeModel(0.01).fit(feats, rng.random((200, 2))), feats


def test_ecrire_lire(tmp_path):
    chemin = tmp_path / "sous" / "cal.npz"            # le dossier est créé
    ecrire_calibration(chemin, "v1", 0, (640, 480), a=np.arange(3))
    d = lire_calibration(chemin, "v1", 0, [640, 480])
    assert d["a"].tolist() == [0, 1, 2]
    assert not (tmp_path / "sous" / "cal.npz.part").exists()


@pytest.mark.parametrize("version, camera, resolution, message", [
    ("v2", 0, (640, 480), "autre version"),
    ("v1", 1, (640, 480), "autre caméra"),
    ("v1", 0, (1280, 720), "autre caméra"),
])
def test_fichier_incompatible(tmp_path, version, camera, resolution, message):
    chemin = tmp_path / "cal.npz"
    ecrire_calibration(chemin, "v1", 0, (640, 480))
    with pytest.raises(ErreurCalibration, match=message):
        lire_calibration(chemin, version, camera, resolution)


def test_format_inconnu_et_fichier_corrompu(tmp_path):
    chemin = tmp_path / "cal.npz"
    np.savez(chemin, format=99, version="v1", camera=0, resolution=[640, 480])
    with pytest.raises(ErreurCalibration, match="autre version"):
        lire_calibration(chemin, "v1", 0, (640, 480))
    chemin.write_bytes(b"pas un fichier npz")
    with pytest.raises(ErreurCalibration, match="illisible"):
        lire_calibration(chemin, "v1", 0, (640, 480))
    with pytest.raises(ErreurCalibration):
        lire_calibration(tmp_path / "absent.npz", "v1", 0, (640, 480))


def test_modele_v1_identique_apres_rechargement(tmp_path):
    model, feats = modele_v1()
    ecrire_calibration(tmp_path / "c.npz", "v1", 0, (640, 480), **model.parametres())
    relu = GazeModel.depuis_parametres(lire_calibration(tmp_path / "c.npz", "v1", 0, (640, 480)))
    assert relu.lam == model.lam
    np.testing.assert_allclose(relu.predict(feats), model.predict(feats))


def test_modele_v1_autre_nombre_de_features(tmp_path):
    model, _ = modele_v1()
    p = model.parametres()
    p["w"] = p["w"][:-1]
    ecrire_calibration(tmp_path / "c.npz", "v1", 0, (640, 480), **p)
    with pytest.raises(ErreurCalibration, match="autre version"):
        GazeModel.depuis_parametres(lire_calibration(tmp_path / "c.npz", "v1", 0, (640, 480)))


def test_tracker_v1_sauvegarde_recharge_et_reset(faux_tracker, tmp_path):
    fichier = tmp_path / "calibration_v1.npz"
    t = faux_tracker("v1", calibration_file=fichier)
    t.model, feats = modele_v1()
    t._save_calibration()                             # appelé après une calibration réussie
    assert fichier.exists()

    t2 = faux_tracker("v1", calibration_file=fichier)
    t2.load_calibration(fichier)                      # thread pas lancé : appliqué tout de suite
    assert t2.calibrated and "rechargee" in t2.status
    np.testing.assert_allclose(t2.model.predict(feats), t.model.predict(feats))

    t2.reset()                                        # R : oublie la calibration ET le fichier
    vider_commandes(t2)
    assert not t2.calibrated and not fichier.exists()
    t2.reset()                                        # fichier déjà absent : pas d'erreur
    vider_commandes(t2)


def test_tracker_v1_autre_camera_reste_non_calibre(faux_tracker, tmp_path):
    fichier = tmp_path / "c.npz"
    t = faux_tracker("v1", calibration_file=fichier)
    t.model, _ = modele_v1()
    t._save_calibration()
    t2 = faux_tracker("v1", cam_index=2)
    with pytest.raises(ErreurCalibration, match="autre caméra"):
        t2.load_calibration(fichier)
    assert not t2.calibrated


def test_tracker_v2_sauvegarde_et_recharge(faux_tracker, tmp_path):
    fichier = tmp_path / "calibration_v2.npz"
    t = faux_tracker("v2", calibration_file=fichier)
    rng = np.random.default_rng(1)
    t.cam = utils_v2.Camera(640, 480)
    t.head = utils_v2.HeadModel(rng.normal(size=(len(utils_v2.RIGID_IDX), 3)), rng.normal(size=(2, 3)), t.cam)
    t.model = t.base_model = utils_v2.GeoGazeModel(rng.normal(size=utils_v2.N_PARAMS) * 0.01)
    t.save_calibration(fichier)
    vider_commandes(t)

    t2 = faux_tracker("v2")
    t2.load_calibration(fichier)
    assert t2.calibrated and t2.cam.w == 640
    np.testing.assert_allclose(t2.model.p, t.model.p)
    np.testing.assert_allclose(t2.head.pts, t.head.pts)
    assert t2.cam.f == pytest.approx(t.cam.f)
    with pytest.raises(ErreurCalibration, match="autre version"):
        faux_tracker("v1").load_calibration(fichier)  # fichier v2 donné au tracker v1


def test_main_charger_calibration(tmp_path):
    pytest.importorskip("pygame")
    from eyetracker import main

    class Tracker:
        def __init__(self, erreur=None):
            self.erreur, self.charge = erreur, None

        def load_calibration(self, path):
            if self.erreur:
                raise ErreurCalibration(self.erreur)
            self.charge = path

    fichier = tmp_path / "c.npz"
    assert main.charger_calibration(Tracker(), None) is None          # réglage désactivé
    assert main.charger_calibration(Tracker(), fichier) is None       # rien de sauvegardé
    assert main.charger_calibration(main.TrackerSouris(), fichier) is None
    fichier.write_bytes(b"x")
    t = Tracker()
    assert main.charger_calibration(t, fichier) == "Calibration rechargée" and t.charge == fichier
    assert main.charger_calibration(Tracker("Calibration illisible : ignorée"), fichier) == \
        "Calibration illisible : ignorée"


def test_main_fichier_calibration():
    pytest.importorskip("pygame")
    from eyetracker import main
    av = SimpleNamespace(sauvegarder_calibration=True)
    assert main.fichier_calibration(av, False).name == "calibration_v1.npz"
    assert main.fichier_calibration(av, True).name == "calibration_v2.npz"
    assert main.fichier_calibration(SimpleNamespace(sauvegarder_calibration=False), True) is None


def test_reglage_sauvegarder_calibration(tmp_path):
    from eyetracker import config
    assert config.charger(str(tmp_path / "absent.yaml")).avance.sauvegarder_calibration is True
    chemin = tmp_path / "config.yaml"
    chemin.write_text("avance:\n  sauvegarder_calibration: non\n")
    assert config.charger(str(chemin)).avance.sauvegarder_calibration is False


# --- cas limites de la sauvegarde ------------------------------------------------------------------
def test_entete_incomplet_autre_version(tmp_path):
    chemin = tmp_path / "cal.npz"
    np.savez(chemin, format=1, version="v1", resolution=[640, 480])   # pas de "camera"
    with pytest.raises(ErreurCalibration, match="autre version"):
        lire_calibration(chemin, "v1", 0, (640, 480))


@pytest.mark.xfail(strict=True, reason="bug: un fichier à l'en-tête valide mais sans un tableau du modèle "
                   "lève KeyError (pas ErreurCalibration) : main.charger_calibration ne l'attrape pas "
                   "et l'application plante au lancement")
def test_v1_fichier_sans_tableau_du_modele(faux_tracker, tmp_path):
    model, _ = modele_v1()
    p = model.parametres()
    del p["sd"]
    ecrire_calibration(tmp_path / "c.npz", "v1", 0, (640, 480), **p)
    with pytest.raises(ErreurCalibration):
        faux_tracker("v1").load_calibration(tmp_path / "c.npz")


@pytest.mark.xfail(strict=True, reason="bug: même cas pour la v2 (d['pts'] -> KeyError au lieu "
                   "d'ErreurCalibration)")
def test_v2_fichier_sans_tableau_du_modele(faux_tracker, tmp_path):
    ecrire_calibration(tmp_path / "c.npz", "v2", 0, (640, 480), eyes=np.zeros((2, 3)), f_ratio=0.9,
                       params=np.zeros(utils_v2.N_PARAMS))
    with pytest.raises(ErreurCalibration):
        faux_tracker("v2").load_calibration(tmp_path / "c.npz")


@pytest.mark.parametrize("cle, valeur", [
    ("pts", np.zeros((10, 3))),
    ("eyes", np.zeros(3)),
    ("params", np.zeros(utils_v2.N_PARAMS - 1)),
    ("f_ratio", np.ones(2)),
])
def test_v2_fichier_de_forme_inattendue(faux_tracker, tmp_path, cle, valeur):
    tableaux = {"pts": np.zeros((len(utils_v2.RIGID_IDX), 3)), "eyes": np.zeros((2, 3)), "f_ratio": 0.9,
                "params": np.zeros(utils_v2.N_PARAMS)}
    tableaux[cle] = valeur
    ecrire_calibration(tmp_path / "c.npz", "v2", 0, (640, 480), **tableaux)
    t = faux_tracker("v2")
    with pytest.raises(ErreurCalibration, match="autre version"):
        t.load_calibration(tmp_path / "c.npz")
    assert not t.calibrated


def test_rien_a_sauvegarder_sans_calibration(faux_tracker, tmp_path):
    fichier = tmp_path / "c.npz"
    t1 = faux_tracker("v1", calibration_file=fichier)
    t1._save_calibration()
    t2 = faux_tracker("v2")
    t2.save_calibration(fichier)
    vider_commandes(t2)
    assert not fichier.exists()


def test_sauvegarde_impossible_sans_exception(faux_tracker, tmp_path, capsys):
    (tmp_path / "fichier").write_text("x")
    impossible = tmp_path / "fichier" / "c.npz"       # le « dossier » est un fichier
    t = faux_tracker("v1", calibration_file=impossible)
    t.model, _ = modele_v1()
    t._save_calibration()
    assert "sauvegarde impossible" in capsys.readouterr().out


def test_supprimer_calibration(tmp_path, capsys):
    utils.supprimer_calibration(None)                 # pas de fichier configuré
    dossier = tmp_path / "dossier"
    dossier.mkdir()
    utils.supprimer_calibration(dossier)              # impossible à effacer : message, pas d'exception
    assert "impossible d'effacer" in capsys.readouterr().out and dossier.exists()


def test_chargement_pendant_que_le_thread_tourne(faux_tracker, tmp_path):
    fichier = tmp_path / "c.npz"
    t = faux_tracker("v1", calibration_file=fichier)
    t.model, _ = modele_v1()
    t._save_calibration()
    t2 = faux_tracker("v1")
    t2._thread = SimpleNamespace(join=lambda timeout: None)   # thread du tracker « lancé »
    t2.load_calibration(fichier)
    assert not t2.calibrated                          # installé par le thread, au step() suivant
    vider_commandes(t2)
    assert t2.calibrated


def test_v2_sauvegarde_impossible_et_chargement_differe(faux_tracker, tmp_path, capsys):
    rng = np.random.default_rng(2)
    t = faux_tracker("v2")
    t.cam = utils_v2.Camera(640, 480)
    t.head = utils_v2.HeadModel(rng.normal(size=(len(utils_v2.RIGID_IDX), 3)), rng.normal(size=(2, 3)), t.cam)
    t.model = t.base_model = utils_v2.GeoGazeModel(np.zeros(utils_v2.N_PARAMS))
    (tmp_path / "fichier").write_text("x")
    t._save_now(tmp_path / "fichier" / "c.npz")       # le « dossier » est un fichier
    assert "sauvegarde impossible" in capsys.readouterr().out
    t._save_now(tmp_path / "c.npz")
    t2 = faux_tracker("v2")
    t2._thread = SimpleNamespace(join=lambda timeout: None)   # thread du tracker « lancé »
    t2.load_calibration(tmp_path / "c.npz")
    assert not t2.calibrated
    vider_commandes(t2)
    assert t2.calibrated


def test_parametres_calibration_v1_comme_le_fichier(faux_tracker, tmp_path):
    t = faux_tracker("v1", calibration_file=tmp_path / "c.npz")
    assert t.parametres_calibration() is None                     # pas encore calibré
    t.model, _ = modele_v1()
    t._save_calibration()
    p = t.parametres_calibration()
    fichier = lire_calibration(tmp_path / "c.npz", "v1", 0, (640, 480))
    assert set(p) == {"lam", "mu", "sd", "ym", "w"}
    for k in p:
        np.testing.assert_allclose(p[k], fichier[k])
    p["w"][:] = 0                                                 # une copie : le modèle n'est pas touché
    assert np.abs(t.model.w).sum() > 0


def test_parametres_calibration_v2_sans_la_recalibration(faux_tracker):
    t = faux_tracker("v2")
    assert t.parametres_calibration() is None
    rng = np.random.default_rng(2)
    t.cam = utils_v2.Camera(640, 480)
    t.head = utils_v2.HeadModel(rng.normal(size=(len(utils_v2.RIGID_IDX), 3)), rng.normal(size=(2, 3)), t.cam)
    t.base_model = utils_v2.GeoGazeModel(rng.normal(size=utils_v2.N_PARAMS) * 0.01)
    t.model = utils_v2.GeoGazeModel(t.base_model.p + 1.0)           # modèle corrigé par les clics
    p = t.parametres_calibration()
    np.testing.assert_allclose(p["params"], t.base_model.p)
    np.testing.assert_allclose(p["eyes"], t.head.eyes)
    assert p["pts"].shape == (len(utils_v2.RIGID_IDX), 3)
    assert float(p["f_ratio"]) == pytest.approx(t.cam.f / 640)
    p["params"][:] = 0
    assert np.abs(t.base_model.p).sum() > 0


def test_archiver_calibration_horodatee_sans_ecraser(tmp_path):
    from datetime import datetime
    date = datetime(2026, 12, 16, 10, 30, 5)
    a = utils.archiver_calibration(tmp_path / "h", "v2", 0, (640, 480),
                                   {"qualite": {"erreur": np.array([0.1, 0.2]), "a_refaire": np.bool_(True)}},
                                   date=date, params=np.arange(3.0))
    b = utils.archiver_calibration(tmp_path / "h", "v2", 0, (640, 480), {}, date=date, params=np.ones(3))
    assert (a.name, b.name) == ("2026-12-16_10h3005_v2.npz", "2026-12-16_10h3005_v2_2.npz")
    d = lire_calibration(a, "v2", 0, (640, 480))          # relisible comme une calibration ordinaire
    assert d["params"].tolist() == [0, 1, 2]
    infos = utils.lire_infos_archive(d)                    # tableaux numpy convertis en JSON
    assert infos == {"date": "2026-12-16 10:30:05", "qualite": {"erreur": [0.1, 0.2], "a_refaire": True}}
    assert utils.lire_infos_archive({}) == {}
