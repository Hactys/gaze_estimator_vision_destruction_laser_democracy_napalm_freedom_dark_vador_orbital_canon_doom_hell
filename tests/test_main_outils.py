"""Fonctions utilitaires de main : tracker souris, choix et création du tracker, sauvegarde de la
calibration, réglages appliqués à chaud, message de fin de calibration."""
import sys
from collections import deque
from types import ModuleType, SimpleNamespace

import pytest

pygame = pytest.importorskip("pygame")
from eyetracker import config, main  # noqa: E402
from eyetracker.chemins import DOSSIER_CALIBRATION  # noqa: E402


def avance(**kw):
    """Réglages « avance » par défaut (objet comme cfg.avance), modifiables."""
    return SimpleNamespace(**{**config.DEFAUTS["avance"], **kw})


# --- TrackerSouris ---------------------------------------------------------------------------
def test_tracker_souris_regard_normalise(monkeypatch):
    t = main.TrackerSouris()
    assert t.gaze == (0.5, 0.5)
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: (200, 150))
    t.maj(800, 600)
    assert t.gaze == (0.25, 0.25)


def test_tracker_souris_interface_de_tracker(monkeypatch):
    t = main.TrackerSouris()
    assert t.start() is t
    assert t.calibrated and t.alive and not t.calibrating
    assert t.calibration_state() is None
    for methode in (t.start_calibration, t.cancel_calibration, t.recenter, t.reset, t.close):
        assert methode() is None
    monkeypatch.setattr(pygame.mouse, "get_focused", lambda: False)
    assert not t.gaze_fresh(0.5)              # souris hors de la fenêtre : regard perdu
    assert not hasattr(t, "add_calibration_point")   # pas de recalibration au clic en mode souris


# --- message de fin de calibration -----------------------------------------------------------
class Rendu:
    def message(self, texte, duree=None):
        self.dernier = (texte, duree)


def test_message_calibration_annulee():
    rendu = Rendu()
    main.message_fin_calibration(rendu, SimpleNamespace(calibrated=False))
    assert rendu.dernier == ("Calibration annulée", None)


def test_message_calibration_du_tracker_sans_conseil():
    rendu = Rendu()
    tracker = SimpleNamespace(calibrated=True, message_calibration="Erreur moyenne : 42 px",
                              calibration_a_refaire=False)
    main.message_fin_calibration(rendu, tracker)
    assert rendu.dernier == ("Erreur moyenne : 42 px", None)


def test_message_vide_du_tracker_remplace_par_le_message_par_defaut():
    rendu = Rendu()
    main.message_fin_calibration(rendu, SimpleNamespace(calibrated=True, message_calibration=""))
    assert rendu.dernier == ("Calibration terminée", None)


# --- sauvegarde de la calibration ------------------------------------------------------------
def test_fichier_calibration_par_version():
    assert main.fichier_calibration(avance(), False) == DOSSIER_CALIBRATION / "calibration_v1.npz"
    assert main.fichier_calibration(avance(), True) == DOSSIER_CALIBRATION / "calibration_v2.npz"
    assert main.fichier_calibration(avance(sauvegarder_calibration=False), True) is None


class TrackerCalib:
    def __init__(self, erreur=None):
        self.erreur, self.charge = erreur, None

    def load_calibration(self, fichier):
        if self.erreur:
            raise self.erreur
        self.charge = fichier


def test_charger_calibration_sans_fichier(tmp_path):
    t = TrackerCalib()
    assert main.charger_calibration(t, None) is None
    assert main.charger_calibration(t, tmp_path / "absent.npz") is None
    assert main.charger_calibration(main.TrackerSouris(), tmp_path) is None   # pas de load_calibration
    assert t.charge is None


def test_charger_calibration_reussie(tmp_path):
    fichier = tmp_path / "calibration_v1.npz"
    fichier.write_bytes(b"x")
    t = TrackerCalib()
    assert main.charger_calibration(t, fichier) == "Calibration rechargée"
    assert t.charge == fichier


def test_charger_calibration_illisible_renvoie_le_message(tmp_path, capsys):
    fichier = tmp_path / "calibration_v1.npz"
    fichier.write_bytes(b"x")
    t = TrackerCalib(ValueError("calibration faite avec une autre caméra"))
    assert main.charger_calibration(t, fichier) == "calibration faite avec une autre caméra"
    assert "[CALIBRATION]" in capsys.readouterr().out


# --- création du tracker (import tardif de utils / utils_v2) ---------------------------------
@pytest.fixture
def faux_modules(monkeypatch):
    """Remplace eyetracker.utils / utils_v2 (MediaPipe) par des modules qui notent les arguments."""
    crees = []
    for nom in ("utils", "utils_v2"):
        module = ModuleType(f"eyetracker.{nom}")

        class GazeTracker:
            version = nom

            def __init__(self, **kw):
                self.kw = kw
                crees.append(self)
        module.GazeTracker = GazeTracker
        monkeypatch.setitem(sys.modules, f"eyetracker.{nom}", module)
    return crees


@pytest.mark.parametrize("v2, version", [(False, "utils"), (True, "utils_v2")])
def test_creer_tracker_choisit_la_version(faux_modules, v2, version):
    t = main.creer_tracker(avance(), v2)
    assert t.version == version


def test_creer_tracker_transmet_les_reglages(faux_modules, tmp_path):
    av = avance(camera=2, resolution_camera=[1280.0, 720.0], seuil_clignement=0.4, filtre_stabilite=0.3,
                filtre_reactivite=5.0, afficher_camera=True, recalibration_poids=2.0,
                recalibration_oubli=0.5, recalibration_points_max=12.0, recalibration_fenetre=0.7,
                exposition_camera=150, gain_camera=80, cadence_fixe=False, iris_ellipse=True)
    t = main.creer_tracker(av, False, tmp_path / "c.npz")
    assert t.kw == dict(cam_index=2, resolution=(1280, 720), blink_threshold=0.4, min_cutoff=0.3, beta=5.0,
                        annotate=True, recal_weight=2.0, recal_decay=0.5, recal_max_points=12,
                        recal_window_s=0.7, calibration_file=tmp_path / "c.npz", exposure=150, gain=80, cadence_fixe=False,
                        iris_ellipse=True,
                        recal_mise_en_place_s=60.0, recal_mise_en_place_facteur=2.0,
                        controle_calibration=True, min_cutoff_y=None)
    assert all(isinstance(v, int) for v in t.kw["resolution"])
    assert isinstance(t.kw["recal_max_points"], int)


def test_creer_tracker_transmet_la_mise_en_place_et_la_coupure_verticale(faux_modules):
    av = avance(recalibration_mise_en_place=30.0, recalibration_mise_en_place_facteur=3.0,
                controle_calibration=False, filtre_stabilite_vertical=0.2)
    v1 = main.creer_tracker(av, False)
    assert v1.kw["min_cutoff_y"] == 0.2
    v2 = main.creer_tracker(av, True)
    assert "min_cutoff_y" not in v2.kw            # le v2 la reçoit par appliquer_au_tracker
    for t in (v1, v2):
        assert (t.kw["recal_mise_en_place_s"], t.kw["recal_mise_en_place_facteur"],
                t.kw["controle_calibration"]) == (30.0, 3.0, False)


def test_tracker_souris_interface_diag():
    t = main.TrackerSouris()
    assert t.diag is None and t.controle_calibration is None and t.echantillons_calibration() is None


# --- réglages appliqués à chaud --------------------------------------------------------------
def tracker_complet():
    return SimpleNamespace(calibration_file=None, blink_threshold=0.0,
                           filters=[SimpleNamespace(min_cutoff=0, beta=0) for _ in range(2)],
                           recal_weight=0, recal_decay=0, recal_window_s=0,
                           recal_points=deque([1, 2, 3, 4, 5], maxlen=20))


def test_appliquer_au_tracker(tmp_path):
    t = tracker_complet()
    av = avance(seuil_clignement=0.7, filtre_stabilite=0.2, filtre_reactivite=8.0, recalibration_poids=3.0,
                recalibration_oubli=0.6, recalibration_fenetre=1.5)
    main.appliquer_au_tracker(t, av, tmp_path / "c.npz")
    assert t.calibration_file == tmp_path / "c.npz"
    assert t.blink_threshold == 0.7
    assert all((f.min_cutoff, f.beta) == (0.2, 8.0) for f in t.filters)
    assert (t.recal_weight, t.recal_decay, t.recal_window_s) == (3.0, 0.6, 1.5)
    assert t.recal_points.maxlen == 20


def test_appliquer_au_tracker_coupure_verticale():
    t = tracker_complet()
    main.appliquer_au_tracker(t, avance(filtre_stabilite=0.6, filtre_stabilite_vertical=0.15))
    assert [f.min_cutoff for f in t.filters] == [0.6, 0.15]
    main.appliquer_au_tracker(t, avance(filtre_stabilite=0.6, filtre_stabilite_vertical=0.0))
    assert [f.min_cutoff for f in t.filters] == [0.6, 0.6]


def test_appliquer_au_tracker_mise_en_place():
    t = tracker_complet()
    t.recal_mise_en_place_s, t.recal_mise_en_place_facteur = 0.0, 1.0
    main.appliquer_au_tracker(t, avance(recalibration_mise_en_place=20.0, recalibration_mise_en_place_facteur=4.0))
    assert (t.recal_mise_en_place_s, t.recal_mise_en_place_facteur) == (20.0, 4.0)


def test_appliquer_au_tracker_reduit_la_fenetre_des_clics():
    t = tracker_complet()
    main.appliquer_au_tracker(t, avance(recalibration_points_max=3.0))
    assert t.recal_points.maxlen == 3
    assert list(t.recal_points) == [3, 4, 5]          # les clics les plus récents sont gardés


def test_appliquer_au_tracker_garde_les_clics_si_la_fenetre_ne_change_pas():
    t = tracker_complet()
    points = t.recal_points
    main.appliquer_au_tracker(t, avance(recalibration_points_max=20))
    assert t.recal_points is points


def test_appliquer_au_tracker_souris_ne_plante_pas():
    t = main.TrackerSouris()
    main.appliquer_au_tracker(t, avance(), None)
    assert not hasattr(t, "calibration_file")


def test_appliquer_au_tracker_ne_change_pas_iris_ellipse(tmp_path):
    t = tracker_complet()
    t.iris_ellipse = False
    main.appliquer_au_tracker(t, avance(iris_ellipse=True), tmp_path / "c.npz")
    assert t.iris_ellipse is False       # pas à chaud : il change les mesures, donc la calibration
