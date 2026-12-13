"""Tracker v1 sans caméra, horloge simulée : recalibration continue (offset + gain par axe, a priori,
oubli exponentiel, fenêtre glissante), recentrage, reset, et step() avec un modèle installé (tête trop
tournée, gel après clignement, calibration menée de bout en bout par step())."""
import random
from types import SimpleNamespace

import pytest

pytest.importorskip("mediapipe")
import numpy as np  # noqa: E402

from eyetracker import utils  # noqa: E402
from eyetracker.utils import BLINK_HOLD_S, MAX_PITCH_DEG, MAX_YAW_DEG, RECAL_WINDOW_S  # noqa: E402

DT = 0.04


def vider_commandes(tracker):
    while not tracker._cmds.empty():
        tracker._cmds.get_nowait()()


class ModeleIdentite:
    """Faux GazeModel : le regard prédit vaut (fx, fy) + 0,5."""
    lam = 0.01

    def predict(self, feats):
        f = np.atleast_2d(feats)
        return f[:, :2] + 0.5


@pytest.fixture
def horloge(monkeypatch):
    """time.monotonic() de utils remplacé par une horloge que le test avance lui-même."""
    h = SimpleNamespace(t=1000.0)
    monkeypatch.setattr(utils, "time", SimpleNamespace(monotonic=lambda: h.t))
    return h


@pytest.fixture
def tracker(faux_tracker, horloge):
    t = faux_tracker("v1")
    t.cap.image = np.full((48, 64, 3), 128, np.uint8)  # petite image : step() plus rapide
    yield t
    t.close()


@pytest.fixture
def visage(monkeypatch):
    """Le détecteur voit un visage ; extract_features renvoie ce que donne `source()` (features, blink)."""
    etat = SimpleNamespace(source=None)
    points = [SimpleNamespace(x=0.4 + 0.2 * (i % 2), y=0.4 + 0.2 * (i // 2 % 2), z=0.0) for i in range(478)]
    monkeypatch.setattr(utils, "extract_features", lambda result, w, h: etat.source())

    def preparer(tracker, source):
        tracker.landmarker.detect_for_video = lambda image, ts: SimpleNamespace(
            face_landmarks=[points], face_blendshapes=[], facial_transformation_matrixes=[])
        etat.source = source
    return preparer


def feats(fx=0.0, fy=0.0, yaw=0.0, pitch=0.0):
    return np.array([fx, fy, fy, 0.0, 0.3, yaw, pitch, 0.5, 0.5, 0.12])


def avancer(tracker, horloge, n=1):
    for _ in range(n):
        horloge.t += DT
        tracker.step()


# --- recalibration : maths -------------------------------------------------------------------------
def remplir_recent(t, regards, t0=0.0, n=10):
    """Ajoute n images par regard brut (avant recalibration) ; retourne l'instant de fin de chaque groupe."""
    fins = []
    for k, r in enumerate(regards):
        for i in range(n):
            t._recent.append((t0 + k + i * 0.04, np.asarray(r, dtype=float)))
        fins.append(t0 + k + (n - 1) * 0.04)
    return fins


def test_recal_retrouve_offset_et_gain(tracker):
    tracker.model = ModeleIdentite()
    bruts = np.linspace(0.1, 0.9, 10)
    fins = remplir_recent(tracker, [(b, b) for b in bruts])
    for b, fin in zip(bruts, fins):                   # vérité : cible = brut + 0,05 + 0,1 (brut - 0,5)
        tracker.add_calibration_point((b + 0.05 + 0.1 * (b - 0.5),) * 2, t=fin)
    vider_commandes(tracker)
    offset, gain = tracker.recal_corr[0]
    assert offset == pytest.approx(0.05, abs=0.005)   # légèrement ramené vers 0 par l'a priori
    assert 0.06 < gain < 0.1
    np.testing.assert_allclose(tracker.recal_corr[0], tracker.recal_corr[1])
    corrige = tracker._apply_recal(np.array([0.2, 0.8]))
    vrai = np.array([0.2, 0.8]) + 0.05 + 0.1 * (np.array([0.2, 0.8]) - 0.5)
    assert np.abs(corrige - vrai).max() < 0.01


def test_recal_a_priori_limite_un_point_isole(tracker):
    tracker.model = ModeleIdentite()
    fin, = remplir_recent(tracker, [(0.5, 0.5)])
    tracker.add_calibration_point((0.9, 0.5), t=fin)  # un clic très loin du regard
    vider_commandes(tracker)
    assert 0 < tracker.recal_corr[0, 0] < 0.4         # tiré vers la cible, sans la rejoindre
    assert tracker.recal_corr[1, 0] == pytest.approx(0.0, abs=1e-12)
    assert tracker.recal_corr[0, 1] == pytest.approx(0.0, abs=1e-9)   # pas de gain avec un seul point au centre


def test_recal_points_recents_comptent_plus(tracker):
    tracker.model = ModeleIdentite()
    fins = remplir_recent(tracker, [(0.5, 0.5)] * 6)
    for k, fin in enumerate(fins):                    # 3 clics à droite, puis 3 à gauche
        tracker.add_calibration_point((0.6 if k < 3 else 0.4, 0.5), t=fin)
    vider_commandes(tracker)
    assert tracker.recal_corr[0, 0] < 0


def test_recal_fenetre_glissante(faux_tracker, horloge):
    t = faux_tracker("v1", recal_max_points=3)
    t.model = ModeleIdentite()
    fins = remplir_recent(t, [(0.5, 0.5)] * 5)
    for k, fin in enumerate(fins):
        t.add_calibration_point((0.7 if k < 2 else 0.5, 0.5), t=fin)
    vider_commandes(t)
    assert len(t.recal_points) == 3                   # les 2 clics à droite sont sortis de la fenêtre
    assert t.recal_corr[0, 0] == pytest.approx(0.0, abs=1e-12)
    t.close()


def test_recal_images_prises_dans_la_fenetre_avant_le_clic(tracker):
    tracker.model = ModeleIdentite()
    for i in range(50):                               # 2 s d'images : x = 0,2 puis 0,6 à partir de 1 s
        tracker._recent.append((i * 0.04, np.array([0.2 if i * 0.04 < 1.0 else 0.6, 0.5])))
    tracker.add_calibration_point((0.6, 0.5), t=1.9)
    vider_commandes(tracker)
    images, cible, poids = tracker.recal_points[-1]
    assert len(images) == round(RECAL_WINDOW_S / 0.04) + 1
    assert np.all(images[:, 0] == 0.6) and poids == 1.0


def test_recal_cible_corrigee_du_recentrage(tracker):
    tracker.model = ModeleIdentite()
    tracker.offset = np.array([0.1, -0.05])
    fin, = remplir_recent(tracker, [(0.5, 0.5)])
    tracker.add_calibration_point((0.6, 0.45), t=fin)
    vider_commandes(tracker)
    np.testing.assert_allclose(tracker.recal_points[-1][1], (0.5, 0.5))
    assert np.abs(tracker.recal_corr[:, 0]).max() < 1e-12   # le regard affiché était déjà juste


@pytest.mark.parametrize("cas", ["non calibre", "en calibration", "trop peu d'images", "hors fenetre"])
def test_recal_point_ignore(tracker, cas):
    tracker.model = None if cas == "non calibre" else ModeleIdentite()
    tracker.cal = utils.Calibration() if cas == "en calibration" else None
    remplir_recent(tracker, [(0.5, 0.5)], n=2 if cas == "trop peu d'images" else 10)
    tracker.add_calibration_point((0.6, 0.5), t=100.0 if cas == "hors fenetre" else 0.4)
    vider_commandes(tracker)
    assert len(tracker.recal_points) == 0 and np.all(tracker.recal_corr == 0)


def test_refit_sans_point_remet_a_zero(tracker):
    tracker.recal_corr[:] = 0.3
    tracker._refit_recal()
    assert np.all(tracker.recal_corr == 0)


# --- step() avec un modèle ---------------------------------------------------------------------------
def test_step_applique_la_recalibration_et_le_recentrage(tracker, horloge, visage):
    tracker.model = ModeleIdentite()
    tracker.recal_corr = np.array([[0.05, 0.0], [-0.02, 0.0]])
    visage(tracker, lambda: (feats(0.1, -0.1), 0.0))
    avancer(tracker, horloge, 5)
    assert tracker.gaze == pytest.approx((0.65, 0.38))
    t_cap, donnee = tracker._recent[-1]
    assert donnee == pytest.approx((0.6, 0.4))        # gardé AVANT recalibration (pour _refit_recal)
    assert tracker.raw_hist[-1] == pytest.approx((0.65, 0.38))
    assert t_cap == pytest.approx(horloge.t - DT)

    tracker.recenter()                                # le regard actuel devient le centre
    avancer(tracker, horloge, 3)
    np.testing.assert_allclose(tracker.offset, (-0.15, 0.12))
    assert tracker.gaze == pytest.approx((0.5, 0.5))
    assert tracker.raw_hist[-1] == pytest.approx((0.65, 0.38))   # historique sans le décalage


def test_recentrage_sans_historique_ou_en_calibration(tracker):
    tracker.recenter()
    vider_commandes(tracker)
    assert np.all(tracker.offset == 0)
    tracker.raw_hist.append(np.array([0.2, 0.2]))
    tracker.cal = utils.Calibration()
    tracker.recenter()
    vider_commandes(tracker)
    assert np.all(tracker.offset == 0)


@pytest.mark.parametrize("yaw, pitch", [(MAX_YAW_DEG + 1, 0), (0, -(MAX_PITCH_DEG + 1))])
def test_step_tete_trop_tournee_ignoree(tracker, horloge, visage, yaw, pitch):
    tracker.model = ModeleIdentite()
    sequence = iter([feats()] * 4 + [feats(0.3, 0.0, yaw, pitch)] * 3 + [feats()] * 4)
    visage(tracker, lambda: (next(sequence), 0.0))
    xs = []
    for _ in range(11):
        avancer(tracker, horloge)
        xs.append(tracker.gaze[0])
    assert max(xs) == pytest.approx(0.5)              # les images de profil ne sortent jamais
    assert tracker.head_pose[0] == 0.0


def test_step_gel_apres_clignement(tracker, horloge, visage):
    sequence = iter([(feats(), 0.0)] * 3 + [(feats(), 0.9)] + [(feats(0.1), 0.0)] * 8)
    visage(tracker, lambda: next(sequence))
    sorties = []
    for _ in range(12):
        avancer(tracker, horloge)
        sorties.append(tracker.usable)
    gel = int(np.ceil(BLINK_HOLD_S / DT))
    # l'image du clignement et celles du gel ne sortent pas ; la 1re après doit être confirmée
    assert sorties[3:4 + gel] == [False] * (1 + gel)
    assert sorties[-1] and tracker.gaze[0] == pytest.approx(0.8)


def test_gaze_fresh(tracker, horloge, visage):
    visage(tracker, lambda: (feats(), 0.0))
    assert not tracker.gaze_fresh(1.0)
    avancer(tracker, horloge, 3)
    assert tracker.gaze_fresh(0.1)
    horloge.t += 0.5
    assert not tracker.gaze_fresh(0.1) and tracker.gaze_fresh(1.0)


def test_step_annotation_sans_erreur(faux_tracker, horloge, visage):
    t = faux_tracker("v1", annotate=True)
    visage(t, lambda: (feats(), 0.0))
    t.step()
    assert t.frame.shape == (480, 640, 3) and t.frame.max() > 128   # texte et points dessinés
    t.landmarker.detect_for_video = lambda image, ts: SimpleNamespace(
        face_landmarks=[], face_blendshapes=[], facial_transformation_matrixes=[])
    t.step()
    assert t.frame[:, :, 2].max() == 255                # « Pas de visage » en rouge
    t.close()


def test_step_camera_muette(tracker):
    tracker.cap.read = lambda: (False, None)
    assert tracker.step() is False


# --- fin de calibration / reset ----------------------------------------------------------------------
def test_calibration_echouee_garde_la_calibration_precedente(tracker):
    ancien = ModeleIdentite()
    tracker.model = ancien
    tracker.cal = SimpleNamespace(fit=lambda: None, update=lambda now, f: None, done=True)
    tracker.step()                                    # step() voit la calibration terminée
    assert tracker.model is ancien and not tracker.calibrating
    assert tracker.calibration_a_refaire and "échouée" in tracker.message_calibration


def test_calibration_reussie_efface_recalibration_et_recentrage(tracker):
    tracker.model = ModeleIdentite()
    tracker.recal_corr[:] = 0.2
    tracker.recal_points.append((np.zeros((3, 2)), np.zeros(2), 1.0))
    tracker.offset = np.array([0.1, 0.1])
    tracker.raw_hist.append(np.zeros(2))
    rng = np.random.default_rng(0)
    model = utils.GazeModel(0.01).fit(rng.normal(size=(100, 10)), rng.random((100, 2)))
    tracker.cal = SimpleNamespace(fit=lambda: (model, np.full(2, 0.02), np.full(2, 0.03), np.array([2.0, 2.0])),
                                  distance=lambda: 50.0, skipped=1)
    tracker._finish_calibration()
    assert tracker.model is model
    assert np.all(tracker.recal_corr == 0) and len(tracker.recal_points) == 0 and len(tracker._recent) == 0
    assert np.all(tracker.offset == 0) and len(tracker.raw_hist) == 0
    assert tracker.last_valid is None and tracker.t_capture is None


def test_reset_oublie_tout(tracker):
    tracker.model = ModeleIdentite()
    tracker.recal_corr[:] = 0.2
    tracker.offset = np.array([0.1, 0.1])
    tracker.raw_hist.append(np.zeros(2))
    tracker.reset()
    vider_commandes(tracker)
    assert not tracker.calibrated and np.all(tracker.recal_corr == 0) and np.all(tracker.offset == 0)
    assert len(tracker.raw_hist) == 0 and tracker.status.startswith("NON CALIBRE")


def test_calibration_complete_par_step(tracker, horloge, visage, monkeypatch):
    """C -> 16 cibles parcourues par step() -> modèle installé et juste, regard suivi ensuite."""
    monkeypatch.setattr(random, "shuffle", lambda x: None)
    rng = np.random.default_rng(0)
    regard = SimpleNamespace(cible=(0.5, 0.5))

    def source():
        cible = tracker.cal.target if tracker.cal is not None else regard.cible
        yaw, pitch = rng.normal(0, 2.0, 2)
        return feats((cible[0] - 0.5) / 3 + 0.004 * yaw, (cible[1] - 0.5) / 6 + 0.003 * pitch, yaw, pitch), 0.0
    visage(tracker, source)
    tracker.start_calibration()
    for _ in range(3000):
        avancer(tracker, horloge)
        if not tracker.calibrating:
            break
    assert tracker.calibrated, tracker.status
    assert not tracker.calibration_a_refaire and tracker.status.startswith("CALIBRE")
    assert np.all(tracker.erreur_calibration < 0.02)
    regard.cible = (0.2, 0.7)
    avancer(tracker, horloge, 30)
    assert tracker.gaze == pytest.approx((0.2, 0.7), abs=0.03)
