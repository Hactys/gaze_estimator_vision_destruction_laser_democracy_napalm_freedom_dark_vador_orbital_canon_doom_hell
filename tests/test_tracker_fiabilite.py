"""Trackers v1 et v2 sans caméra : clignements et t_capture dans step(), conseils en fin de
calibration, poids de la recalibration au clic, exposition de la webcam."""
from types import SimpleNamespace

import pytest

pytest.importorskip("mediapipe")
import numpy as np  # noqa: E402

from eyetracker import utils, utils_v2  # noqa: E402
from eyetracker.utils import CAL_HEAD_MIN_SD, GazeModel  # noqa: E402


def vider_commandes(tracker):
    while not tracker._cmds.empty():
        tracker._cmds.get_nowait()()


# --- step() : clignement et t_capture -----------------------------------------------------------
@pytest.fixture
def visage(monkeypatch):
    """Le détecteur voit un visage ; les features (fx, blink) de chaque image sont lues dans une liste."""
    images = []
    points = [SimpleNamespace(x=0.4 + 0.2 * (i % 2), y=0.4 + 0.2 * (i // 2 % 2), z=0.0) for i in range(478)]

    def detect(image, ts):
        return SimpleNamespace(face_landmarks=[points], face_blendshapes=[], facial_transformation_matrixes=[])

    def extract(result, w, h):
        fx, blink = images.pop(0)
        return np.array([fx, 0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.5, 0.5, 0.1]), blink

    for module in (utils, utils_v2):
        monkeypatch.setattr(module, "extract_features", extract)

    def preparer(tracker, sequence):
        tracker.landmarker.detect_for_video = detect
        images.extend(sequence)
    return preparer


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_step_une_image_de_retard_et_t_capture(faux_tracker, visage, version):
    t = faux_tracker(version)
    visage(t, [(0.0, 0.0)] * 4)
    instants = []
    for _ in range(4):
        t.step()
        instants.append(t.now)
        assert t.last_valid is None or t.last_valid == t.now
    assert t.t_capture == instants[-2]                # le regard courant vient de l'image précédente
    assert t.last_valid == instants[-1] and t.usable
    assert len(t.raw_hist) == 3                       # chaque image sort au tour suivant


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_step_jette_l_image_qui_precede_le_clignement(faux_tracker, visage, version):
    t = faux_tracker(version)
    aberrante = 0.3                                    # fallback : x = 0,5 + 3 fx -> 1,4 (hors de l'écran)
    visage(t, [(0.0, 0.0)] * 4 + [(aberrante, 0.4), (0.0, 0.9)] + [(0.0, 0.0)] * 8)
    xs = []
    for _ in range(14):
        t.step()
        xs.append(t.gaze[0])
    assert max(xs) == pytest.approx(0.5)
    assert all(abs(r[0] - 0.5) < 1e-9 for r in t.raw_hist)


def test_reset_efface_t_capture(faux_tracker, visage):
    t = faux_tracker("v1")
    visage(t, [(0.0, 0.0)] * 3)
    for _ in range(3):
        t.step()
    assert t.t_capture is not None
    t.recenter()
    vider_commandes(t)
    assert t.t_capture is None


# --- fin de calibration ----------------------------------------------------------------------------
def modele_v1():
    rng = np.random.default_rng(0)
    return GazeModel(0.01).fit(rng.normal(size=(200, len(utils.FEATURE_NAMES))), rng.random((200, 2)))


def fausse_calibration_v1(tete, cv=(0.026, 0.028)):
    model = modele_v1()
    return SimpleNamespace(fit=lambda: (model, np.array([0.02, 0.02]), np.array(cv), np.array(tete)),
                           distance=lambda: 37.4, skipped=0), model


def test_v1_tete_immobile_calibration_gardee_avec_avertissement(faux_tracker):
    t = faux_tracker("v1")
    t.cal, model = fausse_calibration_v1([0.1, 0.2])   # banc 13h07 : tête strictement fixe
    t._finish_calibration()
    assert t.model is model and t.calibrated and not t.calibrating
    assert t.calibration_a_refaire
    assert "n'a pas assez bougé" in t.message_calibration and "ATTENTION" in t.status
    assert "refus" not in t.message_calibration


def test_v1_un_seul_axe_immobile_avertit_aussi(faux_tracker):
    t = faux_tracker("v1")
    t.model = modele_v1()
    t.cal, model = fausse_calibration_v1([3.0, 0.3])   # pitch immobile
    t._finish_calibration()
    assert t.model is model and t.calibration_a_refaire


def test_v1_calibration_acceptee_erreur_en_px(faux_tracker):
    t = faux_tracker("v1")
    t.taille_ecran, t.largeur_ecran_cm = (3840, 2160), 29.4
    t.cal, model = fausse_calibration_v1([2.7, 2.6])   # banc 13h11 : cercles avec le nez
    t._finish_calibration()
    assert t.model is model and not t.calibration_a_refaire
    assert "100 px" in t.message_calibration and "°" in t.message_calibration
    assert "%" not in t.status
    assert t.distance_calibration == 37.4
    assert CAL_HEAD_MIN_SD < 2.6


def test_v1_erreur_elevee_conseille_de_recommencer(faux_tracker):
    t = faux_tracker("v1")
    t.cal, model = fausse_calibration_v1([2.7, 2.6], cv=(0.05, 0.15))
    t._finish_calibration()
    assert t.model is model and t.calibration_a_refaire and "erreur élevée" in t.message_calibration


def test_annulation(faux_tracker):
    t = faux_tracker("v1")
    t.start_calibration()
    t.cancel_calibration()
    vider_commandes(t)
    assert t.message_calibration == "Calibration annulée" and not t.calibration_a_refaire


@pytest.mark.parametrize("fix, head, attendu", [
    ((0.3, 0.4, 0.1), (4.0, 3.5, 1.2), []),                                  # consigne suivie
    ((2.7, 2.6, 0.3), (4.0, 3.5, 1.2), ["la tête a bougé pendant les points fixes"]),   # 13h18
    ((0.3, 0.4, 0.1), (0.2, 0.3, 0.1), ["gauche-droite, haut-bas, avant-arrière"]),     # 13h14
    ((0.3, 0.4, 0.1), (4.0, 3.5, 0.2), ["avant-arrière"]),
    ((0.3, 0.4, 0.1), None, []),                                             # pas de phase « tête »
])
def test_v2_defauts_mouvement(fix, head, attendu):
    defauts = utils_v2.defauts_mouvement(fix, head)
    assert len(defauts) == len(attendu)
    for d, a in zip(defauts, attendu):
        assert a in d


def test_v2_fin_de_calibration_conseille_de_recommencer(faux_tracker):
    t = faux_tracker("v2")
    t.cam = utils_v2.Camera(640, 480)
    rng = np.random.default_rng(1)
    head = utils_v2.HeadModel(rng.normal(size=(len(utils_v2.RIGID_IDX), 3)), rng.normal(size=(2, 3)), t.cam)
    model = utils_v2.GeoGazeModel(np.zeros(utils_v2.N_PARAMS))
    bouge = {"fix": np.array([0.2, 0.3, 0.1]), "head": np.array([0.3, 0.2, 0.1]), "distance": 38.9}
    err = np.array([0.02, 0.04])
    t.cal = SimpleNamespace(fit=lambda cam: (head, model, err, err, err, bouge), skipped=0)
    t._finish_calibration()
    assert t.calibrated and t.calibration_a_refaire     # calibration gardée, mais à refaire
    assert "pas assez bougé" in t.message_calibration and "ATTENTION" in t.status
    assert t.distance_calibration == 38.9


# --- recalibration au clic : poids ----------------------------------------------------------------
def test_v1_poids_du_point_de_recalibration(faux_tracker):
    def correction(poids):
        t = faux_tracker("v1")
        t.model = modele_v1()
        for k in range(10):
            t._recent.append((k * 0.04, np.array([0.4, 0.4])))
        t.add_calibration_point((0.6, 0.6), t=0.4, poids=poids)
        vider_commandes(t)
        return t
    plein, reduit, nul = correction(1.0), correction(0.3), correction(0.0)
    assert nul.recal_points.maxlen and len(nul.recal_points) == 0 and nul._cmds.empty()
    assert plein.recal_points[-1][2] == 1.0 and reduit.recal_points[-1][2] == 0.3
    # le point tire le regard vers la cible, d'autant moins que son poids est faible
    assert 0 < reduit.recal_corr[0, 0] < plein.recal_corr[0, 0]


def test_v2_poids_stocke(faux_tracker):
    t = faux_tracker("v2")
    t.base_model = t.model = utils_v2.GeoGazeModel(np.zeros(utils_v2.N_PARAMS))
    obs = {"O": np.array([0.0, 0.0, 40.0]), "R": np.eye(3), "ang": np.array([0.0, 0.0])}
    for k in range(5):
        t._recent.append((k * 0.04, obs, 0.0))
    t.add_calibration_point((0.5, 0.5), t=0.2, poids=0.4)
    vider_commandes(t)
    assert t.recal_points[-1][2] == 0.4


# --- webcam : exposition --------------------------------------------------------------------------
def test_fixer_exposition():
    import cv2

    class Cap:
        def __init__(self, backend, accepte=True):
            self.backend, self.accepte, self.reglages = backend, accepte, {}

        def getBackendName(self):
            return self.backend

        def set(self, prop, valeur):
            self.reglages[prop] = valeur
            return self.accepte

    cap = Cap("V4L2")
    assert utils.fixer_exposition(cap, 150)
    assert cap.reglages == {cv2.CAP_PROP_AUTO_EXPOSURE: 1, cv2.CAP_PROP_EXPOSURE: 150}
    cap = Cap("DSHOW")
    utils.fixer_exposition(cap, -5)
    assert cap.reglages[cv2.CAP_PROP_AUTO_EXPOSURE] == 0.25
    assert not utils.fixer_exposition(Cap("V4L2", accepte=False), 150)


# --- cycle de vie : thread de fond, caméra, modèle MediaPipe ------------------------------------------
@pytest.mark.parametrize("version", ["v1", "v2"])
def test_thread_s_arrete_quand_la_camera_ne_repond_plus(faux_tracker, version):
    t = faux_tracker(version)
    lectures = iter([True] * 3 + [False])
    lire = t.cap.read
    t.cap.read = lambda: lire() if next(lectures) else (False, None)
    with t.start() as tr:
        tr._thread.join(timeout=5)
        assert not tr._thread.is_alive()
        assert not tr.alive and tr.frame_id == 3


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_close_arrete_le_thread(faux_tracker, version):
    t = faux_tracker(version).start()
    t.close()
    assert not t._thread.is_alive() and t.alive


@pytest.mark.parametrize("module", [utils, utils_v2])
def test_horodatage_strictement_croissant(faux_tracker, monkeypatch, module):
    """MediaPipe exige des timestamps strictement croissants, même si l'horloge n'a pas avancé."""
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: 5.0))
    t = faux_tracker("v2" if module is utils_v2 else "v1")
    vus = []
    t.landmarker.detect_for_video = lambda image, ts: vus.append(ts) or SimpleNamespace(
        face_landmarks=[], face_blendshapes=[], facial_transformation_matrixes=[])
    for _ in range(3):
        t.step()
    assert vus == [0, 1, 2]
    assert not t.gaze_fresh(10.0)                     # aucune mesure : jamais « frais »


def test_ouvrir_camera(monkeypatch):
    import cv2

    class Fermee:
        def __init__(self, index):
            pass

        def isOpened(self):
            return False
    monkeypatch.setattr(cv2, "VideoCapture", Fermee)
    monkeypatch.setattr(utils, "ouvrir_picamera2", lambda *a: None)   # pas de caméra CSI non plus
    with pytest.raises(SystemExit, match="index 3"):
        utils.ouvrir_camera(3, (640, 480))


class _MuetteV4L2:
    """Ouverte par OpenCV mais ne donne aucune image : caméra CSI du Raspberry Pi 5 vue en V4L2."""
    def __init__(self, index):
        self.relachee = False

    def isOpened(self):
        return True

    def set(self, *args):
        return True

    def read(self):
        return False, None

    def release(self):
        self.relachee = True


def test_ouvrir_camera_bascule_sur_picamera2(monkeypatch):
    import cv2
    ouvertes = []
    monkeypatch.setattr(cv2, "VideoCapture", lambda i: ouvertes.append(_MuetteV4L2(i)) or ouvertes[-1])
    appels = []
    monkeypatch.setattr(utils, "ouvrir_picamera2",
                        lambda index, res, expo: appels.append((index, tuple(res), expo)) or "picam")
    assert utils.ouvrir_camera(0, (640, 480), 150) == "picam"
    assert appels == [(0, (640, 480), 150)]
    assert ouvertes[0].relachee                       # la capture V4L2 inutile est libérée


def test_ouvrir_camera_muette_sans_picamera2(monkeypatch):
    import cv2
    monkeypatch.setattr(cv2, "VideoCapture", _MuetteV4L2)
    monkeypatch.setattr(utils, "ouvrir_picamera2", lambda *a: None)
    with pytest.raises(SystemExit, match="aucune image"):
        utils.ouvrir_camera(0, (640, 480))


class _FauxPicamera2:
    def __init__(self, num):
        self.num, self.controles, self.demarree, self.fermee = num, {}, False, False

    def create_video_configuration(self, main, **kw):
        return {"main": main, **kw}

    def configure(self, conf):
        self.conf = conf

    def set_controls(self, controles):
        self.controles.update(controles)

    def start(self):
        self.demarree = True

    def capture_array(self, nom="main"):
        import numpy as np
        w, h = self.conf["main"]["size"]
        return np.zeros((h, w, 3), np.uint8)

    def close(self):
        self.fermee = True


def test_camera_picamera2_imite_videocapture():
    import cv2
    cam = utils.CameraPicamera2(_FauxPicamera2(0), (320, 240))
    assert cam.isOpened() and cam.getBackendName() == "PICAMERA2"
    assert cam.picam.demarree and cam.picam.conf["main"]["format"] == "RGB888"   # BGR pour OpenCV
    ok, image = cam.read()
    assert ok and image.shape == (240, 320, 3)
    assert (cam.get(cv2.CAP_PROP_FRAME_WIDTH), cam.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (320, 240)
    assert cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)        # sans effet, mais accepté
    cam.release()
    assert cam.picam.fermee and not cam.isOpened()
    assert cam.read() == (False, None)


def test_camera_picamera2_exposition():
    import cv2
    cam = utils.CameraPicamera2(_FauxPicamera2(0), (640, 480))
    assert utils.fixer_exposition(cam, 150)           # 150 = 15 ms en 1/10 000 s
    assert cam.picam.controles == {"AeEnable": False, "ExposureTime": 15000}


def test_exposition_demandee_au_lancement(faux_tracker, capsys):
    t = faux_tracker("v1", exposure=150)              # la fausse caméra n'a pas getBackendName
    assert "exposition fixee a 150" in capsys.readouterr().out
    t.close()


def test_ensure_model_telecharge_une_seule_fois(monkeypatch, tmp_path):
    chemin = tmp_path / "modeles" / "face_landmarker.task"
    monkeypatch.setattr(utils, "MODEL_PATH", str(chemin))
    appels = []

    def telecharger(url, dest):
        appels.append(url)
        with open(dest, "wb") as f:
            f.write(b"modele")
    monkeypatch.setattr(utils.urllib.request, "urlretrieve", telecharger)
    utils.ensure_model()
    utils.ensure_model()
    assert appels == [utils.MODEL_URL] and chemin.read_bytes() == b"modele"
    assert not (tmp_path / "modeles" / "face_landmarker.task.part").exists()


# --- archivage de chaque calibration (calibration/historique/) -------------------------------------
def test_v1_chaque_calibration_reussie_est_archivee(faux_tracker, tmp_path):
    from eyetracker import qualif
    t = faux_tracker("v1", historique=tmp_path)
    t.taille_ecran, t.largeur_ecran_cm = (3840, 2160), 29.4
    for _ in range(2):                                  # deux calibrations : deux fichiers, aucun écrasé
        t.cal, model = fausse_calibration_v1([2.7, 2.6])
        t._finish_calibration()
    fichiers = sorted(tmp_path.glob("*_v1*.npz"))
    assert len(fichiers) == 2
    d = utils.lire_calibration(fichiers[-1], "v1", 0, (640, 480))   # relisible comme une calibration
    np.testing.assert_allclose(GazeModel.depuis_parametres(d).w, model.w)
    f = qualif.lire_npz(fichiers[-1])
    assert f["tracker"] == "v1" and not f["a_refaire"] and f["statut"] == t.status
    assert f["quantites"]["erreur y (fraction de fenêtre)"] == pytest.approx(0.028)
    assert f["quantites"]["distance à la caméra (cm)"] == 37.4
    assert f["quantites"]["tête fixe : σ pitch (°)"] == 2.6


def test_archive_decrit_camera_ecran_systeme_et_reglages(faux_tracker, tmp_path):
    t = faux_tracker("v1", historique=tmp_path, exposure=150, blink_threshold=0.4)
    t.taille_ecran, t.largeur_ecran_cm = (1600, 900), 25.0
    t.contexte = {"origine": "banc", "distance_cm": 60.0,
                  "ecran": {"bureau_px": [3840, 2160], "plein_ecran": False, "largeur_ecran_cm": 60.0}}
    t.step()                                            # une image : résolution réelle connue
    t.cal, _ = fausse_calibration_v1([2.7, 2.6])
    t._finish_calibration()
    fichier, = tmp_path.glob("*.npz")
    with np.load(fichier) as d:
        infos = utils.lire_infos_archive(d)
    assert infos["origine"] == "banc" and infos["distance_mesuree_cm"] == 60.0
    assert infos["camera"]["index"] == 0 and infos["camera"]["exposition"] == 150
    assert infos["camera"]["resolution_demandee"] == [640, 480] and infos["camera"]["resolution_image"] == [640, 480]
    assert "pilote" in infos["camera"] and "nom" in infos["camera"]
    assert infos["ecran"] == {"fenetre_px": [1600, 900], "largeur_cm": 25.0, "bureau_px": [3840, 2160],
                              "plein_ecran": False, "largeur_ecran_cm": 60.0}
    assert infos["systeme"]["python"] and "machine" in infos["systeme"]
    assert infos["reglages"]["seuil_clignement"] == 0.4 and infos["reglages"]["filtre_stabilite"] is not None
    assert infos["qualite"]["distance_cm"] == 37.4 and infos["qualite"]["a_refaire"] is False


def test_pas_d_archive_sans_historique_ni_apres_un_echec(faux_tracker, tmp_path):
    t = faux_tracker("v1")                              # historique=None (défaut, tests) : rien d'écrit
    t.cal, _ = fausse_calibration_v1([2.7, 2.6])
    t._finish_calibration()
    t = faux_tracker("v1", historique=tmp_path)
    t.cal = SimpleNamespace(fit=lambda: None, skipped=0)
    t._finish_calibration()
    assert list(tmp_path.iterdir()) == []


def test_archivage_impossible_signale_sans_interrompre(faux_tracker, tmp_path, capsys):
    (tmp_path / "fichier").write_text("")
    t = faux_tracker("v1", historique=tmp_path / "fichier")   # un fichier à la place du dossier
    t.cal, model = fausse_calibration_v1([2.7, 2.6])
    t._finish_calibration()
    assert t.model is model and "archivage impossible" in capsys.readouterr().out


def test_v2_calibration_archivee_avec_sa_qualite(faux_tracker, tmp_path):
    from eyetracker import qualif
    t = faux_tracker("v2", historique=tmp_path)
    t.cam = utils_v2.Camera(640, 480)
    rng = np.random.default_rng(1)
    head = utils_v2.HeadModel(rng.normal(size=(len(utils_v2.RIGID_IDX), 3)), rng.normal(size=(2, 3)), t.cam)
    model = utils_v2.GeoGazeModel(rng.normal(size=utils_v2.N_PARAMS) * 0.01)
    bouge = {"fix": np.array([0.2, 0.3, 0.1]), "head": np.array([0.3, 0.2, 0.1]), "distance": 38.9}
    t.cal = SimpleNamespace(fit=lambda cam: (head, model, np.array([0.02, 0.04]), np.array([0.01, 0.03]),
                                             None, bouge), skipped=1)
    t._finish_calibration()
    fichier, = tmp_path.glob("*_v2.npz")
    f = qualif.lire_npz(fichier)
    np.testing.assert_allclose(f["modele"]["params"], model.p)
    assert f["a_refaire"]                                # la tête n'a pas assez bougé
    q = f["quantites"]
    assert q["erreur x (fraction de fenêtre)"] == 0.01 and q["distance à la caméra (cm)"] == 38.9   # erreur validée
    assert q["tête en mouvement : σ distance (cm)"] == pytest.approx(0.1) and q["cibles ignorées"] == 1
    assert "erreur tête en mouvement x (fraction de fenêtre)" not in q            # None : omis
    assert f["contexte"]["reglages"]["champ_camera_suppose_deg"] == utils_v2.CAM_HFOV_DEG
    assert f["contexte"]["reglages"]["phase_tete"] is True
