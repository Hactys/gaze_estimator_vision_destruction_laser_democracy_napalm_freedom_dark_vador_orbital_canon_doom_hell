"""Banc de mesure, vidéo : enregistrement des images brutes de la caméra (file bornée, jamais bloquante,
horodatages), formats, place disque, relecture comme une caméra, et branchement sur les trackers v1 / v2
(caméra factice, sans matériel)."""
import time

import cv2
import numpy as np
import pytest

from eyetracker.banc import video


def image(k, w=64, h=48):
    """Image synthétique reconnaissable : dégradé + carré qui se déplace avec k."""
    im = np.zeros((h, w, 3), np.uint8)
    im[..., 0] = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
    im[..., 1] = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    x = (4 * k) % (w - 10)
    im[10:20, x:x + 10, 2] = 255
    return im


def enregistrer(dossier, n, format="mjpg", **kw):
    e = video.Enregistreur(dossier, format, fps=30, **kw)
    for k in range(n):
        e.ajouter(100.0 + k / 30, image(k))
    return e, e.arreter()


def relire(chemin, maxi=200):
    cap = video.LECTEUR_VIDEO(str(chemin))   # pas cv2.VideoCapture, remplacé par faux_tracker
    out = []
    while len(out) < maxi:
        ok, im = cap.read()
        if not ok:
            return out
        out.append(im)
    return out


# --- enregistrement ------------------------------------------------------------------------------
def test_mjpg_images_et_horodatages(tmp_path):
    _, meta = enregistrer(tmp_path, 20)
    assert meta["images"] == 20 and meta["perdues"] == 0 and meta["lues"] == 20
    assert meta["format"] == "mjpg" and meta["fourcc"] == "MJPG" and meta["resolution"] == [64, 48]
    assert meta["cadence_mesuree"] == pytest.approx(30.0) and meta["octets"] > 0 and meta["erreur"] is None
    images = relire(tmp_path / video.FICHIER_VIDEO)
    assert len(images) == 20
    assert all(cv2.PSNR(a, image(k)) > 30 for k, a in enumerate(images))       # quasi sans perte
    temps = video.lire_temps(tmp_path / video.FICHIER_TEMPS)
    assert [t[0] for t in temps] == list(range(20)) and [t[1] for t in temps] == list(range(20))
    assert temps[5][2] == pytest.approx(100.0 + 5 / 30, abs=1e-6)


def test_sans_perte_restitue_les_images_exactement(tmp_path):
    _, meta = enregistrer(tmp_path, 10, "sans-perte")
    if meta["format"] != "sans-perte":
        pytest.skip("encodeur HuffYUV absent de cet OpenCV")
    images = relire(tmp_path / video.FICHIER_VIDEO)
    assert len(images) == 10 and all(np.array_equal(a, image(k)) for k, a in enumerate(images))


def test_format_inconnu_refuse(tmp_path):
    with pytest.raises(ValueError, match="sans-perte"):
        video.Enregistreur(tmp_path, "h265")


def test_format_indisponible_retombe_sur_mjpg(tmp_path, monkeypatch):
    monkeypatch.setitem(video.FORMATS, "sans-perte", dict(video.FORMATS["sans-perte"], fourcc="ZZZZ"))
    _, meta = enregistrer(tmp_path, 5, "sans-perte")
    assert meta["format"] == "mjpg" and meta["images"] == 5


def test_file_pleine_compte_les_images_perdues_sans_bloquer(tmp_path, monkeypatch):
    """Écriture lente (le thread d'écriture est bloqué) : ajouter() ne doit jamais attendre."""
    import threading
    feu = threading.Event()
    vrai = video.Enregistreur._ouvrir

    def ouvrir_lent(self, im):
        feu.wait(5)
        return vrai(self, im)
    monkeypatch.setattr(video.Enregistreur, "_ouvrir", ouvrir_lent)
    e = video.Enregistreur(tmp_path, fps=30, taille_file=3)
    t0 = time.perf_counter()
    for k in range(50):
        e.ajouter(float(k), image(k))
    assert time.perf_counter() - t0 < 0.5
    feu.set()
    meta = e.arreter()
    assert meta["lues"] == 50 and meta["images"] + meta["perdues"] == 50
    assert meta["perdues"] >= 46 and meta["perdues_file_pleine"] == meta["perdues"]
    # images numérotées sans trou dans la vidéo ; le rang de lecture garde les trous des images perdues
    temps = video.lire_temps(tmp_path / video.FICHIER_TEMPS)
    assert [t[0] for t in temps] == list(range(meta["images"]))
    lectures = [t[1] for t in temps]
    assert lectures[0] == 0 and lectures == sorted(set(lectures)) and lectures[-1] < 50


def test_image_de_taille_differente_ignoree(tmp_path):
    e = video.Enregistreur(tmp_path, fps=30)
    e.ajouter(0.0, image(0))
    e.ajouter(0.1, image(1, w=32, h=24))
    e.ajouter(0.2, image(2))
    meta = e.arreter()
    assert meta["images"] == 2 and meta["perdues"] == 1


def test_disque_presque_plein_arrete_l_ecriture(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "espace_libre", lambda d: video.ESPACE_MINI - 1)
    _, meta = enregistrer(tmp_path, 5)
    assert meta["arret_espace_disque"] and meta["images"] == 0 and meta["perdues"] == 5
    assert "espace disque" in meta["erreur"]


def test_avertissement_espace(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "espace_libre", lambda d: video.ESPACE_MINI + 100 * 2**20)
    assert video.avertissement_espace(tmp_path, 50 * 2**20) is None
    msg = video.avertissement_espace(tmp_path, 300 * 2**20)
    assert "100 Mo disponibles" in msg and "300 Mo" in msg


def test_espace_libre_dossier_pas_encore_cree(tmp_path):
    assert video.espace_libre(tmp_path / "a" / "b") > 0


def test_octets_par_minute():
    mjpg = video.octets_par_minute(640, 480, 30)
    assert 100 * 2**20 < mjpg < 300 * 2**20
    assert video.octets_par_minute(640, 480, 30, "sans-perte") > 4 * mjpg


# --- branchement sur la caméra d'un tracker --------------------------------------------------------
class CameraFactice:
    def __init__(self, n=None):
        self.k, self.n, self.relachee = 0, n, False

    def read(self):
        if self.n is not None and self.k >= self.n:
            return False, None
        self.k += 1
        return True, image(self.k)

    def get(self, prop):
        return {cv2.CAP_PROP_FRAME_WIDTH: 64, cv2.CAP_PROP_FRAME_HEIGHT: 48, cv2.CAP_PROP_FPS: 25}.get(prop, 0)

    def set(self, prop, v):
        return True

    def isOpened(self):
        return True

    def getBackendName(self):
        return "FACTICE"

    def release(self):
        self.relachee = True


def test_camera_enregistree_transmet_tout(tmp_path):
    cam = CameraFactice(n=3)
    e = video.Enregistreur(tmp_path, fps=25)
    c = video.CameraEnregistree(cam, e)
    assert c.getBackendName() == "FACTICE" and c.get(cv2.CAP_PROP_FPS) == 25 and c.set(0, 1)
    t0 = time.monotonic()
    lus = [c.read()[0] for _ in range(4)]
    assert lus == [True, True, True, False]
    c.release()
    assert cam.relachee
    meta = e.arreter()
    assert meta["images"] == 3
    t = [x[2] for x in video.lire_temps(tmp_path / video.FICHIER_TEMPS)]
    assert t0 <= t[0] <= t[-1] <= time.monotonic()       # même horloge que mesures.csv


def test_demarrer_sans_camera_ne_fait_rien(tmp_path):
    from eyetracker.banc import simulation
    assert video.demarrer(simulation.TrackerSimule(), tmp_path / "p") == (None, None)
    assert not (tmp_path / "p").exists()


def test_demarrer_metadonnees_camera(tmp_path, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(video, "espace_libre", lambda d: 0)
    tr = SimpleNamespace(cap=CameraFactice(), cam_index=2, resolution=(64, 48))
    e, avert = video.demarrer(tr, tmp_path / "p", duree_s=60)
    assert isinstance(tr.cap, video.CameraEnregistree) and "Espace disque faible" in avert
    meta = e.arreter()
    assert meta["camera"] == {"index": 2, "backend": "FACTICE"} and meta["cadence_nominale"] == 25.0


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_tracker_reel_enregistre_les_images_brutes_avant_le_miroir(faux_tracker, tmp_path, version):
    tr = faux_tracker(version)
    tr.cap.image = np.zeros((480, 640, 3), np.uint8)
    tr.cap.image[:, :100] = 255                                 # bande blanche à gauche
    e, _ = video.demarrer(tr, tmp_path)
    for _ in range(5):
        assert tr.step()
    tr.close()
    meta = e.arreter()
    assert meta["images"] == 5 and meta["resolution"] == [640, 480] and meta["perdues"] == 0
    (premiere, *_) = relire(tmp_path / video.FICHIER_VIDEO)
    assert premiere[:, :90].mean() > 200 and premiere[:, -90:].mean() < 50   # pas retournée
    assert tr.frame[:, -90:].mean() > 200                                    # le tracker, lui, a le miroir


# --- relecture -----------------------------------------------------------------------------------
def test_camera_video_relit_images_et_horodatages(tmp_path):
    enregistrer(tmp_path, 6)
    cam = video.CameraVideo(tmp_path / video.FICHIER_VIDEO)
    assert cam.isOpened() and cam.getBackendName() == "VIDEO"
    assert cam.get(cv2.CAP_PROP_FRAME_WIDTH) == 64 and cam.get(cv2.CAP_PROP_FRAME_HEIGHT) == 48
    assert cam.set(cv2.CAP_PROP_EXPOSURE, 100) is False
    vus = []
    while True:
        ok, im = cam.read()
        if not ok:
            break
        vus.append((cam.index, cam.lecture, cam.t_image))
    assert [v[0] for v in vus] == list(range(6)) and vus[2][2] == pytest.approx(100.0 + 2 / 30)
    cam.release()
    assert not cam.isOpened() and cam.read() == (False, None)


def test_camera_video_sans_horodatages_et_absente(tmp_path):
    enregistrer(tmp_path, 2)
    (tmp_path / video.FICHIER_TEMPS).unlink()
    cam = video.CameraVideo(tmp_path / video.FICHIER_VIDEO)
    assert cam.read()[0] and cam.t_image is None
    with pytest.raises(FileNotFoundError):
        video.CameraVideo(tmp_path / "absente.avi")


def test_camera_video_temps_reel(tmp_path):
    e = video.Enregistreur(tmp_path, fps=10)
    for k in range(3):
        e.ajouter(50.0 + 0.1 * k, image(k))
    e.arreter()
    cam = video.CameraVideo(tmp_path / video.FICHIER_VIDEO, temps_reel=True)
    t0 = time.monotonic()
    while cam.read()[0]:
        pass
    assert time.monotonic() - t0 >= 0.19


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_tracker_tourne_sur_une_video(faux_tracker, tmp_path, version):
    enregistrer(tmp_path, 4)
    tr = video.brancher(faux_tracker(version), video.CameraVideo(tmp_path / video.FICHIER_VIDEO))
    assert [tr.step() for _ in range(5)] == [True] * 4 + [False]      # fin de vidéo = caméra arrêtée
    assert tr.frame.shape == (48, 64, 3)
    tr.close()


# --- passation complète (ligne de commande) ---------------------------------------------------------
@pytest.fixture
def passation_courte(monkeypatch, faux_tracker):
    """Passation en accéléré, fenêtre factice, avec un vrai GazeTracker v1 sur caméra factice (sans
    visage) ; nommé « souris » pour sauter la calibration."""
    pytest.importorskip("pygame")
    from eyetracker.banc import app, protocole
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(app.webbrowser, "open", lambda *a, **k: None)
    vrai = protocole.construire

    def court(w, h, disp, duree_clic, graine=None):
        fix = vrai(w, h, disp, duree_clic, graine=graine)[0]
        fix.essais = fix.essais[:2]
        for e in fix.essais:
            e.duree = 0.2
        return [fix]
    monkeypatch.setattr(protocole, "construire", court)
    monkeypatch.setattr(app, "_creer_tracker", lambda args, cfg, h=None: (faux_tracker("v1"), "souris"))

    def lancer(tmp_path, *options):
        app.main([str(tmp_path / "absent.yaml"), "--fenetre", "--auto", "--sans-figures", "--sans-ouvrir",
                  "--sortie", str(tmp_path / "res"), *options])
        (dossier,) = (tmp_path / "res").iterdir()
        return dossier
    return lancer


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_passation_enregistre_la_video_et_ses_metadonnees(passation_courte, tmp_path):
    from eyetracker.banc import analyse
    dossier = passation_courte(tmp_path)
    assert {video.FICHIER_VIDEO, video.FICHIER_TEMPS, "mesures.csv", "session.json"} <= {p.name for p in dossier.iterdir()}
    session, lignes = analyse.charger(dossier)
    v = session["video"]
    assert v["format"] == "mjpg" and v["resolution"] == [640, 480] and v["camera"]["index"] == 0
    assert v["images"] > 0 and v["images"] + v["perdues"] == v["lues"] and v["erreur"] is None
    temps = video.lire_temps(dossier / video.FICHIER_TEMPS)
    assert len(temps) == v["images"]
    # chaque mesure suit de près une image enregistrée (même horloge)
    t_images = np.array([t[2] for t in temps])
    for li in lignes:
        avant = t_images[t_images <= li["t"]]
        assert avant.size and li["t"] - avant[-1] < 0.1


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_passation_sans_video(passation_courte, tmp_path):
    from eyetracker.banc import analyse
    dossier = passation_courte(tmp_path, "--sans-video")
    assert not (dossier / video.FICHIER_VIDEO).exists() and not (dossier / video.FICHIER_TEMPS).exists()
    assert "video" not in analyse.charger(dossier)[0]
