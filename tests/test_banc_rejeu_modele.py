"""Rejeu vidéo du tracker « modèle de regard » (regard/tracker.py, --modele NOM[:fusion]) : même
tracker que la passation, et rejeu croisé v2 <-> modèle sur la même vidéo.

Monde synthétique « 3D » : chaque image encode dans des bandes de gris ce que voit le sujet (cible
regardée, pose de la tête, clignement) ; le détecteur factice en fait 478 landmarks d'un visage
rigide vu par la caméra, iris déplacés selon le regard. L'estimateur de regard est factice (le regard
est lu sur les landmarks des iris) : ni poids, ni réseau, ni torch."""
import json
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from eyetracker.banc import chronologie, rejeu
from eyetracker.regard.estimateurs import EstimateurFactice

pytest.importorskip("mediapipe")
from eyetracker import utils, utils_v2  # noqa: E402

H_IMAGE, W_IMAGE, BANDE = 120, 160, 20     # 6 bandes : visage, regard x, regard y, yaw, pitch, clignement
VISAGE = np.random.default_rng(0).normal(0, [5, 6, 2], (478, 3))
for _i, _p in {33: (-4.5, 0, 0), 133: (-1.5, 0, 0), 362: (1.5, 0, 0), 263: (4.5, 0, 0)}.items():
    VISAGE[_i] = _p
YEUX = {468: np.array([-3.0, 0.0, -0.5]), 473: np.array([3.0, 0.0, -0.5])}
COINS = [33, 133, 362, 263]


def encoder(valeurs, visage=True):
    im = np.zeros((H_IMAGE, W_IMAGE, 3), np.uint8)
    im[:BANDE] = 200 if visage else 20
    for k, v in enumerate(valeurs, 1):
        im[k * BANDE:(k + 1) * BANDE] = int(round(30 + 195 * min(max(v, 0.0), 1.0)))
    return im


def decoder(image):
    m = [float(image[k * BANDE + 3:(k + 1) * BANDE - 3, 6:-6].mean()) for k in range(H_IMAGE // BANDE)]
    return m[0] > 110, [(v - 30) / 195 for v in m[1:]]


def landmarks(gx, gy, yaw, pitch):
    """Landmarks normalisés (objets x, y, z comme MediaPipe) du visage synthétique."""
    pts = VISAGE.copy()
    for i, c in YEUX.items():
        pts[i] = c + [(gx - 0.5) * 1.5, (gy - 0.5) * 1.2, 0.0]
    rot = utils_v2.rot_y(math.radians(yaw)) @ utils_v2.rot_x(math.radians(pitch))
    pts = pts @ rot.T + [0.0, 0.0, 50.0]
    cam = utils_v2.Camera(W_IMAGE, H_IMAGE)
    u = pts[:, :2] / pts[:, 2:] * cam.f + cam.c
    z = (pts[:, 2] - 50.0) * cam.f / 50.0
    return [SimpleNamespace(x=a / W_IMAGE, y=b / H_IMAGE, z=c / W_IMAGE) for (a, b), c in zip(u, z)]


def regard_factice(visage):
    """Regard (repère caméra) lu sur les iris : décalage des iris par rapport aux coins des yeux."""
    lmk = visage.lmk
    d = lmk[[468, 473], :2].mean(axis=0) - lmk[COINS, :2].mean(axis=0)
    return [d[0] * 0.08, d[1] * 0.08, -1.0]


class CameraSynthetique3D:
    """Le sujet regarde la cible de calibration affichée (tête immobile, ou qui bouge sur les cibles
    « tête »), puis un point qui se promène. Il cligne de temps en temps."""
    tracker = None

    def __init__(self, index):
        self.n, self.rng = 0, np.random.default_rng(7)

    def isOpened(self):
        return True

    def set(self, *a):
        return True

    def get(self, prop):
        import cv2
        return {cv2.CAP_PROP_FRAME_WIDTH: W_IMAGE, cv2.CAP_PROP_FRAME_HEIGHT: H_IMAGE, cv2.CAP_PROP_FPS: 60}.get(prop, 0)

    def getBackendName(self):
        return "SYNTHETIQUE"

    def read(self):
        time.sleep(1 / 60)
        self.n += 1
        tr, n = self.tracker, self.n
        cal = getattr(tr, "cal", None) if tr is not None else None
        bruit = self.rng.normal(0, 0.003, 2)
        yaw, pitch = 0.5 + 0.02 * math.sin(n / 13), 0.5 + 0.02 * math.cos(n / 17)
        if cal is not None and tr.calibration_state() is not None:
            cx, cy = tr.calibration_state()[0]
            if getattr(cal, "kind", "fix") == "head":
                yaw, pitch = 0.5 + 0.3 * math.sin(n / 9), 0.5 + 0.25 * math.cos(n / 11)
        else:
            cx, cy = 0.5 + 0.35 * math.sin(n / 23), 0.5 + 0.3 * math.cos(n / 31)
        clignement = 0.9 if n % 53 in (0, 1, 2) else 0.05
        return True, encoder([0.5 + (cx - 0.5) * 0.6 + bruit[0], 0.5 + (cy - 0.5) * 0.6 + bruit[1],
                              yaw, pitch, clignement])

    def release(self):
        pass


@pytest.fixture
def monde_3d(monkeypatch, faux_tracker):
    import cv2

    from eyetracker.regard import estimateurs

    class Detecteur:
        def detect_for_video(self, mp_image, ts):
            visage, v = decoder(mp_image.numpy_view())
            if not visage:
                return SimpleNamespace(face_landmarks=[], face_blendshapes=[], facial_transformation_matrixes=[])
            gx, gy, yaw, pitch, blink = v[0], v[1], (v[2] - 0.5) * 20, (v[3] - 0.5) * 20, v[4]
            feats = np.array([(gx - 0.5) / 2, (gy - 0.5) / 2, 0.0, 0.0, 0.3, yaw, pitch, 0.5, 0.5, 0.12])
            return SimpleNamespace(face_landmarks=[landmarks(gx, gy, yaw, pitch)], face_blendshapes=[],
                                   facial_transformation_matrixes=[], synthese=(feats, blink))

        def close(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", CameraSynthetique3D)
    monkeypatch.setattr(utils.FaceLandmarker, "create_from_options", lambda options: Detecteur())
    for module in (utils, utils_v2):
        monkeypatch.setattr(module, "extract_features", lambda result, w, h, *a: result.synthese)
    monkeypatch.setattr(utils, "CAL_LEAD_S", 0.1)
    # v2 : grille 4 × 3 (12 cibles fixes + 3 « tête ») ; modèle : 3 × 3 + 3 « tête » -> protocoles différents
    for nom, v in dict(CAL_COLS=4, CAL_ROWS=3, CAL_SETTLE_S=0.1, CAL_COLLECT_S=0.3, CAL_MIN_SAMPLES=8,
                       CAL_HEAD_SETTLE_S=0.1, CAL_HEAD_COLLECT_S=0.5, CAL_HEAD_MIN_SAMPLES=10).items():
        monkeypatch.setattr(utils_v2, nom, v)
    monkeypatch.setattr(estimateurs, "creer_estimateur",
                        lambda nom, *a, **k: EstimateurFactice(regard_factice, nom=nom))
    return CameraSynthetique3D


@pytest.fixture
def passation_3d(monkeypatch, monde_3d):
    """Passation complète accélérée (app.main --auto), tracker v2 ou modèle (« --modele factice:… »)."""
    pytest.importorskip("pygame")
    from eyetracker.banc import app, protocole
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(app.webbrowser, "open", lambda *a, **k: None)
    vrai = protocole.construire

    def court(w, h, disp, duree_clic, graine=None):
        fix = vrai(w, h, disp, duree_clic, graine=graine)[0]
        fix.essais = fix.essais[:6]
        for e in fix.essais:
            e.duree = 0.4
        return [fix]
    monkeypatch.setattr(protocole, "construire", court)

    def creer(args, cfg, *_):
        from eyetracker.main import creer_tracker
        tr = creer_tracker(cfg.avance, True, None, args.modele)
        monde_3d.tracker = tr
        return tr, rejeu.nom_tracker("v2", args.modele)
    monkeypatch.setattr(app, "_creer_tracker", creer)

    def lancer(tmp_path, *options):
        cfg = tmp_path / "config.yaml"
        cfg.write_text("avance:\n  afficher_camera: non\n  controle_calibration: non\n  modele_une_image_sur: 2\n")
        app.main([str(cfg), "--fenetre", "--auto", "--sans-figures", "--sans-ouvrir", "--video", "sans-perte",
                  "--sortie", str(tmp_path / "res"), *options])
        (dossier,) = (tmp_path / "res").iterdir()
        monde_3d.tracker = None
        return dossier
    return lancer


def charger(dossier):
    from eyetracker.banc import analyse
    return analyse.charger(dossier)


def test_tracker_de_la_session():
    assert rejeu.tracker_de_la_session({"tracker": "v1"}) == ("v1", None)
    assert rejeu.tracker_de_la_session({"tracker": "regard-eth-xgaze-r18-fusion"}) == ("v2", "eth-xgaze-r18:fusion")
    assert rejeu.tracker_de_la_session({"tracker": "regard-gazetr-hybride"}) == ("v2", "gazetr:hybride")
    assert rejeu.tracker_de_la_session({"tracker": "regard-eth-xgaze-r18"}) == ("v2", "eth-xgaze-r18")
    assert rejeu.tracker_de_la_session({"tracker": "regard-x-y", "modele": "x-y:fusion"}) == ("v2", "x-y:fusion")
    assert rejeu.nom_tracker("v2", "eth-xgaze-r18:fusion") == "regard-eth-xgaze-r18-fusion"
    assert rejeu.nom_tracker("v1", None) == "v1"


def test_imposer_cibles_protocole_different():
    from eyetracker.regard.tracker import CalibrationRegard
    # passation v2 (4 cibles fixes + 2 « tête ») rejouée par la calibration du modèle (9 + 3)
    cibles = {i: (0.1 * i, 0.2) for i in range(6)}
    types = {i: ("fix" if i < 4 else "head") for i in range(6)}
    cal = CalibrationRegard()
    assert rejeu.protocole_different(cal, cibles, types)
    assert rejeu.imposer_cibles(cal, cibles, types)
    assert cal.steps == [((0.1 * i, 0.2), types[i]) for i in range(6)] and cal.min_points == 2
    # même protocole (types identiques) : remplacement cible par cible, longueur gardée
    cal = CalibrationRegard()
    types = {i: k for i, (_, k) in enumerate(cal.steps)}
    assert not rejeu.protocole_different(cal, {0: (0.5, 0.5)}, types)
    assert rejeu.imposer_cibles(cal, {0: (0.5, 0.5)}, types) and len(cal.steps) == 12
    assert cal.steps[0] == ((0.5, 0.5), "fix") and cal.min_points == 7
    # v1 (cibles sans type) rejouant une passation avec cibles « tête » : liste remplacée
    cal1 = utils.Calibration()
    assert rejeu.imposer_cibles(cal1, {0: (0.1, 0.1), 1: (0.2, 0.2)}, {0: "fix", 1: "head"})
    assert cal1.targets == [(0.1, 0.1), (0.2, 0.2)]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_rejeu_fusion_fidele_puis_croise_en_v2(passation_3d, tmp_path):
    dossier = passation_3d(tmp_path, "--modele", "factice:fusion")
    session0 = json.loads((dossier / "session.json").read_text())
    assert session0["tracker"] == "regard-factice-fusion" and session0["modele"] == "factice:fusion"
    assert session0["calibration"].startswith("CALIBRE"), session0["calibration"]
    assert session0["video"]["perdues"] == 0
    chrono = chronologie.lire_chronologie(dossier)
    assert {li["cal_type"] for li in chrono if li["calibration"]} == {"fix", "head"}

    # même tracker (relu dans session.json) : même regard, image par image
    sortie = rejeu.rejouer(dossier, rapport_html=False, bavard=False)
    assert sortie.name.startswith("rejeu_regard-factice-fusion")
    session, rej = charger(sortie)
    _, orig = charger(dossier)
    r = session["rejeu"]
    assert r["modele"] == "factice:fusion" and r["cibles_imposees"] == 12
    assert r["calibration_recalee"] == 0 and r["calibration_differente"] == 0
    assert r["calibration_terminee_de_force"] == 0
    assert session["calibration"].startswith("CALIBRE")
    assert len(rej) == len(orig) > 30 and [li["valide"] for li in rej] == [li["valide"] for li in orig]
    for a, b in zip(orig, rej):
        for k in ("gx", "gy", "rx", "ry"):
            assert a[k] == pytest.approx(b[k], abs=1e-6, nan_ok=True), k
    assert r["ecart_original"]["max_px"] < 1e-3
    print(f"\nfusion -> fusion : {r['ecart_original']}, recalages {r['calibration_recalee']}, vitesse ×{r['vitesse']}")

    # même vidéo, tracker v2 : 9 cibles fixes de la vidéo au lieu des 12 de la v2
    sortie = rejeu.rejouer(dossier, "v2", rapport_html=True, bavard=False)
    session, rej = charger(sortie)
    r = session["rejeu"]
    assert sortie.name.startswith("rejeu_v2") and r["modele"] is None and r["cibles_imposees"] == 12
    assert r["calibration_differente"] == 0 and r["calibration_terminee_de_force"] == 0
    assert session["calibration"].startswith("CALIBRE"), session["calibration"]
    assert len(rej) == len(orig) and (sortie / "rapport.html").exists()


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_rejeu_modele_seul_une_image_sur_deux_fidele(passation_3d, tmp_path):
    """Modèle seul, réseau une image sur 2 (dernière estimation gardée) : le rejeu lance le réseau sur
    les mêmes images et redonne le même regard."""
    dossier = passation_3d(tmp_path, "--modele", "factice")
    sortie = rejeu.rejouer(dossier, rapport_html=False, bavard=False)
    session, rej = charger(sortie)
    _, orig = charger(dossier)
    r = session["rejeu"]
    assert session["calibration"].startswith("CALIBRE") and r["modele"] == "factice"
    assert sum(li["valide"] for li in orig) > 30
    assert r["ecart_original"]["validite_differente"] == 0 and r["ecart_original"]["max_px"] < 1e-3


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_rejeu_croise_v2_vers_modele_et_fusion(passation_3d, tmp_path):
    from eyetracker.banc import analyse
    dossier = passation_3d(tmp_path)          # passation v2 : 12 cibles fixes + 3 « tête »
    session0 = json.loads((dossier / "session.json").read_text())
    assert session0["tracker"] == "v2" and session0["calibration"].startswith("CALIBRE")
    for modele in ("factice", "factice:fusion"):
        sortie = rejeu.rejouer(dossier, modele=modele, rapport_html=True, bavard=False)
        session, rej = charger(sortie)
        r = session["rejeu"]
        assert sortie.name.startswith("rejeu_" + rejeu.nom_tracker("v2", modele))
        assert r["tracker_passation"] == "v2" and r["cibles_imposees"] == 15
        assert r["calibration_differente"] == 0 and r["calibration_terminee_de_force"] == 0
        assert session["calibration"].startswith("CALIBRE"), session["calibration"]
        assert len(rej) > 30 and (sortie / "rapport.html").exists()
        print(f"\nv2 -> {modele} : recalages {r['calibration_recalee']}, {session['calibration'][:60]}")
        res, _ = analyse.analyser(session, rej)       # mesures.csv analysable comme une passation
        assert res["tracker"].startswith(rejeu.nom_tracker("v2", modele) + " rejoué")
        assert (sortie / "resultats.json").exists()
