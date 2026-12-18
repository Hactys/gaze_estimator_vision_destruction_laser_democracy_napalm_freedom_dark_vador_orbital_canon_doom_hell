"""Banc de mesure, rejeu sur la vidéo : horloge injectée, chronologie de la passation (images, cibles de
calibration, commandes), cibles imposées et recalage de la calibration, et fidélité du rejeu.

Fidélité : une passation complète (app.main, tracker v1, calibration réelle) est enregistrée avec une
caméra et un détecteur factices. Chaque image encode dans des bandes de gris les features que
« voit » le détecteur ; le regard vise la cible de calibration affichée. Le rejeu du même tracker
doit redonner le même regard : à l'identique en vidéo sans perte, à quelques px en MJPG."""
import json
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from eyetracker.banc import chronologie, rejeu, video

pytest.importorskip("mediapipe")
from eyetracker import utils, utils_v2  # noqa: E402

H_IMAGE, W_IMAGE, BANDE = 60, 64, 10     # 6 bandes horizontales (insensibles au miroir)


# --- horloge ----------------------------------------------------------------------------------------
def test_horloge_injectee_puis_restauree():
    h = rejeu.Horloge(123.5)
    with rejeu.horloge_injectee(h):
        assert utils.time.monotonic() == 123.5 and utils_v2.time.monotonic() == 123.5
        h.t = 124.0
        assert utils.time.monotonic() == 124.0
        assert utils.time.perf_counter() != 124.0          # le reste du module time est le vrai
    assert utils.time is time and utils_v2.time is time
    assert rejeu.time is time                              # le rejeu lui-même garde la vraie horloge


def test_horloge_restauree_apres_une_erreur():
    with pytest.raises(RuntimeError):
        with rejeu.horloge_injectee(rejeu.Horloge(1.0)):
            raise RuntimeError
    assert utils.time is time


# --- cibles et recalage de la calibration -------------------------------------------------------------
def test_imposer_cibles_v1_et_v2():
    cal = utils.Calibration()
    assert rejeu.imposer_cibles(cal, {0: (0.1, 0.2), 3: (0.9, 0.8), 99: (0.5, 0.5)})
    assert cal.targets[0] == (0.1, 0.2) and cal.targets[3] == (0.9, 0.8) and len(cal.targets) == 16
    cal3 = utils_v2.Calibration3D()
    kind = cal3.steps[-1][1]
    assert rejeu.imposer_cibles(cal3, {0: (0.1, 0.2), len(cal3.steps) - 1: (0.3, 0.4)})
    assert cal3.steps[0] == ((0.1, 0.2), "fix") and cal3.steps[-1] == ((0.3, 0.4), kind)
    assert not rejeu.imposer_cibles(SimpleNamespace(autre=[]), {0: (0.1, 0.2)})   # protocole inconnu
    assert not rejeu.imposer_cibles(None, {0: (0.1, 0.2)})


def test_recaler_et_terminer_calibration():
    cal = utils.Calibration()
    cal.update(10.0, None)
    assert not rejeu.recaler_calibration(cal, dict(cal_idx=0, cal_t0=10.0, cal_retries=0))
    assert rejeu.recaler_calibration(cal, dict(cal_idx=2, cal_t0=12.5, cal_retries=1))
    assert (cal.idx, cal.t0, cal.retries) == (2, 12.5, 1) and isinstance(cal.idx, int)
    assert rejeu.terminer_calibration(cal) and cal.done


def test_cibles_par_calibration():
    li = lambda pas, n, idx, x: dict(pas=pas, calibration=n, cal_idx=idx, cal_x=x, cal_y=x)  # noqa: E731
    chrono = [li(0, 0, None, None), li(1, 1, 0, 0.1), li(2, 1, 0, 0.1), li(3, 1, 1, 0.7), li(4, 2, 0, 0.3)]
    assert rejeu.cibles_par_calibration(chrono) == {1: {0: (0.1, 0.1), 1: (0.7, 0.7)}, 2: {0: (0.3, 0.3)}}


# --- journal --------------------------------------------------------------------------------------
class TrackerJouet:
    """Juste ce que le journal lit : step, now, cal, calibration_state et quelques commandes."""

    def __init__(self):
        self.now, self.cal, self.recus, self.start_time = 0.0, None, [], 5.0

    def step(self):
        self.now += 0.5
        return True

    def calibration_state(self):
        return (0.25, 0.75), 0.0, False, 1, 4, ("", "")

    def recenter(self):
        self.recus.append("recenter")

    def add_calibration_point(self, cible, t=None, poids=1.0):
        self.recus.append(("point", cible, t, poids))


def test_journal_chronologie_et_commandes(tmp_path):
    tr = TrackerJouet()
    j = chronologie.Journal(tr, tmp_path)
    tr.step()
    tr.recenter()                                 # avant le step 1
    tr.cal = SimpleNamespace(idx=2, t0=1.25, retries=1)
    tr.step()
    tr.add_calibration_point(np.array([0.2, 0.3]), poids=0.5)
    tr.cal = None
    tr.step()
    meta = j.fermer()
    assert tr.recus == ["recenter", ("point", pytest.approx([0.2, 0.3]), None, 0.5)]   # vraies méthodes appelées
    assert meta["pas"] == 3 and meta["calibrations"] == 1 and meta["start_time"] == 5.0
    assert set(meta["version_code"]) == {"commit", "branche", "modifie"}
    lignes = chronologie.lire_chronologie(tmp_path)
    assert [li["t"] for li in lignes] == [0.5, 1.0, 1.5] and [li["lecture"] for li in lignes] == [0, 1, 2]
    assert [li["calibration"] for li in lignes] == [0, 1, 0]
    assert (lignes[1]["cal_x"], lignes[1]["cal_y"], lignes[1]["cal_idx"], lignes[1]["cal_t0"],
            lignes[1]["cal_retries"]) == (0.25, 0.75, 2, 1.25, 1)
    cmds = chronologie.lire_commandes(tmp_path)
    assert [(c["pas"], c["nom"]) for c in cmds] == [(1, "recenter"), (2, "add_calibration_point")]
    assert cmds[1]["args"] == [[0.2, 0.3]] and cmds[1]["kw"] == {"poids": 0.5}
    json.dumps(cmds)


def test_journal_commande_pendant_un_step_vaut_pour_le_suivant(tmp_path):
    tr = TrackerJouet()
    j = chronologie.Journal(tr, tmp_path)
    vrai_step = j._step

    def step_avec_commande():
        tr.recenter()                             # ex. thread de l'interface, pendant le step 0
        return vrai_step()
    j._step = step_avec_commande
    tr.step()
    j.fermer()
    assert chronologie.lire_commandes(tmp_path)[0]["pas"] == 1


def test_rejeu_refuse_une_passation_sans_chronologie(tmp_path):
    (tmp_path / "session.json").write_text("{}")
    with pytest.raises(rejeu.ErreurRejeu, match="chronologie.csv"):
        rejeu.rejouer(tmp_path)


def test_nom_de_sortie():
    assert rejeu._nom_sortie("v2", None, dict(branche="v2.e/derive")) == "rejeu_v2_v2.e-derive"
    assert rejeu._nom_sortie("v1", "essai 1", {}) == "rejeu_essai-1"
    assert rejeu._nom_sortie("v1", None, dict(branche=None)) == "rejeu_v1"


# --- fidélité : passation enregistrée puis rejouée ---------------------------------------------------
def encoder(valeurs, visage=True):
    """Image dont chaque bande horizontale porte une valeur de [0, 1] (bande 0 : visage présent)."""
    im = np.zeros((H_IMAGE, W_IMAGE, 3), np.uint8)
    im[:BANDE] = 200 if visage else 20
    for k, v in enumerate(valeurs, 1):
        im[k * BANDE:(k + 1) * BANDE] = int(round(30 + 195 * min(max(v, 0.0), 1.0)))
    return im


def decoder(image):
    """Inverse d'encoder sur l'image vue par le détecteur (moyenne de chaque bande, marges exclues)."""
    m = [float(image[k * BANDE + 2:(k + 1) * BANDE - 2, 4:-4].mean()) for k in range(H_IMAGE // BANDE)]
    return m[0] > 110, [(v - 30) / 195 for v in m[1:]]


class CameraSynthetique:
    """Le « sujet » regarde la cible de calibration affichée, puis un point qui se promène. Il cligne
    de temps en temps, et le visage est perdu pendant le 1er essai de la 3e cible (le point est refait).
    Pendant les mesures, il demande un recentrage puis un point de recalibration (comme l'interface)."""
    tracker = None

    def __init__(self, index):
        self.n, self.rng = 0, np.random.default_rng(4)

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
        time.sleep(1 / 60)                      # cadence d'une webcam : l'encodeur suit
        self.n += 1
        tr, n = self.tracker, self.n
        cal = getattr(tr, "cal", None) if tr is not None else None
        bruit = self.rng.normal(0, 0.01, 2)
        if cal is not None:
            cx, cy = tr.calibration_state()[0]
            visage = not (cal.idx == 2 and cal.retries == 0)
        else:
            cx, cy = 0.5 + 0.35 * math.sin(n / 23), 0.5 + 0.3 * math.cos(n / 31)
            visage = True
            if tr is not None and tr.calibrated:
                if n == self.n_recentrage:
                    tr.recenter()
                elif n == self.n_point:
                    tr.add_calibration_point((cx, cy))
        clignement = 0.9 if n % 47 in (0, 1, 2) else 0.05
        if cal is not None and cal.idx == 4 and cal.retries == 0:
            clignement = 0.45                   # paupières mi-closes sur la 5e cible : sous le seuil de 0,6
        yaw, pitch = 0.5 + 0.3 * math.sin(n / 5), 0.5 + 0.3 * math.cos(n / 7)
        return True, encoder([0.5 + (cx - 0.5) * 0.6 + bruit[0], 0.5 + (cy - 0.5) * 0.6 + bruit[1],
                              yaw, pitch, clignement], visage)

    def release(self):
        pass


@pytest.fixture
def monde_synthetique(monkeypatch, faux_tracker):
    """Caméra et détecteur synthétiques (features lues dans l'image), calibration v1 raccourcie."""
    import cv2
    points = [SimpleNamespace(x=0.4 + 0.2 * (i % 2), y=0.4 + 0.2 * (i // 2 % 2), z=0.0) for i in range(478)]

    class Detecteur:
        def detect_for_video(self, mp_image, ts):
            visage, v = decoder(mp_image.numpy_view())
            if not visage:
                return SimpleNamespace(face_landmarks=[], face_blendshapes=[], facial_transformation_matrixes=[])
            fx, fy, yaw, pitch, blink = (v[0] - 0.5) / 2, (v[1] - 0.5) / 2, (v[2] - 0.5) * 20, (v[3] - 0.5) * 20, v[4]
            feats = np.array([fx, fy, fy, 0.0, 0.3, yaw, pitch, 0.5, 0.5, 0.12])
            return SimpleNamespace(face_landmarks=[points], face_blendshapes=[], facial_transformation_matrixes=[],
                                   synthese=(feats, blink))

        def close(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", CameraSynthetique)
    monkeypatch.setattr(utils.FaceLandmarker, "create_from_options", lambda options: Detecteur())
    for module in (utils, utils_v2):
        monkeypatch.setattr(module, "extract_features", lambda result, w, h: result.synthese)
    for nom, v in dict(CAL_COLS=3, CAL_ROWS=3, CAL_LEAD_S=0.1, CAL_SETTLE_S=0.1, CAL_COLLECT_S=0.3,
                       CAL_MIN_SAMPLES=8, CAL_MIN_POINTS=6).items():
        monkeypatch.setattr(utils, nom, v)
    return CameraSynthetique


@pytest.fixture
def passation_enregistree(monkeypatch, monde_synthetique):
    """Passation complète en accéléré (app.main --auto) : calibration v1 puis 8 fixations de 0,4 s."""
    pytest.importorskip("pygame")
    from eyetracker.banc import app, protocole
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(app.webbrowser, "open", lambda *a, **k: None)
    vrai = protocole.construire

    def court(w, h, disp, duree_clic, graine=None):
        fix = vrai(w, h, disp, duree_clic, graine=graine)[0]
        fix.essais = fix.essais[:8]
        for e in fix.essais:
            e.duree = 0.4
        return [fix]
    monkeypatch.setattr(protocole, "construire", court)

    def creer(args, cfg, *_):
        from eyetracker.main import creer_tracker
        tr = creer_tracker(cfg.avance, False)
        monde_synthetique.tracker = tr
        monde_synthetique.n_recentrage, monde_synthetique.n_point = None, None
        return tr, "v1"
    monkeypatch.setattr(app, "_creer_tracker", creer)

    def lancer(tmp_path, *options):
        cfg = tmp_path / "config.yaml"
        cfg.write_text("avance:\n  filtre_stabilite: 0.7\n  afficher_camera: false\n")
        app.main([str(cfg), "--fenetre", "--auto", "--sans-figures", "--sans-ouvrir",
                  "--sortie", str(tmp_path / "res"), *options])
        (dossier,) = (tmp_path / "res").iterdir()
        monde_synthetique.tracker = None
        return dossier
    return lancer


def comparer(dossier, sortie):
    from eyetracker.banc import analyse
    _, orig = analyse.charger(dossier)
    session, rej = analyse.charger(sortie)
    return session, orig, rej


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("format", ["sans-perte", "mjpg"])
def test_rejeu_fidele_au_meme_tracker(passation_enregistree, monde_synthetique, tmp_path, monkeypatch, format):
    monde_synthetique.n_recentrage = None
    dossier = passation_enregistree(tmp_path, "--video", format)
    session0 = json.loads((dossier / "session.json").read_text())
    assert session0["calibration"].startswith("CALIBRE")
    assert session0["video"]["perdues"] == 0, "images perdues à l'enregistrement : le test ne mesurerait rien"
    chrono = chronologie.lire_chronologie(dossier)
    assert session0["chronologie"]["pas"] == len(chrono) == session0["video"]["lues"]
    retries = [li["cal_retries"] for li in chrono if li["calibration"]]
    assert max(retries) == 1                       # le point refait (visage perdu) est dans la chronologie
    assert (dossier / "config_passation.yaml").exists()        # le rejeu reprend la configuration d'origine

    sortie = rejeu.rejouer(dossier, rapport_html=False, bavard=False)
    assert sortie == dossier / "rejeu_v1" or sortie.name.startswith("rejeu_v1_")
    assert sortie.name and session0["filtres"]["min_cutoff"] == 0.7
    session, orig, rej = comparer(dossier, sortie)
    r = session["rejeu"]
    assert r["images_rejouees"] == len(chrono) and r["images_perdues_enregistrement"] == 0
    assert r["calibrations"] == 1 and r["cibles_imposees"] == 9
    assert r["version_code"]["commit"] is None or len(r["version_code"]["commit"]) >= 7
    assert session["calibration"].startswith("CALIBRE") and session["tracker"].startswith("v1 rejoué")
    assert len(rej) == len(orig) > 50
    assert [li["t"] for li in rej] == [li["t"] for li in orig]
    assert [(li["phase"], li["essai"]) for li in rej] == [(li["phase"], li["essai"]) for li in orig]
    e = r["ecart_original"]
    print(f"\nfidélité {format} : {e}, recalages {r['calibration_recalee']}, vitesse ×{r['vitesse']}")
    if format == "sans-perte":
        # mêmes images, mêmes instants, mêmes cibles : même regard, même calibration
        assert r["calibration_recalee"] == 0 and r["calibration_differente"] == 0
        assert r["calibration_terminee_de_force"] == 0
        assert [li["valide"] for li in rej] == [li["valide"] for li in orig]
        for a, b in zip(orig, rej):
            for k in ("gx", "gy", "rx", "ry", "yaw", "pitch", "t_capture"):
                assert a[k] == pytest.approx(b[k], abs=1e-6, nan_ok=True), k
        assert session["erreur_calibration"] == pytest.approx(session0["erreur_calibration"], abs=1e-9)
    else:
        # MJPG : les bandes de gris bougent d'un niveau au plus, le regard de quelques px
        assert e["validite_differente"] <= 2
        assert e["mediane_px"] < 5 and e["p95_px"] < 15


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_rejeu_des_commandes_recentrage_et_recalibration(passation_enregistree, monde_synthetique, tmp_path,
                                                         monkeypatch):
    # recentrage et point de recalibration demandés pendant les mesures, au milieu d'un step
    vrai = monde_synthetique.read

    def read(self):
        if self.tracker is not None and self.tracker.calibrated and not getattr(self, "fixe", False):
            self.fixe = True
            type(self).n_recentrage, type(self).n_point = self.n + 20, self.n + 60
        return vrai(self)
    monkeypatch.setattr(monde_synthetique, "read", read)
    dossier = passation_enregistree(tmp_path, "--video", "sans-perte")
    # le banc sauvegarde aussi la calibration (calibration.npz) : commande journalisée, ignorée au rejeu
    noms = [c["nom"] for c in chronologie.lire_commandes(dossier) if c["nom"] != "save_calibration"]
    assert noms == ["start_calibration", "recenter", "add_calibration_point"]
    sortie = rejeu.rejouer(dossier, rapport_html=False, bavard=False)
    session, orig, rej = comparer(dossier, sortie)
    assert session["rejeu"]["commandes"] == 3
    for a, b in zip(orig, rej):
        assert a["gx"] == pytest.approx(b["gx"], abs=1e-6, nan_ok=True)
        assert a["gy"] == pytest.approx(b["gy"], abs=1e-6, nan_ok=True)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_rejeu_d_un_autre_tracker_suit_les_cibles_de_la_video(passation_enregistree, tmp_path, monkeypatch):
    dossier = passation_enregistree(tmp_path, "--video", "sans-perte")
    # tracker « variante » au seuil de clignement de 0,4 : il rejette la 5e cible (paupières à 0,45) que
    # l'original avait gardée, et voudrait la refaire ; le rejeu le recale sur la chronologie de la vidéo
    from eyetracker.main import creer_tracker

    def variante(cfg, version):
        tr = creer_tracker(cfg.avance, False)
        tr.blink_threshold = 0.4
        return tr
    sortie = rejeu.rejouer(dossier, fabrique=variante, nom="variante", rapport_html=False, bavard=False)
    session, orig, rej = comparer(dossier, sortie)
    r = session["rejeu"]
    assert sortie.name == "rejeu_variante"
    assert session["calibration"].startswith("CALIBRE")
    assert r["calibration_recalee"] >= 1             # la variante a rejeté la 5e cible, gardée à l'origine
    assert r["ecart_original"]["mediane_px"] > 0
    assert r["images_rejouees"] == r["images_journal"]
    assert r["calibration_differente"] <= 2 * 9      # au plus une image décalée par changement de cible
    assert len(rej) == len(orig)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_rejeu_du_tracker_v2_sur_une_passation_v1(passation_enregistree, tmp_path):
    dossier = passation_enregistree(tmp_path)
    sortie = rejeu.rejouer(dossier, "v2", rapport_html=False, bavard=False)
    session, orig, rej = comparer(dossier, sortie)
    r = session["rejeu"]
    assert sortie.name.startswith("rejeu_v2") and session["tracker"].startswith("v2 rejoué")
    assert r["tracker"] == "v2" and r["images_rejouees"] == r["images_journal"] and r["calibrations"] == 1
    assert r["cibles_imposees"] == 9          # les 9 cibles vues ; les cibles « tête » de la v2 restent les siennes
    assert len(rej) == len(orig)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_ligne_de_commande_rejouer(passation_enregistree, tmp_path, capsys):
    from eyetracker.banc import app
    dossier = passation_enregistree(tmp_path)
    app.main(["--rejouer", str(dossier), "--v1", "--nom", "cli", "--sans-figures", "--sans-ouvrir"])
    assert (dossier / "rejeu_cli" / "rapport.html").exists() and (dossier / "rejeu_cli" / "mesures.csv").exists()
    assert "Rejeu :" in capsys.readouterr().out
    app.main(["--comparer", str(dossier), str(dossier / "rejeu_cli"), "--sortie", str(tmp_path), "--sans-ouvrir"])
    assert (tmp_path / "comparaison.html").exists()


def test_ligne_de_commande_rejouer_sans_video(tmp_path, capsys):
    from eyetracker.banc import app
    (tmp_path / "session.json").write_text("{}")
    with pytest.raises(SystemExit):
        app.main(["--rejouer", str(tmp_path), "--sans-ouvrir"])
    assert "camera.avi" in capsys.readouterr().out

