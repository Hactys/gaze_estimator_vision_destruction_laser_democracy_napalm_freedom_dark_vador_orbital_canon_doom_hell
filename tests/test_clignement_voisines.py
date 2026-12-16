"""Images voisines d'un clignement : l'image n-1 qui le précède et l'image n+1 qui le suit sont jetées,
comme l'image n elle-même, en usage comme pendant la calibration et le contrôle de dérive (v2)."""
from types import SimpleNamespace

import pytest

pytest.importorskip("mediapipe")
import numpy as np  # noqa: E402

from eyetracker import utils, utils_v2  # noqa: E402
from eyetracker.utils import TamponClignement  # noqa: E402

MONTEE = 0.4     # score qui monte de 0 à 0,4 en une image : début de clignement, sous le seuil (0,6)


@pytest.fixture
def visage(monkeypatch):
    """Le détecteur voit un visage ; (fx, blink) de chaque image est lu dans une liste. fx est aussi
    rangé dans bv (feats[3]) pour retrouver l'image dans les échantillons de la calibration v2."""
    images = []
    points = [SimpleNamespace(x=0.4 + 0.2 * (i % 2), y=0.4 + 0.2 * (i // 2 % 2), z=0.0) for i in range(478)]

    def detect(image, ts):
        return SimpleNamespace(face_landmarks=[points], face_blendshapes=[], facial_transformation_matrixes=[])

    def extract(result, w, h):
        fx, blink = images.pop(0)
        return np.array([fx, 0.0, 0.0, fx, 0.3, 0.0, 0.0, 0.5, 0.5, 0.1]), blink

    for module in (utils, utils_v2):
        monkeypatch.setattr(module, "extract_features", extract)

    def preparer(tracker, sequence):
        tracker.landmarker.detect_for_video = detect
        images.extend(sequence)
    return preparer


class Enregistreur:
    """Remplace Calibration / Calibration3D / ControleDerive : note chaque appel à update."""
    done = False

    def __init__(self):
        self.appels = []

    def update(self, now, sample, cam=None):
        self.appels.append((now, sample))


def marqueur(version, sample):
    """fx de l'image d'où vient l'échantillon (None si jeté)."""
    if sample is None:
        return None
    if version == "v1":
        return float(sample[0])
    return float(sample[1])       # v2 : (landmarks, bv, ap) en calibration, (observation, bv) au contrôle


# --- TamponClignement --------------------------------------------------------------------------
def test_tampon_rend_l_image_precedente():
    tampon = TamponClignement()
    assert tampon.update(1.0, "a", False) is None              # rien avant la première image
    assert tampon.update(2.0, "b", False) == (1.0, "a")
    assert tampon.update(3.0, None, False) == (2.0, "b")


def test_tampon_jette_l_image_qui_precede_un_clignement():
    tampon = TamponClignement()
    tampon.update(1.0, "a", False)
    assert tampon.update(2.0, "b", True) == (1.0, None)        # n-1 jetée, l'instant est gardé
    assert tampon.update(3.0, "c", False) == (2.0, None)       # n (clignement) jetée elle aussi


def test_tampon_reset():
    tampon = TamponClignement()
    tampon.update(1.0, "a", False)
    tampon.reset()
    assert tampon.update(2.0, "b", False) is None


# --- usage : l'image qui suit le clignement ----------------------------------------------------
@pytest.mark.parametrize("version", ["v1", "v2"])
def test_image_qui_suit_un_debut_de_clignement_jetee(faux_tracker, visage, version):
    """Clignement vu par la seule montée du score (sous le seuil, donc sans gel) : l'image suivante,
    décalée mais plausible (confirmée par sa voisine), ne doit pas sortir."""
    t = faux_tracker(version)
    decalee = 0.05                                     # fallback : x = 0,5 + 3 fx -> 0,65
    visage(t, [(0.0, 0.0)] * 4 + [(0.0, MONTEE), (decalee, 0.0)] + [(0.0, 0.0)] * 8)
    xs = []
    for _ in range(14):
        t.step()
        xs.append(t.gaze[0])
    assert max(xs) == pytest.approx(0.5)
    assert all(abs(r[0] - 0.5) < 1e-9 for r in t.raw_hist)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_image_qui_suit_un_clignement_non_utilisable(faux_tracker, visage, version):
    t = faux_tracker(version)
    visage(t, [(0.0, 0.0), (0.0, MONTEE), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)])
    for _ in range(5):
        t.step()
    assert t.usable                                    # la mesure reprend ensuite


# --- calibration et contrôle de dérive : n-1, n et n+1 jetées ------------------------------------
def sequence_avec_clignement():
    """fx = 0,01 × rang de l'image ; clignement (montée du score) à l'image 3."""
    return [(0.01 * i, MONTEE if i == 3 else 0.0) for i in range(8)]


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_calibration_jette_les_voisines_du_clignement(faux_tracker, visage, version):
    t = faux_tracker(version)
    visage(t, sequence_avec_clignement())
    t.cal = Enregistreur()
    instants = []
    for _ in range(8):
        t.step()
        instants.append(t.now)
    recus = [marqueur(version, s) for _, s in t.cal.appels]
    assert recus[:2] == pytest.approx([0.0, 0.01])
    assert recus[2:5] == [None, None, None]            # images 2 (n-1), 3 (n) et 4 (n+1)
    assert recus[5:] == pytest.approx([0.05, 0.06])
    assert [now for now, _ in t.cal.appels] == instants[:-1]   # chaque image avec son propre instant


def test_v2_controle_jette_les_voisines_du_clignement(faux_tracker, visage):
    t = faux_tracker("v2")
    visage(t, sequence_avec_clignement())
    obs = {"ang": np.zeros(2), "R": np.eye(3), "O": np.array([0.0, 0.0, 60.0])}
    t.head = SimpleNamespace(observe=lambda lmk: obs)
    t.ctrl = Enregistreur()
    for _ in range(8):
        t.step()
    recus = [marqueur("v2", s) for _, s in t.ctrl.appels]
    assert recus[:2] == pytest.approx([0.0, 0.01])
    assert recus[2:5] == [None, None, None]
    assert recus[5:] == pytest.approx([0.05, 0.06])
