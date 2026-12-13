from types import SimpleNamespace

import pytest

pytest.importorskip("mediapipe")
import numpy as np  # noqa: E402

from eyetracker.utils import (QUALITE_CLAIRE, QUALITE_INSTABLE_TEXTE, QUALITE_SOMBRE, QUALITE_TETE,  # noqa: E402
                              QUALITE_VISAGE, Qualite, diagnostic, instabilite, luminosite)


@pytest.mark.parametrize("visage, lum, angles, instable, attendu", [
    (True, 120, (0, 0), 0.01, None),
    (False, 120, None, None, QUALITE_VISAGE),
    (False, 20, None, None, QUALITE_SOMBRE),          # la lumière explique la perte du visage : priorité
    (True, 20, (0, 0), None, QUALITE_SOMBRE),
    (True, 240, (0, 0), None, QUALITE_CLAIRE),
    (True, 120, (35, 0), None, QUALITE_TETE),         # 35° > 80 % de 40°
    (True, 120, (0, -30), None, QUALITE_TETE),        # 30° > 80 % de 35°
    (True, 120, (30, 25), None, None),
    (True, 120, (0, 0), 0.2, QUALITE_INSTABLE_TEXTE),
])
def test_diagnostic(visage, lum, angles, instable, attendu):
    assert diagnostic(visage, lum, angles, (40, 35), instable) == attendu


def test_qualite_stabilisee_dans_le_temps():
    q = Qualite(delai=0.5)
    assert q.update(QUALITE_VISAGE, 0.0) is None       # pas encore : une perte brève ne s'affiche pas
    assert q.update(None, 0.2) is None
    assert q.update(QUALITE_VISAGE, 0.3) is None
    assert q.update(QUALITE_VISAGE, 0.81) == QUALITE_VISAGE
    assert q.update(None, 0.9) == QUALITE_VISAGE       # le retour à la normale attend aussi le délai
    assert q.update(None, 1.41) is None


def test_luminosite_zone_du_visage():
    image = np.full((480, 640, 3), 200, np.uint8)
    image[120:360, 160:480] = 30                       # visage sombre, fond clair (contre-jour)
    assert luminosite(image) > 100
    lm = [SimpleNamespace(x=x, y=y) for x in (0.3, 0.7) for y in (0.3, 0.7)]
    assert luminosite(image, lm) == pytest.approx(30, abs=3)
    hors_image = [SimpleNamespace(x=x, y=y) for x in (-0.2, 1.3) for y in (-0.1, 1.2)]
    assert luminosite(image, hors_image) == pytest.approx(luminosite(image))


def test_instabilite():
    assert instabilite([(0.5, 0.5)] * 5) is None       # trop peu d'images
    assert instabilite([(0.5, 0.5)] * 12) == 0
    zigzag = [(0.5 + 0.1 * (i % 2), 0.5) for i in range(12)]
    assert instabilite(zigzag) == pytest.approx(0.1)
    saccade = [(0.2, 0.5)] * 6 + [(0.8, 0.5)] * 6    # un grand saut isolé n'est pas de l'instabilité
    assert instabilite(saccade) == 0


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_tracker_expose_la_qualite(faux_tracker, version):
    t = faux_tracker(version)
    t._qualite.delai = 0
    assert t.qualite is None
    t.step()
    assert t.qualite == QUALITE_VISAGE                 # le détecteur factice ne voit aucun visage
    t.cap.image[:] = 10
    t.step()
    assert t.qualite == QUALITE_SOMBRE
    t.close()


def test_entete_affiche_la_qualite(monkeypatch, tmp_path):
    pygame = pytest.importorskip("pygame")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from eyetracker import config
    from eyetracker.interface import Rendu
    pygame.init()
    try:
        cfg = config.charger(str(tmp_path / "absent.yaml"))  # réglages par défaut
        rendu = Rendu(cfg)
        rendu.construire(pygame.display.set_mode((800, 480)))
        args = ("principal", 0, 1, [None] * 4, "Accueil", None, None, 0.0, None, True)
        rendu.dessiner(*args)
        haut = pygame.Rect(400, 0, 400, rendu.d.entete)
        avant = pygame.image.tobytes(rendu.fond.subsurface(haut), "RGB")
        rendu.dessiner(*args, qualite=QUALITE_VISAGE)
        assert rendu.cle_fond[-1] == QUALITE_VISAGE
        assert pygame.image.tobytes(rendu.fond.subsurface(haut), "RGB") != avant
        alerte = rendu.t["alerte"]
        assert any(rendu.fond.get_at((x, rendu.d.entete // 2))[:3] == alerte for x in range(400, 800))
    finally:
        pygame.quit()


def test_tracker_souris_compatible():
    pytest.importorskip("pygame")
    from eyetracker.main import TrackerSouris
    assert TrackerSouris().qualite is None


def test_diagnostic_seuils_stricts():
    from eyetracker.utils import LUMIERE_MAX, LUMIERE_MIN, QUALITE_INSTABLE, QUALITE_PART_TETE
    assert diagnostic(True, LUMIERE_MIN, (0, 0)) is None
    assert diagnostic(True, LUMIERE_MAX, (0, 0)) is None
    assert diagnostic(True, 120, (QUALITE_PART_TETE * 40, 0), (40, 35)) is None
    assert diagnostic(True, 120, (0, 0), instable=QUALITE_INSTABLE) is None
    assert diagnostic(True, 120, None, instable=None) is None   # pas d'angles connus


def test_qualite_bref_retour_a_la_normale_ignore():
    q = Qualite(delai=0.5)
    q.update(QUALITE_VISAGE, 0.0)
    assert q.update(QUALITE_VISAGE, 0.6) == QUALITE_VISAGE
    assert q.update(None, 0.7) == QUALITE_VISAGE
    assert q.update(QUALITE_VISAGE, 0.8) == QUALITE_VISAGE      # le compteur du « None » repart de zéro
    assert q.update(None, 1.0) == QUALITE_VISAGE
    assert q.update(None, 1.49) == QUALITE_VISAGE
    assert q.update(None, 1.5) is None


def test_qualite_delai_nul_immediat():
    q = Qualite(delai=0)
    assert q.update(QUALITE_SOMBRE, 0.0) == QUALITE_SOMBRE
    assert q.update(QUALITE_CLAIRE, 0.0) == QUALITE_CLAIRE


def test_instabilite_fenetre_glissante():
    from collections import deque
    hist = deque([(0.5 + 0.1 * (i % 2), 0.5) for i in range(10)] + [(0.5, 0.5)] * 10, maxlen=20)
    assert instabilite(hist) == 0                     # seules les 10 dernières images comptent
    assert instabilite(hist, n=20) > 0


def test_luminosite_visage_clair_dans_le_noir():
    image = np.zeros((480, 640, 3), np.uint8)
    image[100:200, 100:200] = 250
    lm = [SimpleNamespace(x=x, y=y) for x in (110 / 640, 190 / 640) for y in (110 / 480, 190 / 480)]
    assert luminosite(image) < 20
    assert luminosite(image, lm) > 200
