"""Bugs trouvés par la vérification des invariants (voir docs/INVARIANTS.md sur master).

Chaque test affirme le comportement attendu ; il est marqué xfail(strict=True) tant que le bug existe
(voir docs/ISSUES.md, issues 21 à 27)."""
import collections
import queue
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from eyetracker import config
from eyetracker import main as M
from eyetracker import utils_v2 as V
from eyetracker.fixation import Fixation

SEUIL, DELAI, FENETRE = 0.6, 3.0, 3.0     # VerrouYeux : seuil de fermeture, délai, fenêtre des clins
OUVERT, FERME = 0.1, 0.9


@pytest.mark.xfail(strict=True, reason="bug #21: largeur_bandes: 1 est accepté, mais la bande a une "
                                       "largeur négative et pygame.Surface plante")
def test_bandes_tres_etroites_ne_plantent_pas(tmp_path, monkeypatch):
    """Une configuration acceptée par la validation doit pouvoir s'afficher."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    import pygame
    from eyetracker.interface import Rendu
    chemin = tmp_path / "config.yaml"
    chemin.write_text("ecran:\n  largeur_bandes: 1\n"
                      "menus:\n  principal:\n    - texte: A\n      action: attendre 1\n", encoding="utf-8")
    cfg = config.charger(chemin)
    pygame.init()
    erreur = None
    try:
        ecran = pygame.display.set_mode((1280, 1024))
        try:
            Rendu(cfg).construire(ecran)
        except pygame.error as e:
            erreur = e
    finally:
        pygame.quit()
    assert erreur is None


@pytest.mark.xfail(strict=True, reason="bug #22: une exception dans step() tue le thread du tracker "
                                       "sans mettre alive à False")
def test_thread_mort_met_alive_a_false():
    """main.py boucle sur `while tracker.alive` : la mort du thread doit se voir."""
    tr = V.GazeTracker.__new__(V.GazeTracker)
    tr._stop, tr.alive = threading.Event(), True

    def step():
        raise RuntimeError("panne imprévue")
    tr.step = step
    try:
        tr._run()
    except RuntimeError:
        pass
    assert tr.alive is False


@pytest.mark.xfail(strict=True, reason="bug #23: sans aucune observation, Calibration3D.fit lève IndexError, "
                                       "que _finish_calibration n'attrape pas")
def test_fit_sans_observation_echoue_proprement(monkeypatch):
    """fit doit rendre None ou lever une erreur que _finish_calibration sait traiter."""
    cal = V.Calibration3D(plisser=0)
    for groupe in range(12):
        for _ in range(20):
            cal.samples.append((np.zeros((478, 3)), 0.0, (0.5, 0.5), groupe, "fix"))
            cal.aps.append(0.3)

    class Tete:
        def observe(self, lmk):
            return None
    monkeypatch.setattr(V.HeadModel, "build", classmethod(lambda cls, lmks, cam: Tete()))
    try:
        resultat = cal.fit(V.Camera(640, 480))
    except (ValueError, np.linalg.LinAlgError):
        resultat = None
    except Exception as e:       # ce que _finish_calibration laisserait passer
        resultat = e
    assert resultat is None


@pytest.mark.xfail(strict=True, reason="bug #24: rouvrir les yeux en décalé compte comme un clin d'œil ; "
                                       "un seul clin volontaire lève alors le verrou")
def test_verrou_reouverture_decalee_ne_compte_pas_comme_clin():
    """Il faut deux clins volontaires du même œil pour lever le verrou."""
    v = M.VerrouYeux()
    for i in range(40):                                        # yeux fermés 4 s : verrouillage
        v.update((FERME, FERME), 0.1 * i, SEUIL, DELAI, FENETRE)
    assert v.actif
    v.update((OUVERT, FERME), 4.0, SEUIL, DELAI, FENETRE)      # le gauche se rouvre d'abord
    v.update((OUVERT, OUVERT), 4.1, SEUIL, DELAI, FENETRE)     # puis le droit
    v.update((OUVERT, FERME), 4.6, SEUIL, DELAI, FENETRE)      # un seul clin volontaire du droit
    v.update((OUVERT, OUVERT), 4.8, SEUIL, DELAI, FENETRE)
    assert v.actif


@pytest.mark.xfail(strict=True, reason="bug #24: un clin d'œil compte même si l'autre œil s'est fermé "
                                       "pendant ce temps")
def test_verrou_clin_ne_compte_pas_si_l_autre_oeil_se_ferme():
    """Docstring de VerrouYeux : si l'autre œil se ferme aussi, ce n'est pas un clin d'œil."""
    v = M.VerrouYeux()
    v.actif = True
    sequence = [(OUVERT, OUVERT), (FERME, OUVERT), (FERME, FERME), (FERME, OUVERT), (OUVERT, OUVERT)] * 2
    for i, paupieres in enumerate(sequence):
        v.update(paupieres, 0.1 * i, SEUIL, DELAI, FENETRE)
    assert v.actif


@pytest.mark.xfail(strict=True, reason="bug #25: avec tolerance_sortie > duree_clic, le clic suivant "
                                       "n'arrive qu'après la grâce")
def test_grace_ne_retarde_pas_le_clic_suivant():
    """Docstring du Selecteur : « la grâce ne retarde donc pas le clic suivant »."""
    s, duree, pas = M.Selecteur(grace=1.0), 0.3, 0.01
    t = 0.0
    while t < 2.0:                       # la case 0 est fixée (et déclenchée)
        s.update(0, t, duree)
        t += pas
    arrivee, clic = t, None              # saccade vers la case 1, fixée ensuite
    while t < arrivee + 3.0:
        if s.update(1, t, duree):
            clic = t
            break
        t += pas
    assert clic is not None
    assert clic - arrivee <= duree + 2 * pas


@pytest.mark.xfail(strict=True, reason="bug #26: appliquer_au_tracker remplace tracker.recal_points depuis "
                                       "la boucle principale (un point de recalibration peut être perdu)")
def test_rechargement_ne_remplace_pas_recal_points_hors_du_thread():
    """Règle de CLAUDE.md : seul le thread du tracker modifie son état (commandes de tracker._cmds)."""
    tr = SimpleNamespace(calibration_file=None, blink_threshold=0.6, filters=[], recal_weight=1.0,
                         recal_decay=0.8, recal_window_s=0.5, recal_mise_en_place_s=0.0,
                         recal_mise_en_place_facteur=1.0, recal_points=collections.deque([1, 2], maxlen=20),
                         _cmds=queue.Queue())
    av = SimpleNamespace(seuil_clignement=0.6, filtre_stabilite=0.6, filtre_stabilite_vertical=0.0,
                         filtre_reactivite=3.0, recalibration_poids=1.0, recalibration_oubli=0.8,
                         recalibration_fenetre=0.5, recalibration_mise_en_place=60.0,
                         recalibration_mise_en_place_facteur=2.0, recalibration_points_max=30)
    avant = tr.recal_points
    M.appliquer_au_tracker(tr, av)
    assert tr.recal_points is avant


@pytest.mark.xfail(strict=True, reason="bug #27: deux pics opposés consécutifs confirment une saccade et "
                                       "la fixation repart sur une position fausse")
def test_deux_pics_opposes_ne_cassent_pas_la_fixation():
    """Paupière qui descend puis remonte : la fixation et sa position doivent tenir."""
    f, t = Fixation(methode="idt", dispersion=0.1), 0.0
    for _ in range(30):
        t += 0.033
        f.update(t, 0.5, 0.5)
    f.update(t + 0.033, 0.5, 0.7)
    f.update(t + 0.066, 0.5, 0.3)
    assert f.en_fixation
    assert np.hypot(f.position[0] - 0.5, f.position[1] - 0.5) < 0.05
