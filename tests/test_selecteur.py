"""Sélection par fixation (main.Selecteur) : période de grâce, interaction avec le mode safe, et
poids de la recalibration au clic."""
import pytest

pygame = pytest.importorskip("pygame")
from eyetracker.main import (GRACE_SORTIE, RECAL_ECART_MAX, ModeSafe, Selecteur,  # noqa: E402
                             poids_recalibration)

DT = 0.04


def rejouer(sel, sequence, duree=2.0):
    """sequence : liste de cibles, une par image (DT) -> instant du premier déclenchement ou None."""
    for i, cible in enumerate(sequence):
        if sel.update(cible, i * DT, None if cible in (None, "morte") else duree):
            return i * DT
    return None


def test_grace_par_defaut():
    assert Selecteur().grace == GRACE_SORTIE
    assert 0.15 <= GRACE_SORTIE <= 0.2


def test_sans_sortie_declenche_a_la_duree():
    assert rejouer(Selecteur(), [0] * 60) == pytest.approx(2.0)


def test_pic_bref_ne_remet_pas_le_chrono_a_zero():
    """Banc du 9/12, 13h14, essai 4 : un pic de ~0,1 s a annulé 1,9 s de fixation."""
    sequence = [0] * 47 + [None] * 3 + [0] * 60      # 1,88 s dans la case, 0,12 s dehors, retour
    assert rejouer(Selecteur(grace=0.15), sequence) == pytest.approx(2.0)
    assert rejouer(Selecteur(grace=0), sequence) == pytest.approx(2.0 + 50 * DT)   # ancien comportement


def test_pas_de_declenchement_pendant_la_sortie():
    sel = Selecteur(grace=0.2)
    sequence = [0] * 45 + [1] * 4                    # le chrono de la case 0 atteint 2 s pendant la sortie
    assert rejouer(sel, sequence) is None
    assert not sel.update(0, 1.96, 2.0)              # retour sur la case : le chrono a continué...
    assert sel.update(0, 2.0, 2.0)                   # ... et elle se déclenche à 2 s


def test_vraie_sortie_change_de_cible_sans_retard():
    sel = Selecteur(grace=0.2)
    sequence = [0] * 25 + [1] * 60
    t = rejouer(sel, sequence)
    # chrono de la case 1 parti à son arrivée (1,0 s), pas à la fin de la grâce
    assert sel.cible == 1
    assert t == pytest.approx(1.0 + 2.0)


def test_quitter_la_zone_morte_est_immediat():
    sel = Selecteur(grace=0.2)
    sel.update("morte", 0.0, None)
    sel.update(2, DT, 2.0)
    assert sel.cible == 2 and sel.depuis == pytest.approx(DT)


def test_apres_declenchement_une_sortie_breve_ne_debloque_pas():
    sel = Selecteur(grace=0.2)
    sequence = [0] * 51 + [None] * 2 + [0] * 60
    t = rejouer(sel, sequence)
    assert t == pytest.approx(2.0)
    assert sel.bloque                                # pas de second déclenchement après un clignement


def test_progression_nulle_pendant_une_sortie():
    sel = Selecteur(grace=0.2)
    sel.update(0, 0.0, 2.0)
    assert sel.progression(1.0, 2.0) == pytest.approx(0.5)
    sel.update(None, 1.0, None)
    assert sel.progression(1.0, 2.0) == 0.0


def test_mode_safe_pic_isole_ne_voile_pas_et_ne_coupe_pas_la_fixation():
    """Logique de main.main : regard hors zone -> aucune cible ; mode safe actif -> reset."""
    safe, sel = ModeSafe(), Selecteur()
    declenche = None
    for i in range(70):
        t = i * DT
        gaze = (0.3, 1.88) if 47 <= i < 50 else (0.3, 0.3)   # pic sous l'écran pendant 0,12 s
        hors = safe.update(gaze, t, 110, 0.3)
        assert not safe.actif
        if sel.update(None if hors else 0, t, None if hors else 2.0):
            declenche = t
            break
    assert declenche == pytest.approx(2.0)


def test_mode_safe_long_remet_a_zero():
    safe, sel = ModeSafe(), Selecteur()
    for i in range(70):
        t = i * DT
        gaze = (0.3, 1.88) if 20 <= i < 30 else (0.3, 0.3)   # 0,4 s hors de l'écran
        hors = safe.update(gaze, t, 110, 0.3)
        if safe.actif:
            sel.reset()
            continue
        assert not sel.update(None if hors else 0, t, None if hors else 2.0)


@pytest.mark.parametrize("regard, attendu", [
    ((500, 300), 1.0),       # centre
    ((700, 300), 1.0),       # 40 % de la demi-largeur
    ((850, 300), 0.5),       # 70 % : à mi-chemin entre plein et nul
    ((500, 480), 0.75),      # 60 % de la demi-hauteur
    ((500, 570), 0.0),       # 90 % de la demi-hauteur
    ((990, 590), 0.0),       # coin
])
def test_poids_recalibration(regard, attendu):
    case = pygame.Rect(0, 0, 1000, 600)              # centre (500, 300), demi-case 500 x 300
    assert poids_recalibration(regard, case) == pytest.approx(attendu)
    assert RECAL_ECART_MAX < 1


def test_message_fin_calibration_affiche():
    from types import SimpleNamespace

    from eyetracker.main import DUREE_CONSEIL_S, message_fin_calibration

    class Rendu:
        def message(self, texte, duree=None):
            self.dernier = (texte, duree)

    rendu = Rendu()
    message_fin_calibration(rendu, SimpleNamespace(calibrated=True))          # mode souris
    assert rendu.dernier == ("Calibration terminée", None)
    tracker = SimpleNamespace(calibrated=True, message_calibration="Calibration refusée : ...",
                              calibration_a_refaire=True)
    message_fin_calibration(rendu, tracker)                                   # ancien modèle gardé
    assert rendu.dernier == ("Calibration refusée : ...", DUREE_CONSEIL_S)


# --- répétition, blocage, remise à zéro ------------------------------------------------------
def test_repeter_redeclenche_a_chaque_duree():
    """Bandes de défilement : rester dessus fait défiler une page par durée de fixation."""
    sel = Selecteur(grace=0.2)
    instants = [i * DT for i in range(80) if sel.update("droite", i * DT, 1.0, repeter=True)]
    assert instants == pytest.approx([1.0, 2.0, 3.0])
    assert not sel.bloque


def test_sans_repeter_un_seul_declenchement_tant_qu_on_reste():
    sel = Selecteur()
    declenchements = [i for i in range(150) if sel.update(0, i * DT, 2.0)]
    assert len(declenchements) == 1


def test_bloquer_attend_une_vraie_sortie():
    """Après une navigation, le bouton sous le regard a changé : il faut d'abord le quitter."""
    sel = Selecteur(grace=0.2)
    sel.update(0, 0.0, 2.0)
    sel.bloquer()
    assert rejouer(sel, [0] * 80) is None
    assert sel.progression(1.0, 2.0) == 0.0
    sel.update(None, 4.0, None)
    sel.update(None, 4.1, None)               # sortie de 0,1 s : plus brève que la grâce
    assert sel.bloque
    sel.update(None, 4.3, None)               # sortie de 0,3 s : la cible est vraiment quittée
    assert not sel.bloque
    assert not sel.update(0, 5.0, 2.0)
    assert sel.update(0, 7.0, 2.0)            # 2 s après le retour


def test_reset_oublie_la_cible_et_le_blocage():
    sel = Selecteur()
    rejouer(sel, [0] * 60)
    assert sel.bloque and sel.cible == 0
    sel.reset()
    assert (sel.cible, sel.depuis, sel.bloque) == (None, 0.0, False)
    assert rejouer(sel, [0] * 60) == pytest.approx(2.0)   # rien ne reste de la cible précédente


def test_cible_sans_duree_ne_declenche_jamais():
    """Case vide, zone morte, bande sans autre page : duree=None."""
    sel = Selecteur()
    assert not any(sel.update(3, i * DT, None) for i in range(200))
    assert sel.progression(200 * DT, None) == 0.0


def test_quitter_une_case_vide_est_immediat():
    sel = Selecteur(grace=0.2)
    sel.update(3, 0.0, None)                  # case vide : pas de grâce
    sel.update(1, 0.5, 2.0)
    assert sel.cible == 1 and sel.depuis == pytest.approx(0.5)


def test_progression_bornee_a_un():
    sel = Selecteur()
    sel.update(0, 0.0, 2.0)
    assert sel.progression(0.5, 2.0) == pytest.approx(0.25)
    assert sel.progression(10.0, 2.0) == 1.0


def test_progression_nulle_apres_declenchement():
    sel = Selecteur()
    rejouer(sel, [0] * 60)
    assert sel.progression(3.0, 2.0) == 0.0


def test_grace_modifiable_a_chaud():
    """main.main recopie reglages.tolerance_sortie dans selecteur.grace au rechargement."""
    sel = Selecteur(grace=0.5)
    sequence = [0] * 25 + [None] * 10 + [0] * 60     # sortie de 0,4 s
    assert rejouer(sel, sequence) == pytest.approx(2.0)
    sel.reset()
    sel.grace = 0.1
    t = rejouer(sel, sequence)                        # chrono reparti au retour (1,4 s)
    assert t == pytest.approx(35 * DT + 2.0, abs=DT * 1.01)   # à une image près (arrondis flottants)


def test_sortie_breve_puis_autre_case_pendant_la_grace():
    """Regard qui passe par la marge (None) puis sur une autre case : le chrono de la nouvelle case
    part de son arrivée sur cette case, pas du début de la sortie."""
    sel = Selecteur(grace=0.2)
    sequence = [0] * 25 + [None] * 2 + [1] * 80
    t = rejouer(sel, sequence)
    assert sel.cible == 1
    assert t == pytest.approx(27 * DT + 2.0)


def test_bande_repetee_tolere_un_clignement():
    sel = Selecteur(grace=0.2)
    sequence = ["gauche"] * 20 + [None] * 3 + ["gauche"] * 20
    instants = [i * DT for i, c in enumerate(sequence)
                if sel.update(c, i * DT, None if c is None else 1.0, repeter=c == "gauche")]
    assert instants == pytest.approx([1.0])     # le pic de 0,12 s ne remet pas le chrono à zéro
