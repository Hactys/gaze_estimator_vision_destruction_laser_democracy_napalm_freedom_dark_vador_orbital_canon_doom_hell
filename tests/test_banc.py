"""Banc de mesure : protocole, outils statistiques, et analyse validée sur un tracker simulé dont on
connaît les défauts (biais, retard, sensibilité à la tête...)."""
import math

import pytest

pytest.importorskip("pygame")
from eyetracker.banc import protocole  # noqa: E402
from eyetracker.banc.protocole import CENTRE, Unites  # noqa: E402

W, H = 1920, 1080
DISP = {"grille": [2, 2], "largeur_bandes": 12, "zone_morte": {"largeur": 30, "hauteur": 40, "aplatissement_haut": 0}}


def phases():
    return protocole.construire(W, H, DISP, 2.0)


# --- protocole ----------------------------------------------------------------------------------
def test_protocole_court():
    ph = phases()
    assert [p.nom for p in ph] == ["fixation", "poursuite", "tete", "selection"]
    assert protocole.duree_totale(ph) <= 120  # + calibration : moins de 3 minutes


def test_fixations_centre_debut_milieu_fin_et_hors_grille_de_calibration():
    fix = phases()[0].essais
    assert [e.cible for e in fix].count(CENTRE) == 3
    assert fix[0].cible == fix[-1].cible == CENTRE
    calib = {0.05, 0.35, 0.65, 0.95}
    assert all(e.cible[0] not in calib and e.cible[1] not in calib for e in fix)


def test_selection_vise_les_vraies_cases_sans_repetition():
    sel = phases()[3].essais
    zones = [e.zone for e in sel]
    assert sorted(z for z in zones if isinstance(z, int)) == [0, 0, 1, 1, 2, 2, 3, 3]
    assert {"gauche", "droite"} <= set(zones)
    assert all(a != b for a, b in zip(zones, zones[1:]))


def test_ordre_reproductible():
    assert [e.cible for e in phases()[0].essais] == [e.cible for e in phases()[0].essais]


def test_trajectoire_immobile_puis_mouvement():
    tr = phases()[1].essais[0].trajectoire
    assert protocole.position_trajectoire(tr, 0.0) == protocole.position_trajectoire(tr, tr["depart"])
    assert protocole.position_trajectoire(tr, tr["depart"] + 1) != protocole.position_trajectoire(tr, 0.0)


# --- unités et statistiques ---------------------------------------------------------------------
def test_unites():
    u = Unites(1920, 1080, largeur_cm=34.56, distance_cm=60)
    assert u.cm(1920) == pytest.approx(34.56)
    assert u.deg(u.px_depuis_deg(2.0)) == pytest.approx(2.0)
    assert u.deg(55.56 * 60 * math.tan(math.radians(0.5)) * 2) == pytest.approx(1.0, rel=1e-3)
    assert Unites(100, 100).texte(12.0) == "12 px"
