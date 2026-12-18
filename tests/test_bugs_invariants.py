"""Bugs trouvés par la vérification des invariants (voir docs/INVARIANTS.md sur master)."""
from types import SimpleNamespace

import pytest

from eyetracker.interface import Disposition


def disposition(w, h, lignes, colonnes, bandes):
    ecran = SimpleNamespace(grille=(lignes, colonnes), largeur_bandes=bandes,
                            zone_morte=SimpleNamespace(largeur=22, hauteur=34, aplatissement_haut=0.5))
    return Disposition(w, h, ecran)


@pytest.mark.xfail(strict=True, reason="bug #21: une bande trop étroite est forcée à 1 px et chevauche "
                                       "la carte de la colonne 0")
def test_bande_tres_etroite_ne_chevauche_pas_la_carte():
    """largeur_bandes: 1 est accepté : la bande ne doit pas recouvrir une case."""
    d = disposition(320, 240, 1, 1, 1)
    d.deformer((319.0, 0.0), 1.0)
    assert not d.cartes[0].colliderect(d.bandes["gauche"])


@pytest.mark.xfail(strict=True, reason="bug #31: avec une loupe forte et le regard en bas, la ligne 0 "
                                       "passe sous l'en-tête (carte de 1 px, zone de détection cachée)")
def test_loupe_ne_cache_pas_la_premiere_ligne_sous_l_en_tete():
    """La zone de détection de la ligne 0 doit dépasser de l'en-tête, et sa carte rester visible."""
    d = disposition(1280, 720, 4, 3, 7)
    d.deformer((640.0, 719.0), 5.0)
    assert d.ys[1] > d.entete
    assert not d.cartes[0].colliderect(d.cartes[3])
