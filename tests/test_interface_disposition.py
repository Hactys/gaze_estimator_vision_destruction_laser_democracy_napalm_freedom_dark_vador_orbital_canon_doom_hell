"""Mise en page de la grille (interface.Disposition) : découpage de l'écran en cases, bandes de
défilement et zone morte, et détection de la zone regardée (zone_at). Géométrie pure : pas
d'affichage nécessaire."""
import math
from types import SimpleNamespace

import pytest

pygame = pytest.importorskip("pygame")
from eyetracker.interface import DROITE, GAUCHE, MORTE, Disposition, ease_out, melanger  # noqa: E402

W, H = 1280, 720


def ecran(grille=(2, 2), bandes=7, largeur=22, hauteur=34, aplatissement=0.5):
    return SimpleNamespace(grille=grille, largeur_bandes=bandes,
                           zone_morte=SimpleNamespace(largeur=largeur, hauteur=hauteur,
                                                      aplatissement_haut=aplatissement))


def disp(w=W, h=H, **kw):
    return Disposition(w, h, ecran(**kw))


# --- cases et bandes -------------------------------------------------------------------------
@pytest.mark.parametrize("grille", [(1, 1), (2, 2), (2, 3), (3, 2), (4, 4)])
def test_une_carte_par_case_en_ordre_de_lecture(grille):
    d = disp(grille=grille)
    lignes, colonnes = grille
    assert len(d.cartes) == len(d.segments) == lignes * colonnes
    for i, r in enumerate(d.cartes):
        ligne, col = divmod(i, colonnes)
        if col:
            assert r.left > d.cartes[i - 1].right - 1      # à droite de la précédente
        if ligne:
            assert r.top > d.cartes[i - colonnes].bottom - 1   # sous celle du dessus


@pytest.mark.parametrize("grille", [(1, 1), (2, 3), (4, 4)])
@pytest.mark.parametrize("bandes", [0, 7, 30])
def test_cartes_dans_la_zone_centrale_sans_chevauchement(grille, bandes):
    d = disp(grille=grille, bandes=bandes)
    for i, r in enumerate(d.cartes):
        assert r.w > 0 and r.h > 0
        assert d.zone_centre.contains(r)
        assert r.top >= d.entete                          # l'en-tête reste libre
        assert all(not r.colliderect(b) for b in d.bandes.values())
        assert all(not r.colliderect(autre) for autre in d.cartes[i + 1:])


def test_bandes_de_part_et_d_autre():
    d = disp(bandes=10)
    assert d.bande == 128
    g, dr = d.bandes[GAUCHE], d.bandes[DROITE]
    assert g.right <= d.bande and dr.left >= W - d.bande
    assert g.size == dr.size
    assert g.top == dr.top == d.entete


def test_sans_bandes():
    d = disp(bandes=0)
    assert d.bande == 0 and d.bandes == {}
    assert d.cartes[0].left == d.marge                    # marge entière au bord de l'écran
    assert d.cartes[1].right == W - d.marge
    assert d.zone_at(0, 100) == 0                         # le bord gauche est une case, pas une bande
    assert d.zone_at(W - 1, 100) == 1


def test_marges_et_entete_minimales_sur_petit_ecran():
    d = disp(w=200, h=150)
    assert d.marge == 4 and d.entete == 28


# --- zone regardée ---------------------------------------------------------------------------
def test_zone_at_bandes_zone_morte_et_cases():
    d = disp()
    assert d.zone_at(0, H / 2) == GAUCHE
    assert d.zone_at(d.bande - 1, 10) == GAUCHE
    assert d.zone_at(W - d.bande, H / 2) == DROITE
    assert d.zone_at(W - 1, H - 1) == DROITE
    assert d.zone_at(W / 2, H / 2) == MORTE
    assert d.zone_at(d.bande + 1, 1) == 0                 # l'en-tête compte pour la première ligne
    assert d.zone_at(W - d.bande - 1, 1) == 1
    assert d.zone_at(d.bande + 1, H - 1) == 2
    assert d.zone_at(W - d.bande - 1, H - 1) == 3


def test_zone_at_coherente_avec_les_cartes():
    """Tout point d'une carte (hors zone morte) est détecté comme cette case."""
    d = disp(grille=(3, 4))
    for i, r in enumerate(d.cartes):
        for fx in (0.05, 0.5, 0.95):
            for fy in (0.05, 0.5, 0.95):
                x, y = r.x + fx * r.w, r.y + fy * r.h
                if not d.dans_zone_morte(x, y):
                    assert d.zone_at(x, y) == i, (i, x, y)


def test_zone_at_entre_deux_cartes_va_a_la_plus_proche_colonne():
    d = disp(grille=(1, 2), largeur=0)
    milieu = d.bande + d.cw                               # frontière entre les colonnes
    assert d.zone_at(milieu - 1, H / 2) == 0
    assert d.zone_at(milieu + 1, H / 2) == 1


# --- zone morte ------------------------------------------------------------------------------
def test_zone_morte_desactivee():
    d = disp(largeur=0)
    assert not d.dans_zone_morte(W / 2, H / 2)
    assert d.zone_at(W / 2, H / 2) != MORTE
    assert all(seg == (r.top, r.bottom) for seg, r in zip(d.segments, d.cartes))


def test_zone_morte_bas_ellipse_haut_aplati():
    rond, plat = disp(aplatissement=0.0), disp(aplatissement=1.0)
    a, b = rond.a, rond.b
    coin_haut = (W / 2 + 0.85 * a, H / 2 - 0.85 * b)       # hors de l'ellipse (0,72 + 0,72 > 1)
    coin_bas = (W / 2 + 0.85 * a, H / 2 + 0.85 * b)
    assert not rond.dans_zone_morte(*coin_haut)
    assert plat.dans_zone_morte(*coin_haut)               # le haut aplati englobe le coin
    assert not rond.dans_zone_morte(*coin_bas) and not plat.dans_zone_morte(*coin_bas)


def test_zone_morte_dimensions():
    d = disp(largeur=20, hauteur=40)
    assert d.a == pytest.approx(0.10 * W) and d.b == pytest.approx(0.20 * H)
    assert d.dans_zone_morte(W / 2 + d.a - 1, H / 2)
    assert not d.dans_zone_morte(W / 2 + d.a + 1, H / 2)
    assert d.dans_zone_morte(W / 2, H / 2 - d.b + 1)
    assert not d.dans_zone_morte(W / 2, H / 2 + d.b + 1)
    assert d.dans_zone_morte(W / 2 + d.a + 5, H / 2, marge=10)   # marge autour de la zone


@pytest.mark.parametrize("aplatissement", [0.0, 0.5, 1.0])
def test_contour_sur_la_frontiere(aplatissement):
    d = disp(aplatissement=aplatissement)
    pts = d.contour_zone_morte(pas=36)
    assert len(pts) == 36
    for x, y in pts:
        dx, dy = x - d.cx, y - d.cy
        assert d.dans_zone_morte(d.cx + 0.98 * dx, d.cy + 0.98 * dy)
        assert not d.dans_zone_morte(d.cx + 1.02 * dx, d.cy + 1.02 * dy)


def test_segment_visible_evite_la_zone_morte():
    """Grille 3x3 : la case centrale est coupée par la zone morte ; son contenu est centré sur le
    plus grand morceau visible (au-dessus ou au-dessous)."""
    d = disp(grille=(3, 3), largeur=30, hauteur=16)
    for i, (r, (y0, y1)) in enumerate(zip(d.cartes, d.segments)):
        assert r.top <= y0 < y1 <= r.bottom
        for f in (0.01, 0.5, 0.99):
            assert not d.dans_zone_morte(r.centerx, y0 + f * (y1 - y0), marge=d.marge - 1), i
    centre = d.cartes[4]
    assert d.segments[4] != (centre.top, centre.bottom)
    assert d.segments[0] == (d.cartes[0].top, d.cartes[0].bottom)   # coin : non masqué


def test_carte_entierement_masquee_contenu_sous_la_zone_morte():
    """Zone morte plus haute que la case centrale (grille 3x3 et réglages par défaut) : aucun
    morceau n'est visible ; le contenu est alors centré dans la zone morte, qui le cache."""
    for kw in ({}, dict(largeur=30, hauteur=50)):
        d = disp(grille=(3, 3), **kw)
        y0, y1 = d.segments[4]
        assert y1 <= y0                                   # intervalle vide
        assert d.dans_zone_morte(d.cartes[4].centerx, (y0 + y1) / 2, marge=d.marge)


# --- utilitaires -----------------------------------------------------------------------------
def test_melanger_et_ease_out():
    assert melanger((0, 0, 0), (200, 100, 50), 0) == (0, 0, 0)
    assert melanger((0, 0, 0), (200, 100, 50), 1) == (200, 100, 50)
    assert melanger((0, 0, 0), (200, 100, 50), 0.5) == (100, 50, 25)
    assert ease_out(0) == 0 and ease_out(1) == 1
    assert ease_out(0.5) == pytest.approx(0.875)
    valeurs = [ease_out(k / 10) for k in range(11)]
    assert valeurs == sorted(valeurs) and math.isclose(valeurs[-1], 1)
