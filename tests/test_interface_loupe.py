"""Loupe du regard (réglage ecran.loupe) : les cases et les bandes latérales proches du regard
grossissent, les autres rétrécissent (déformation « fisheye » de Sarkar et Brown, appliquée
séparément aux colonnes, bandes comprises, et aux lignes). Géométrie pure (interface.loupe, Disposition.deformer), rendu sur un affichage factice, et
boucle principale en mode souris."""
import pytest

pygame = pytest.importorskip("pygame")
from eyetracker import config  # noqa: E402
from eyetracker.interface import DROITE, GAUCHE, MORTE, Disposition, Rendu, loupe  # noqa: E402

W, H = 1200, 800


def ecran(**kw):
    return config.valider({"ecran": kw}, "config.yaml").ecran


def disposition(**kw):
    kw.setdefault("grille", "3x4")
    kw.setdefault("zone_morte", {"largeur": 0, "hauteur": 0})
    return Disposition(W, H, ecran(**kw))


# --- fonction de déformation -----------------------------------------------------------------
@pytest.mark.parametrize("p", [0.0, 10.0, 37.5, 100.0])
def test_loupe_garde_les_bords_et_le_foyer(p):
    for g in (0.5, 1.0, 3.0):
        assert loupe(0.0, p, 0.0, 100.0, g) == pytest.approx(0.0)
        assert loupe(100.0, p, 0.0, 100.0, g) == pytest.approx(100.0)
        assert loupe(p, p, 0.0, 100.0, g) == pytest.approx(p)


def test_loupe_croissante_et_ecarte_les_points_proches_du_foyer():
    xs = [loupe(x, 40.0, 0.0, 100.0, 2.0) for x in range(101)]
    assert all(b > a for a, b in zip(xs, xs[1:]))
    assert xs[45] - xs[35] > 10 * 2                       # près du foyer : grossi (×3 au foyer)
    assert xs[100] - xs[90] < 10                          # loin du foyer : rétréci


def test_loupe_nulle_ne_deforme_rien():
    assert [loupe(x, 30.0, 0.0, 100.0, 0.0) for x in (0, 12.5, 77)] == [0, 12.5, 77]


def test_loupe_foyer_hors_intervalle_est_ramene_au_bord():
    assert loupe(50.0, -20.0, 0.0, 100.0, 1.0) == pytest.approx(loupe(50.0, 0.0, 0.0, 100.0, 1.0))
    assert loupe(50.0, 500.0, 0.0, 100.0, 1.0) == pytest.approx(loupe(50.0, 100.0, 0.0, 100.0, 1.0))


# --- Disposition.deformer --------------------------------------------------------------------
def test_sans_deformation_disposition_inchangee():
    d = disposition()
    base = [r.copy() for r in d.cartes]
    assert not d.deforme
    assert d.deformer((300, 200), 0.0) is False            # loupe nulle : rien ne change
    assert d.deformer(None, 2.0) is False                  # pas de foyer : rien ne change
    assert d.cartes == base and not d.deforme
    assert all(e == 1.0 for e in d.echelles)


def test_la_case_regardee_grossit_et_les_autres_retrecissent():
    d = disposition()
    base = [r.copy() for r in d.cartes]
    foyer = base[5].center                                  # 2e ligne, 2e colonne
    assert d.deformer(foyer, 1.5) is True
    assert d.deforme
    assert d.cartes[5].w > base[5].w * 1.3 and d.cartes[5].h > base[5].h * 1.3
    assert d.cartes[11].w < base[11].w and d.cartes[11].h < base[11].h   # coin opposé
    assert d.echelles[5] > 1 > d.echelles[11]
    assert d.cartes[5].collidepoint(foyer)                  # le foyer reste dans sa case


def test_cases_et_bandes_deformees_disjointes_et_dans_l_ecran():
    d = disposition(largeur_bandes=10)
    ecran_ = pygame.Rect(0, 0, W, H)
    for foyer in [(5, 400), (d.bande + 5, 5), (W / 2, H / 2), (W - d.bande - 1, H - 1), (700, 333), (W - 1, 9)]:
        d.deformer(foyer, 3.0)
        zones = d.cartes + list(d.bandes.values())
        for i, r in enumerate(zones):
            assert r.w > 0 and r.h > 0
            assert ecran_.contains(r) and r.top >= d.entete
            assert all(not r.colliderect(autre) for autre in zones[i + 1:])
        assert d.zone_centre.left == d.bandes[GAUCHE].right + d.marge // 2
        assert d.zone_centre.right == d.bandes[DROITE].left - d.marge // 2
        # la grille reste rangée : même ligne -> même hauteur, même colonne -> même largeur
        assert len({r.top for r in d.cartes[4:8]}) == 1
        assert len({r.left for r in d.cartes[1::4]}) == 1


def test_zone_at_suit_les_cases_deformees():
    d = disposition(largeur_bandes=8)
    d.deformer((420, 610), 2.0)
    for i, r in enumerate(d.cartes):
        for x in (r.left + 1, r.centerx, r.right - 2):
            for y in (r.top + 1, r.centery, r.bottom - 2):
                assert d.zone_at(x, y) == i, (i, x, y)


def test_le_foyer_designe_la_meme_case_avec_ou_sans_loupe():
    """Le foyer est un point fixe de la déformation : regarder un point sans bouger le désigne
    toujours de la même façon."""
    d = disposition()
    for foyer in [(150, 100), (601, 399), (1000, 700), (333, 555)]:
        d.deformer(None, 0.0)
        avant = d.zone_at(*foyer)
        d.deformer(foyer, 2.5)
        assert d.zone_at(*foyer) == avant


def test_retour_a_la_disposition_de_base():
    d = disposition()
    base = [r.copy() for r in d.cartes]
    d.deformer((200, 150), 2.0)
    assert d.deformer(None, 2.0) is True
    assert d.cartes == base and not d.deforme


def test_deformer_sans_changement_renvoie_faux():
    d = disposition()
    assert d.deformer((500, 300), 1.0) is True
    assert d.deformer((500, 300), 1.0) is False
    assert d.deformer((500.2, 300.1), 1.0) is False         # même grille au pixel près


def test_zone_morte_fixe():
    d = disposition(zone_morte={"largeur": 20, "hauteur": 30}, largeur_bandes=10)
    contour = d.contour_zone_morte()
    d.deformer((d.bande + 10, 100), 3.0)
    assert d.contour_zone_morte() == contour
    assert d.zone_at(W / 2, H / 2) == MORTE


@pytest.mark.parametrize("cote", [GAUCHE, DROITE])
def test_la_bande_regardee_grossit(cote):
    d = disposition(largeur_bandes=8)
    base = {k: r.copy() for k, r in d.bandes.items()}
    autre = DROITE if cote == GAUCHE else GAUCHE
    foyer = base[cote].center
    assert d.deformer(foyer, 2.0) is True
    assert d.bandes[cote].w > base[cote].w * 1.5
    assert d.bandes[autre].w < base[autre].w
    assert d.bandes[cote].top == base[cote].top and d.bandes[cote].h == base[cote].h   # hauteur inchangée
    assert d.zone_at(*foyer) == cote                     # le foyer reste dans sa bande


def test_regarder_le_centre_retrecit_les_bandes():
    d = disposition(largeur_bandes=8)
    base = {k: r.w for k, r in d.bandes.items()}
    d.deformer((W / 2, H / 2), 2.0)
    assert all(d.bandes[k].w < base[k] for k in base)
    assert all(d.bandes[k].w > 0 for k in base)


def test_zone_at_suit_les_bandes_deformees():
    d = disposition(largeur_bandes=8)
    d.deformer((30, 300), 2.0)
    gauche, droite = d.bandes[GAUCHE], d.bandes[DROITE]
    assert d.zone_at(gauche.right - 1, 300) == GAUCHE
    assert d.zone_at(gauche.right + d.marge, 300) == 4      # juste après : première colonne
    assert d.zone_at(droite.left + 1, 300) == DROITE
    assert d.zone_at(droite.left - d.marge, 300) == 7


def test_sans_bandes_la_loupe_marche_toujours():
    d = disposition(largeur_bandes=0)
    d.deformer((10, 10), 2.0)
    assert d.bandes == {}
    assert d.cartes[0].left == d.marge and d.cartes[3].right == W - d.marge
    assert d.zone_at(0, 100) == 0 and d.zone_at(W - 1, 100) == 3


def test_segments_recalcules_avec_la_zone_morte():
    d = disposition(grille="2x2", zone_morte={"largeur": 30, "hauteur": 40})
    d.deformer(d.cartes[0].center, 2.0)
    for r, (y0, y1) in zip(d.cartes, d.segments):
        assert r.top <= y0 < y1 <= r.bottom


# --- rendu -----------------------------------------------------------------------------------
@pytest.fixture
def affichage(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    pygame.init()
    yield pygame.display.set_mode((W, H))
    pygame.quit()


def bouton(texte, **kw):
    return config.Bouton(texte, [("afficher", [texte])], **kw)


def dessiner(r, boutons, **kw):
    args = dict(menu="principal", page=0, npages=1, boutons=boutons, fil="Accueil", statut=None, survol=None,
                progression=0.0, curseur=None, regard_ok=True)
    args.update(kw)
    r.dessiner(**args)


def pixel(surface, xy):
    return tuple(surface.get_at(tuple(map(int, xy))))[:3]


def test_rendu_dessine_les_cases_deformees(affichage):
    r = Rendu(config.valider({"ecran": {"grille": "2x2", "animations": False,
                                        "zone_morte": {"largeur": 0, "hauteur": 0}}}, "config.yaml"))
    r.construire(affichage)
    boutons = [bouton("A", couleur=(230, 40, 40)), None, None, None]
    base0, base1 = r.d.cartes[0].copy(), r.d.cartes[1].copy()
    point = (base1.left + 20, base0.centery)                # dans la case 1 sans loupe
    dessiner(r, boutons)
    couleur_vide = pixel(affichage, point)
    r.d.deformer(base0.center, 2.0)
    assert r.d.cartes[0].collidepoint(point)               # la case 0 a grandi jusque-là
    dessiner(r, boutons, survol=0)
    assert pixel(affichage, point) != couleur_vide
    assert pixel(affichage, point) == pixel(affichage, (r.d.cartes[0].left + 30, r.d.cartes[0].centery))


def test_rendu_texte_plus_grand_dans_la_case_grossie(affichage):
    r = Rendu(config.valider({"ecran": {"grille": "2x2"}}, "config.yaml"))
    r.construire(affichage)
    tailles = []
    original = r.texte

    def espion(s, taille, couleur):
        tailles.append(taille)
        return original(s, taille, couleur)

    r.texte = espion
    dessiner(r, [bouton("Bonjour"), None, None, None])
    base = max(tailles)
    tailles.clear()
    r.d.deformer(r.d.cartes[0].center, 2.0)
    dessiner(r, [bouton("Bonjour"), None, None, None])
    assert max(tailles) > base


def test_rendu_dessine_les_bandes_deformees(affichage):
    r = Rendu(config.valider({"ecran": {"grille": "2x2", "animations": False, "largeur_bandes": 8}}, "config.yaml"))
    r.construire(affichage)
    base = r.d.bandes[GAUCHE].copy()
    r.d.deformer(base.center, 2.0)
    grande = r.d.bandes[GAUCHE]
    assert grande.w > base.w
    dessiner(r, [None] * 4, npages=2, survol=GAUCHE)
    point = (base.right + 5, base.centery)                 # hors de la bande sans loupe
    assert grande.collidepoint(point)
    assert pixel(affichage, point) == pixel(affichage, (grande.left + 5, grande.centery))
    assert r._bande(GAUCHE, "survol").get_size() == grande.size


def test_glisser_fige_la_page_deformee(affichage):
    r = Rendu(config.valider({"ecran": {"grille": "2x2"}}, "config.yaml"))
    r.construire(affichage)
    r.d.deformer((100, 100), 2.0)
    dessiner(r, [bouton("A"), None, None, None])
    r.glisser(1)
    ancienne = r.anim[0]
    copie = ancienne.copy()
    r.d.deformer((1100, 700), 2.0)
    dessiner(r, [None, bouton("B"), None, None], page=1, npages=2)
    assert ancienne is not r.page_affichee
    assert pygame.image.tobytes(ancienne, "RGB") == pygame.image.tobytes(copie, "RGB")


# --- configuration ---------------------------------------------------------------------------
def test_reglage_loupe_par_defaut_et_bornes():
    assert config.valider({}, "config.yaml").ecran.loupe == 0
    assert config.valider({"ecran": {"loupe": 1.5}}, "config.yaml").ecran.loupe == 1.5
    with pytest.raises(config.ErreurConfig, match="ecran.loupe"):
        config.valider({"ecran": {"loupe": -1}}, "config.yaml")
    with pytest.raises(config.ErreurConfig, match="ecran.loupe"):
        config.valider({"ecran": {"loupe": 50}}, "config.yaml")

