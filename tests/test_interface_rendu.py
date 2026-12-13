"""Rendu pygame de l'interface (interface.Rendu), sur un affichage factice (SDL_VIDEODRIVER=dummy) :
construction, dessin d'une page, survol, messages, animations, mode safe, calibration, caches."""
import pytest

pygame = pytest.importorskip("pygame")
from eyetracker import config  # noqa: E402
from eyetracker.interface import DROITE, GAUCHE, THEMES, Rendu  # noqa: E402

W, H = 800, 480


@pytest.fixture
def affichage(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    pygame.init()
    yield pygame.display.set_mode((W, H))
    pygame.quit()


def cfg(**ecran):
    """Configuration validée par l'application, avec des réglages « ecran » modifiés."""
    return config.valider({"ecran": ecran} if ecran else {}, "config.yaml")


@pytest.fixture
def rendu(affichage):
    r = Rendu(cfg(animations=False))
    r.construire(affichage)
    return r


def bouton(texte="Oui", **kw):
    return config.Bouton(texte, [("afficher", [texte])], **kw)


def page(*boutons, taille=4):
    return list(boutons) + [None] * (taille - len(boutons))


def dessiner(r, boutons, **kw):
    args = dict(menu="principal", page=0, npages=1, boutons=boutons, fil="Accueil", statut=None, survol=None,
                progression=0.0, curseur=None, regard_ok=True)
    args.update(kw)
    r.dessiner(**args)


def pixel(surface, xy):
    return tuple(surface.get_at(tuple(map(int, xy))))[:3]


# --- construction ----------------------------------------------------------------------------
@pytest.mark.parametrize("theme", sorted(THEMES))
def test_construire_prepare_le_fond_et_les_sprites(affichage, theme):
    r = Rendu(cfg(theme=theme))
    r.construire(affichage)
    assert r.t is THEMES[theme]
    assert (r.d.w, r.d.h) == (W, H)
    assert set(r.bandes) == {GAUCHE, DROITE}
    assert set(r.bandes[GAUCHE]) == {"normal", "survol", "inactif"}
    assert r.sprite_morte is not None
    assert r.tout and r.toast is None and r.anim is None


def test_construire_sans_bandes_ni_zone_morte(affichage):
    r = Rendu(cfg(largeur_bandes=0, zone_morte={"largeur": 0}))
    r.construire(affichage)
    assert r.bandes == {} and r.sprite_morte is None
    dessiner(r, page(bouton()), survol=0, curseur=(10, 10), progression=0.5)


def test_reconstruire_a_une_autre_taille(affichage):
    r = Rendu(cfg())
    r.construire(affichage)
    r.construire(pygame.Surface((400, 300)))
    assert (r.d.w, r.d.h) == (400, 300)
    assert r.fond.get_size() == (400, 300)


# --- dessin d'une page -----------------------------------------------------------------------
def test_page_dessine_les_cartes_et_la_couleur_des_boutons(rendu, affichage):
    rouge = (229, 72, 77)
    dessiner(rendu, page(bouton("A", couleur=rouge), None, bouton("C")))
    d = rendu.d
    vide, coloree = d.cartes[1], d.cartes[0]
    coin = (coloree.left + 12, coloree.top + 12)
    assert pixel(affichage, coin) != rendu.t["fond"]      # carte remplie
    assert pixel(affichage, coin)[0] > pixel(affichage, (d.cartes[2].left + 12, d.cartes[2].top + 12))[0]
    assert pixel(affichage, (vide.left + 12, vide.top + 12)) == rendu.t["fond"]   # case vide : contour seul


def test_cache_des_pages_et_du_fond(rendu):
    boutons = page(bouton())
    dessiner(rendu, boutons)
    fond = rendu.cle_fond
    dessiner(rendu, boutons)
    assert rendu.cle_fond == fond and not rendu.tout
    assert len(rendu._pages) == 1
    dessiner(rendu, boutons, page=1, npages=2)
    assert len(rendu._pages) == 2 and rendu.cle_fond != fond


def test_survol_d_une_case_et_d_une_bande(rendu, affichage):
    boutons = page(bouton("A"), bouton("B"))
    dessiner(rendu, boutons)
    r = rendu.d.cartes[0]
    avant = pixel(affichage, (r.left + 3, r.centery))
    dessiner(rendu, boutons, survol=0)
    assert pixel(affichage, (r.left + 3, r.centery)) != avant          # contour d'accent
    assert (rendu.cle_page, 0) in rendu._survols
    dessiner(rendu, boutons, survol=3)                                 # case vide : rien de spécial
    b = rendu.d.bandes[DROITE]
    dessiner(rendu, boutons, npages=2)
    avant = pixel(affichage, b.center)
    dessiner(rendu, boutons, npages=2, survol=DROITE)
    assert pixel(affichage, b.center) != avant or pixel(affichage, (b.x + 3, b.y + 3)) != avant


def test_bande_inactive_si_une_seule_page(rendu):
    dessiner(rendu, page(bouton()), npages=1)
    b = rendu.d.bandes[GAUCHE]
    assert pixel(rendu.fond, (b.centerx, b.top + 20)) == rendu.t["fond"]   # pas de fond de carte
    dessiner(rendu, page(bouton()), npages=3)
    assert pixel(rendu.fond, (b.centerx, b.top + 20)) == rendu.t["carte"]


def test_curseur_anneau_et_pop(rendu, affichage):
    import time
    boutons = page(bouton())
    x, y = rendu.d.cartes[0].center
    dessiner(rendu, boutons, curseur=(x, y), progression=0.6, pop=((x, y), time.monotonic()),
             couleur_anneau=(255, 0, 0))
    assert pixel(affichage, (x, y)) == (255, 255, 255)       # cœur du curseur
    dessiner(rendu, boutons, curseur=(x, y), regard_ok=False)
    assert pixel(affichage, (x, y)) == rendu.t["texte_doux"]  # curseur « regard perdu »


def test_texte_long_reduit_sans_deborder(rendu):
    long = "Un texte vraiment très long qui ne tient pas sur une seule ligne de la carte " * 3
    dessiner(rendu, page(bouton(long), bouton("Mot" * 40)))


def test_couper_en_lignes(rendu):
    pol = rendu.police(20)
    lignes = Rendu._couper(pol, "un deux trois quatre cinq six sept", pol.size("un deux trois")[0])
    assert " ".join(lignes) == "un deux trois quatre cinq six sept"
    assert all(pol.size(li)[0] <= pol.size("un deux trois")[0] for li in lignes)
    assert Rendu._couper(pol, "a\nb", 1000) == ["a", "b"]                # retour à la ligne explicite
    assert Rendu._couper(pol, "anticonstitutionnellement", 10) == ["anticonstitutionnellement"]


def test_icone_mise_a_l_echelle(rendu, tmp_path):
    chemin = tmp_path / "icone.png"
    img = pygame.Surface((40, 20))
    img.fill((0, 200, 0))
    pygame.image.save(img, str(chemin))
    assert rendu.icone(str(chemin), 30).get_size() == (30, 15)
    assert rendu.icone(str(chemin), 30) is rendu.icone(str(chemin), 30.4)   # cache
    dessiner(rendu, page(bouton("Vert", icone=str(chemin)), bouton("", icone=str(chemin))))


def test_cache_des_textes_borne(rendu):
    for i in range(450):
        rendu.texte(str(i), 12, (255, 255, 255))
    assert len(rendu._textes) <= 401


def test_centres_des_cases(affichage):
    r = Rendu(cfg(), centres=True)
    r.construire(affichage)
    dessiner(r, page(bouton("")))
    assert pixel(affichage, r.d.cartes[0].center) != pixel(affichage, (r.d.cartes[0].left + 12,
                                                                       r.d.cartes[0].top + 12))


# --- messages --------------------------------------------------------------------------------
def test_message_duree_par_defaut_et_lignes(rendu):
    rendu.message("Bonjour")
    surf, rect, t0, duree = rendu.toast
    assert duree == rendu.cfg.reglages.duree_message
    assert rect.centerx == W // 2 and rect.bottom < H
    hauteur_une_ligne = surf.get_height()
    rendu.message("ligne 1\nligne 2\nligne 3", duree=8)
    surf, rect, t0, duree = rendu.toast
    assert duree == 8
    assert surf.get_height() > 2 * hauteur_une_ligne - 10


def test_message_expire(rendu):
    rendu.message("Bonjour", duree=0)
    dessiner(rendu, page())
    assert rendu.toast is None


def test_message_affiche_pendant_sa_duree(rendu):
    rendu.message("Bonjour", duree=10)
    dessiner(rendu, page())
    assert rendu.toast is not None


# --- animations ------------------------------------------------------------------------------
def test_glisser_sans_animations(rendu):
    dessiner(rendu, page())
    rendu.glisser(1)
    assert rendu.anim is None


def test_glisser_avec_animations(affichage):
    r = Rendu(cfg(animations=True))
    r.construire(affichage)
    r.glisser(1)
    assert r.anim is None                                 # aucune page encore affichée
    dessiner(r, page(bouton("A")), npages=2)
    r.glisser(1)
    ancienne, sens, _ = r.anim
    assert sens == 1 and ancienne is r.page_affichee
    dessiner(r, page(bouton("B")), page=1, npages=2, survol=0)   # pendant le glissement
    assert r.anim is not None
    r.anim = (ancienne, 1, 0.0)                            # animation terminée depuis longtemps
    dessiner(r, page(bouton("B")), page=1, npages=2)
    assert r.anim is None


# --- mode safe et calibration ----------------------------------------------------------------
def test_mode_safe_dessine_une_seule_fois(rendu, monkeypatch):
    dessiner(rendu, page(bouton()))
    rendu.message("x", duree=10)
    flips = []
    monkeypatch.setattr(pygame.display, "flip", lambda: flips.append(1))
    rendu.dessiner_safe()
    rendu.dessiner_safe()
    assert len(flips) == 1
    assert rendu.voile and rendu.tout and rendu.toast is None
    dessiner(rendu, page(bouton()))
    assert not rendu.voile                                # la première image normale redessine tout


def test_mode_safe_yeux_redessine_si_le_motif_change(rendu, monkeypatch):
    dessiner(rendu, page(bouton()))
    textes, flips = [], []
    vrai_texte = rendu.texte
    monkeypatch.setattr(rendu, "texte", lambda t, *a: textes.append(t) or vrai_texte(t, *a))
    monkeypatch.setattr(pygame.display, "flip", lambda: flips.append(1))
    rendu.dessiner_safe()                                 # regard hors de l'écran
    rendu.dessiner_safe(yeux=True)                        # puis yeux fermés : autre consigne
    rendu.dessiner_safe(yeux=True)
    assert len(flips) == 2
    assert any("clin" in t for t in textes)               # la consigne de sortie est affichée
    assert rendu.voile


@pytest.mark.parametrize("etat", [
    None,
    ((0.5, 0.5), 0.3, True, 1, 9),
    ((0.1, 0.9), 1.0, False, 9, 9, ("Bouge doucement la tête", "")),
])
def test_dessiner_calibration(rendu, affichage, etat):
    rendu.anim = ("x", 1, 0.0)
    rendu.dessiner_calibration(etat)
    assert rendu.tout and rendu.anim is None
    if etat is not None:
        (tx, ty), *_ = etat
        assert pixel(affichage, (round(tx * W), round(ty * H))) == rendu.t["texte"]   # point visé


def test_camera_vignette(rendu):
    np = pytest.importorskip("numpy")
    image = np.zeros((120, 160, 3), np.uint8)
    rect = rendu._camera(image, 1)
    assert rect.left == rendu.d.marge and rect.bottom == H - rendu.d.marge
    surf = rendu.cam[0]
    assert rendu._camera(image, 1) == rect and rendu.cam[0] is surf   # même image : pas reconvertie
    assert rendu._camera(None, 2) == rect                              # pas d'image neuve : la dernière
    vierge = Rendu(rendu.cfg)
    vierge.construire(rendu.ecran)
    assert vierge._camera(None, 0).size == (0, 0)
    dessiner(rendu, page(), camera=(image, 3))


def test_entete_statut_et_qualite(rendu):
    dessiner(rendu, page(), statut="Non calibré · touche C", qualite="Visage perdu")
    alerte = rendu.t["alerte"]
    cy = rendu.d.entete // 2
    assert any(pixel(rendu.fond, (x, cy)) == alerte for x in range(W // 2, W))


def test_caches_des_pages_et_survols_bornes(rendu):
    boutons = page(bouton())
    for i in range(30):
        dessiner(rendu, boutons, menu=f"m{i}", survol=0)
    assert len(rendu._pages) <= 25 and len(rendu._survols) <= 49
    for i in range(60):
        rendu._survol((f"m{i}", 0), 0, boutons[0])
    assert len(rendu._survols) <= 49
