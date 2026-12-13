"""Navigation entre menus (main.Navigation) : pile des menus ouverts, pages fixes complétées par du
vide, défilement circulaire, fil d'Ariane et rechargement de la configuration à chaud."""
import pytest

pytest.importorskip("pygame")
from eyetracker.main import Navigation  # noqa: E402

MENUS = {
    "principal": list("abcde"),          # 5 boutons : 2 pages de 4
    "Raccourcis": list("xy"),
    "Sous": list("123456789"),           # 9 boutons : 3 pages de 4
    "Vide": [],
}


def nav(menus=None, taille_page=4):
    return Navigation(dict(menus or MENUS), taille_page)


def test_demarre_sur_principal_page_0():
    n = nav()
    assert (n.menu, n.page) == ("principal", 0)
    assert n.pile == [["principal", 0]]


@pytest.mark.parametrize("menu, taille_page, npages", [
    ("principal", 4, 2), ("principal", 5, 1), ("principal", 1, 5),
    ("Raccourcis", 4, 1), ("Sous", 4, 3), ("Vide", 4, 1),   # un menu vide a quand même une page
])
def test_nombre_de_pages(menu, taille_page, npages):
    n = nav(taille_page=taille_page)
    n.ouvrir(menu)
    assert n.npages == npages


def test_boutons_page_fixe_completee_par_du_vide():
    n = nav()
    assert n.boutons() == ["a", "b", "c", "d"]
    n.defiler(1)
    assert n.boutons() == ["e", None, None, None]
    n.ouvrir("Vide")
    assert n.boutons() == [None] * 4


def test_defilement_circulaire_dans_les_deux_sens():
    n = nav()
    n.ouvrir("Sous")
    pages = []
    for _ in range(4):
        n.defiler(1)
        pages.append(n.page)
    assert pages == [1, 2, 0, 1]
    n.defiler(-1)
    n.defiler(-1)
    assert n.page == 2                    # 1 -> 0 -> 2 (retour à la dernière page)


def test_defiler_sur_une_seule_page_reste_en_place():
    n = nav()
    n.ouvrir("Raccourcis")
    n.defiler(1)
    n.defiler(-1)
    assert n.page == 0


def test_chaque_menu_garde_sa_page():
    n = nav()
    n.defiler(1)                          # principal, page 1
    n.ouvrir("Sous")
    assert n.page == 0                    # un menu s'ouvre toujours sur sa première page
    n.defiler(1)
    n.defiler(1)
    n.retour()
    assert (n.menu, n.page) == ("principal", 1)


def test_ouvrir_un_menu_inconnu_est_ignore():
    """Un « ouvrir » en attente peut viser un menu supprimé au rechargement."""
    n = nav()
    n.ouvrir("Supprimé")
    assert n.pile == [["principal", 0]]


def test_retour_ne_sort_jamais_du_menu_principal():
    n = nav()
    n.retour()
    assert n.menu == "principal"
    n.ouvrir("Raccourcis")
    n.ouvrir("Sous")
    n.retour()
    assert n.menu == "Raccourcis"
    n.retour()
    n.retour()
    assert n.pile == [["principal", 0]]


def test_accueil_vide_la_pile_et_garde_la_page_du_principal():
    n = nav()
    n.defiler(1)
    n.ouvrir("Raccourcis")
    n.ouvrir("Sous")
    n.accueil()
    assert n.pile == [["principal", 1]]


def test_fil_d_ariane():
    n = nav()
    assert n.fil() == "Accueil"
    n.ouvrir("Raccourcis")
    n.ouvrir("Sous")
    assert n.fil() == "Accueil  ›  Raccourcis  ›  Sous"


def test_remplacer_garde_le_menu_et_la_page_s_ils_existent():
    n = nav()
    n.ouvrir("Sous")
    n.defiler(1)
    n.remplacer(dict(MENUS), 4)
    assert n.pile == [["principal", 0], ["Sous", 1]]


def test_remplacer_ramene_la_page_dans_les_bornes():
    n = nav()
    n.ouvrir("Sous")
    n.defiler(-1)                         # page 2 (la dernière)
    n.remplacer(dict(MENUS, Sous=list("12345")), 4)
    assert (n.menu, n.page) == ("Sous", 1)
    n.remplacer(dict(MENUS, Sous=list("12345")), 8)   # grille plus grande : une seule page
    assert n.page == 0
    assert n.taille_page == 8


def test_remplacer_menu_supprime_revient_au_parent_present():
    n = nav()
    n.ouvrir("Raccourcis")
    n.ouvrir("Sous")
    sans_sous = {k: v for k, v in MENUS.items() if k != "Sous"}
    n.remplacer(sans_sous, 4)
    assert n.pile == [["principal", 0], ["Raccourcis", 0]]


def test_remplacer_menu_intermediaire_supprime():
    """Le menu courant existe encore : on y reste, le menu intermédiaire disparaît de la pile."""
    n = nav()
    n.ouvrir("Raccourcis")
    n.ouvrir("Sous")
    sans_raccourcis = {k: v for k, v in MENUS.items() if k != "Raccourcis"}
    n.remplacer(sans_raccourcis, 4)
    assert n.pile == [["principal", 0], ["Sous", 0]]
    n.retour()
    assert n.menu == "principal"


def test_remplacer_utilise_les_nouveaux_boutons():
    n = nav()
    n.remplacer(dict(MENUS, principal=["z"]), 4)
    assert n.boutons() == ["z", None, None, None]
