"""Éditeur graphique (editeur.py) sur un affichage factice (SDL_VIDEODRIVER=dummy) : échelle,
lecture des arguments, chargement / enregistrement, confirmations, raccourcis, aperçu, et quelques
images de la boucle avec souris et clavier simulés. Pas de boîte de dialogue tkinter."""
import os
import sys
from types import SimpleNamespace

import pytest

pygame = pytest.importorskip("pygame")
from eyetracker import config, editeur  # noqa: E402
from eyetracker import editeur_modele as modele  # noqa: E402

# avertissement de pygame-ce sur pygame.scrap.init (presse-papiers), appelé par Editeur.__init__
pytestmark = pytest.mark.filterwarnings("ignore:pygame.scrap.init deprecated:DeprecationWarning")


@pytest.fixture(autouse=True)
def environnement(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:test")
    for variable in ("EYETRACKER_ECHELLE", "GDK_SCALE", "QT_SCALE_FACTOR"):
        monkeypatch.delenv(variable, raising=False)
    # jamais de boîte de dialogue du système pendant les tests : saisie du chemin à la main
    monkeypatch.setattr(editeur, "dialogue_fichier", lambda *a, **kw: None)
    yield
    pygame.quit()


@pytest.fixture
def fichier(tmp_path):
    chemin = tmp_path / "config.yaml"
    modele.enregistrer(modele.Document.exemple().vers_brut(), str(chemin))
    return chemin


@pytest.fixture
def ed(fichier):
    """Éditeur ouvert sur un fichier valide (exemple), échelle 1, fenêtre 1360 x 840."""
    e = editeur.Editeur(str(fichier), echelle=1.0)
    e.ecran = pygame.display.set_mode((1360, 840))
    e.modifie = False
    return e


def touche(key, mod=0, **kw):
    return pygame.event.Event(pygame.KEYDOWN, key=key, mod=mod, **kw)


def clic(pos):
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos)


def jouer(monkeypatch, e, images):
    """Fait tourner Editeur.executer : une image par élément de `images` = (position de la souris,
    [évènements]). La boucle s'arrête après la dernière image (pygame est alors fermé)."""
    images, etat = list(images), {"i": 0, "pos": (5, 5)}

    def evenements():
        etat["pos"], evs = images[etat["i"]]
        return list(evs)

    def tick(fps=0):
        etat["i"] += 1
        if etat["i"] >= len(images):
            e.en_cours = False
        return 16
    monkeypatch.setattr(pygame.event, "get", evenements)
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: etat["pos"])
    e.horloge = SimpleNamespace(tick=tick)
    e.executer()


# --- échelle ---------------------------------------------------------------------------------
@pytest.mark.parametrize("valeur, attendu", [("2", 2.0), ("1,5", None), ("9", 4.0), ("0.1", 0.5)])
def test_echelle_forcee_par_variable(monkeypatch, valeur, attendu):
    monkeypatch.setenv("EYETRACKER_ECHELLE", valeur)
    monkeypatch.setattr(pygame.display, "get_desktop_sizes", lambda: [(1920, 1080)])
    assert editeur.echelle_auto() == (1.0 if attendu is None else attendu)   # « 1,5 » illisible : ignoré


@pytest.mark.parametrize("ecrans, gdk, attendu", [
    ([(1920, 1080)], None, 1.0),
    ([(3840, 2160)], None, 2.0),
    ([(2880, 1800)], None, 1.75),
    ([(2560, 1440)], None, 1.0),
    ([(3840, 2160)], "2", 2.0),
    ([(1920, 1080)], "2", 1.0),      # SDL voit déjà des pixels « logiques » : ne pas doubler
    ([(3840, 2160)], "x", 2.0),      # variable illisible : estimation d'après la définition
    ([], None, 1.0),
])
def test_echelle_auto(monkeypatch, ecrans, gdk, attendu):
    monkeypatch.setattr(pygame.display, "get_desktop_sizes", lambda: ecrans)
    if gdk is not None:
        monkeypatch.setenv("GDK_SCALE", gdk)
    assert editeur.echelle_auto() == attendu


def test_echelle_sans_affichage(monkeypatch):
    def erreur():
        raise pygame.error("pas d'écran")
    monkeypatch.setattr(pygame.display, "get_desktop_sizes", erreur)
    assert editeur.echelle_auto() == 1.0


# --- fonctions utilitaires -------------------------------------------------------------------
@pytest.mark.parametrize("texte, curseur, debut, fin", [
    ("bonjour le monde", 16, 11, 16), ("bonjour le monde", 10, 8, 16), ("bonjour le monde", 11, 8, 16),
    ("bonjour le monde", 0, 0, 7), ("  a  ", 5, 2, 5), ("", 0, 0, 0),
])
def test_debut_et_fin_de_mot(texte, curseur, debut, fin):
    assert editeur._debut_mot(texte, curseur) == debut
    assert editeur._fin_mot(texte, curseur) == fin


def test_format_nombre():
    assert editeur._format_nombre(0.1 + 0.2) == "0.3"
    assert editeur._format_nombre(2) == "2"
    assert editeur._format_nombre(2.0) == "2.0"


def test_erreur_action():
    assert editeur._erreur_action("  ", ["principal"]) == "action vide"
    assert editeur._erreur_action("touches CTRL+C", ["principal"]) is None
    assert editeur._erreur_action("ouvrir Raccourcis", ["principal", "Raccourcis"]) is None
    assert "n'existe pas" in editeur._erreur_action("ouvrir Absent", ["principal"])
    assert "guillemets" in editeur._erreur_action('ecrire "oui', ["principal"])


def test_cible_ouvrir():
    assert editeur._cible_ouvrir("ouvrir Raccourcis") == "Raccourcis"
    assert editeur._cible_ouvrir("ouvrir 'Mon menu'") == "Mon menu"
    assert editeur._cible_ouvrir("ouvrir") is None
    assert editeur._cible_ouvrir("ouvrir a b") is None
    assert editeur._cible_ouvrir("retour") is None
    assert editeur._cible_ouvrir("ouvrir 'a") is None


# --- arguments ---------------------------------------------------------------------------------
@pytest.fixture
def lancements(monkeypatch):
    lances = []

    class Faux:
        def __init__(self, chemin, echelle=None):
            lances.append((chemin, echelle))

        def executer(self):
            pass
    monkeypatch.setattr(editeur, "Editeur", Faux)
    return lances


def test_main_aide(lancements, capsys):
    editeur.main(["--help"])
    editeur.main(["-h", "x.yaml"])
    assert lancements == []
    assert "Éditeur graphique" in capsys.readouterr().out


def test_main_fichier_et_echelle(lancements):
    editeur.main(["mon.toml", "--echelle", "1,5"])
    editeur.main(["--echelle", "2", "autre.json"])
    assert lancements == [("mon.toml", 1.5), ("autre.json", 2.0)]


@pytest.mark.parametrize("argv", [["--echelle"], ["--echelle", "grand"]])
def test_main_echelle_invalide(lancements, argv):
    with pytest.raises(SystemExit, match="--echelle attend un nombre"):
        editeur.main(argv)
    assert lancements == []


def test_main_fichier_par_defaut(lancements, tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(editeur, "DOSSIER_CONFIG", tmp_path)
    monkeypatch.setattr(sys, "argv", ["eyetracker-editeur"])
    editeur.main()
    assert lancements == [(str(tmp_path / "config.json"), None)]


# --- chargement ------------------------------------------------------------------------------
def test_chargement_d_un_fichier_valide(ed, fichier):
    assert ed.chemin == os.path.abspath(fichier)
    assert ed.modal is None
    assert ed.reference == ed.doc.vers_brut()
    assert (ed.menu_sel, ed.bouton_sel) == ("principal", 0)
    assert ed.commentaires_perdus


def test_fichier_absent_charge_l_exemple(tmp_path):
    e = editeur.Editeur(str(tmp_path / "absent.yaml"), echelle=1.0)
    assert e.reference is None                            # jamais enregistré : modifié d'office
    assert e.doc.vers_brut() == modele.Document.exemple().vers_brut()
    assert "n'existe pas" in e.toast[0]
    assert not e.commentaires_perdus


def test_fichier_illisible_ouvre_une_fenetre(tmp_path):
    chemin = tmp_path / "config.yaml"
    chemin.write_text("ecran: [\n", encoding="utf-8")
    e = editeur.Editeur(str(chemin), echelle=1.0)
    assert e.modal["titre"] == "Fichier illisible"
    assert e.reference is None
    assert e.doc.noms_menus() == ["principal", "Raccourcis"]


def test_fichier_avec_remarques(tmp_path):
    chemin = tmp_path / "config.yaml"
    chemin.write_text("inconnu: 1\nmenus:\n  principal: []\n", encoding="utf-8")
    e = editeur.Editeur(str(chemin), echelle=1.0)
    assert e.modal["titre"] == "Fichier chargé avec des remarques"
    assert any("inconnu" in li for li in e.modal["lignes"])
    assert e.bouton_sel is None                           # menu principal vide


# --- enregistrement --------------------------------------------------------------------------
def test_enregistrer_ajoute_l_extension(ed, tmp_path):
    ed.enregistrer(str(tmp_path / "nouveau"))
    assert (tmp_path / "nouveau.yaml").exists()
    assert ed.chemin == str(tmp_path / "nouveau.yaml")
    assert ed.reference == ed.doc.vers_brut()
    assert ed.toast[0] == "nouveau.yaml enregistré"
    relu, avert = modele.ouvrir(ed.chemin)
    assert avert == [] and relu.vers_brut() == ed.doc.vers_brut()


def test_enregistrer_garde_l_ancien_fichier_commente(ed, fichier):
    fichier.write_text(fichier.read_text(encoding="utf-8") + "# mon commentaire\n", encoding="utf-8")
    ed.doc.valeurs["reglages"]["duree_clic"] = 3.0
    ed.enregistrer()
    assert "# mon commentaire" in (fichier.parent / "config.yaml.bak").read_text(encoding="utf-8")
    assert "config.yaml.bak" in ed.toast[0]
    assert not ed.commentaires_perdus
    assert config.charger(str(fichier)).reglages.duree_clic == 3.0


def test_enregistrer_avec_erreurs_previent(ed, fichier):
    ed.doc.valeurs["ecran"]["grille"] = "9x9"
    ed.enregistrer()
    assert ed.erreurs and ed.toast[1] == editeur.ALERTE
    assert "erreur(s)" in ed.toast[0]
    assert "grille: 9x9" in fichier.read_text(encoding="utf-8")   # enregistré quand même


def test_enregistrer_impossible(ed, tmp_path):
    ed.enregistrer(str(tmp_path / "absent" / "config.yaml"))
    assert ed.modal["titre"] == "Enregistrement impossible"
    assert ed.chemin != str(tmp_path / "absent" / "config.yaml")


def test_enregistrer_puis_continuer(ed):
    suite = []
    ed.enregistrer(ensuite=lambda: suite.append(1))
    assert suite == [1]


def test_nouvelle_configuration_demande_ou_enregistrer(ed, tmp_path):
    ed.nouveau()
    assert ed.chemin is None
    ed.enregistrer()                                      # pas de chemin : « Enregistrer sous »
    assert ed.modal["titre"] == "Enregistrer sous"        # (dialogue indisponible : saisie à la main)
    ed.modal["champ"] = str(tmp_path / "saisi.json")
    accent = [b for b in ed.modal["boutons"] if b[1] == "accent"][-1]
    ed.fermer_modal(accent[2])
    assert ed.chemin == str(tmp_path / "saisi.json")
    assert config.charger(ed.chemin).menus["principal"]


def test_ouvrir_par_saisie_du_chemin(ed, tmp_path):
    autre = tmp_path / "autre.toml"
    doc = modele.Document()
    doc.menus[0]["boutons"] = [modele.nouveau_bouton("Seul", "retour")]
    modele.enregistrer(doc.vers_brut(), str(autre))
    ed.ouvrir_fichier()
    assert ed.modal["titre"] == "Ouvrir"
    ed.modal["champ"] = str(autre)
    ed.raccourci(touche(pygame.K_RETURN))                 # Entrée = bouton principal (Valider)
    assert ed.modal is None
    assert ed.chemin == str(autre)
    assert [b["texte"] for b in ed.doc.menu("principal")["boutons"]] == ["Seul"]


# --- modifications non enregistrées ----------------------------------------------------------
def test_si_modifie_sans_modification_execute_tout_de_suite(ed):
    faits = []
    ed.si_modifie(lambda: faits.append(1))
    assert faits == [1] and ed.modal is None


def test_si_modifie_demande_confirmation(ed):
    faits = []
    ed.modifie = True
    ed.si_modifie(lambda: faits.append(1))
    assert faits == [] and ed.modal["titre"] == "Modifications non enregistrées"
    assert [b[0] for b in ed.modal["boutons"]] == ["Annuler", "Ne pas enregistrer", "Enregistrer"]
    ed.raccourci(touche(pygame.K_ESCAPE))                 # Échap = Annuler
    assert faits == [] and ed.modal is None
    ed.si_modifie(lambda: faits.append(2))
    ed.fermer_modal(ed.modal["boutons"][1][2])            # Ne pas enregistrer
    assert faits == [2]


def test_quitter_avec_modifications_puis_enregistrer(ed, fichier):
    ed.doc.valeurs["reglages"]["duree_clic"] = 4.0
    ed.modifie = True
    ed.quitter()
    assert ed.en_cours
    ed.raccourci(touche(pygame.K_KP_ENTER))               # Entrée = Enregistrer, puis quitter
    assert not ed.en_cours
    assert config.charger(str(fichier)).reglages.duree_clic == 4.0


# --- raccourcis ------------------------------------------------------------------------------
@pytest.mark.parametrize("key, mod, methode", [
    (pygame.K_s, pygame.KMOD_LCTRL, "enregistrer"),
    (pygame.K_s, pygame.KMOD_LCTRL | pygame.KMOD_LSHIFT, "enregistrer_sous"),
    (pygame.K_o, pygame.KMOD_LCTRL, "ouvrir_fichier"),
    (pygame.K_n, pygame.KMOD_LCTRL, "nouveau"),
    (pygame.K_q, pygame.KMOD_LCTRL, "quitter"),
])
def test_raccourcis_clavier(ed, monkeypatch, key, mod, methode):
    appels = []
    monkeypatch.setattr(ed, methode, lambda *a: appels.append(methode))
    ed.raccourci(touche(key, mod))
    ed.raccourci(touche(key, 0))                          # sans Ctrl : rien
    assert appels == [methode]


def test_raccourcis_ignores_pendant_une_fenetre(ed, monkeypatch):
    ed.ouvrir_modal("Info", ["texte"])
    monkeypatch.setattr(ed, "enregistrer", lambda *a: pytest.fail("raccourci pris pendant la fenêtre"))
    ed.raccourci(touche(pygame.K_s, pygame.KMOD_LCTRL))
    ed.raccourci(touche(pygame.K_RETURN))                 # OK
    assert ed.modal is None


def test_zoom(ed):
    ed.raccourci(touche(pygame.K_PLUS, pygame.KMOD_LCTRL))
    assert ed.ui.e == 1.25
    ed.raccourci(touche(pygame.K_MINUS, pygame.KMOD_LCTRL))
    ed.raccourci(touche(pygame.K_MINUS, pygame.KMOD_LCTRL))
    assert ed.ui.e == 0.75
    ed.raccourci(touche(pygame.K_0, pygame.KMOD_LCTRL))
    assert ed.ui.e == ed.echelle_auto
    for _ in range(20):
        ed.zoomer(ed.ui.e + 0.25)
    assert ed.ui.e == 4.0
    assert editeur.ECHELLE_DIALOGUES[0] == 4.0
    assert "Zoom 400 %" in ed.toast[0]


# --- validation ------------------------------------------------------------------------------
def test_validation_differee_puis_forcee(ed, monkeypatch):
    t = [1000.0]
    monkeypatch.setattr(editeur.time, "monotonic", lambda: t[0])
    brut = ed.doc.vers_brut()
    brut["ecran"]["grille"] = "0x0"
    ed.valider(brut)
    assert ed.erreurs == []                               # pas encore : on attend la fin de la saisie
    t[0] += 0.3
    ed.valider(brut)
    assert any(e.startswith("ecran.grille") for e in ed.erreurs)
    assert ed.erreurs_de("ecran") == 1 and ed.erreurs_de("menus") == 0
    brut["ecran"]["grille"] = "2x2"
    ed.valider(brut, force=True)
    assert ed.erreurs == []


def test_validation_compte_les_erreurs_par_onglet(ed):
    ed.erreurs = ["menus.principal, bouton 1 : x", "menus : y", "avance.camera : z", "avancement : w"]
    assert ed.erreurs_de("menus") == 2
    assert ed.erreurs_de("avance") == 1
    assert ed.erreurs_de("ecran") == 0


# --- menus -----------------------------------------------------------------------------------
def test_accessibles(ed):
    doc = ed.doc
    doc.menus.append({"nom": "Isolé", "boutons": []})
    doc.menus.append({"nom": "Profond", "boutons": [modele.nouveau_bouton("x", "ouvrir Raccourcis")]})
    doc.menu("Raccourcis")["boutons"].append(modele.nouveau_bouton("p", "ouvrir Profond"))
    doc.menu("Raccourcis")["boutons"].append(modele.nouveau_bouton("q", "ouvrir 'guillemet"))
    acces = ed.accessibles()
    assert acces == {"principal": ["principal"], "Raccourcis": ["principal", "Raccourcis"],
                     "Profond": ["principal", "Raccourcis", "Profond"]}


@pytest.mark.parametrize("menu, i, grille, page", [
    ("principal", 3, "2x2", 0), ("principal", 4, "2x2", 1), ("Raccourcis", 2, "2x2", 0),
    ("Raccourcis", 3, "2x2", 1),       # le bouton Retour occupe la première case des sous-menus
    ("principal", 4, "1x1", 4), ("principal", 4, "illisible", 1),
])
def test_choisir_bouton_affiche_sa_page(ed, menu, i, grille, page):
    ed.doc.valeurs["ecran"]["grille"] = grille
    ed.menu_sel = menu
    ed.ui.focus = "texte_bouton"
    ed.choisir_bouton(i)
    assert ed.bouton_sel == i and ed.ui.focus is None
    assert ed.pages_apercu[menu] == page


def test_supprimer_menu_apres_confirmation(ed):
    ed.menu_sel = "Raccourcis"
    ed.supprimer_menu("Raccourcis")
    assert ed.doc.menu("Raccourcis") is not None          # pas avant la confirmation
    assert "• principal › Raccourcis" in ed.modal["lignes"]
    assert "2 bouton(s)" in ed.modal["lignes"][0]
    ed.fermer_modal(ed.modal["boutons"][1][2])
    assert ed.doc.noms_menus() == ["principal"]
    assert (ed.menu_sel, ed.bouton_sel) == ("principal", None)


# --- aperçu ----------------------------------------------------------------------------------
def test_grille_illisible_remplacee(ed):
    ed.doc.valeurs["ecran"]["grille"] = "3 x 4"
    assert ed.grille() == (3, 4)
    ed.doc.valeurs["ecran"]["grille"] = "9x9"
    assert ed.grille() == (2, 2)


def test_taille_virtuelle(ed, monkeypatch):
    ed.doc.valeurs["ecran"]["taille_fenetre"] = [100, 50]
    assert ed.taille_virtuelle() == (320, 200)            # bornée : l'aperçu reste dessinable
    ed.doc.valeurs["ecran"]["taille_fenetre"] = [1600.7, 900]
    assert ed.taille_virtuelle() == (1600, 900)
    ed.doc.valeurs["ecran"]["plein_ecran"] = True
    monkeypatch.setattr(pygame.display, "get_desktop_sizes", lambda: [(2560, 1440)])
    assert tuple(ed.taille_virtuelle()) == (2560, 1440)


def test_rect_apercu_garde_les_proportions(ed):
    ed.doc.valeurs["ecran"]["taille_fenetre"] = [1600, 900]
    r = ed.rect_apercu(pygame.Rect(10, 20, 400, 400))
    assert (r.x, r.y, r.w, r.h) == (10, 20, 400, 225)
    r = ed.rect_apercu(pygame.Rect(0, 0, 1000, 90))
    assert (r.w, r.h) == (160, 90)


def test_cfg_apercu_borne_les_valeurs_extremes(ed):
    e = ed.doc.valeurs["ecran"]
    e.update(largeur_bandes=99, taille_texte=5, theme="rose", couleur_accent="pas une couleur",
             police="/absente.ttf")
    e["zone_morte"]["largeur"] = 500
    cfg = ed.cfg_apercu()
    assert cfg.ecran.largeur_bandes == 30 and cfg.ecran.taille_texte == 30
    assert cfg.ecran.zone_morte.largeur == 80
    assert cfg.ecran.theme == "sombre"
    assert cfg.ecran.couleur_accent == config.lire_couleur(config.DEFAUTS["ecran"]["couleur_accent"])
    assert cfg.ecran.police == "" and cfg.ecran.animations is False


def test_boutons_apercu(ed, tmp_path):
    (tmp_path / "icone.png").write_bytes(b"")
    boutons = ed.doc.menu("Raccourcis")["boutons"]
    boutons[0].update(couleur="pas une couleur", icone="icone.png")
    boutons[1].update(icone="absente.png")
    apercu = ed.boutons_apercu("Raccourcis")
    assert apercu[0].est_retour and apercu[0].texte == "← Retour"
    assert apercu[1].couleur is None and apercu[1].icone == str(tmp_path / "icone.png")
    assert apercu[2].couleur == config.lire_couleur("orange") and apercu[2].icone is None
    assert not ed.boutons_apercu("principal")[0].est_retour


# --- boucle : images simulées ----------------------------------------------------------------
@pytest.mark.xfail(strict=True, reason="bug: editeur.py:687 lit self.modifie, qui n'est défini qu'après "
                                       "le traitement des évènements de la première image (ligne 723) : "
                                       "fermer la fenêtre (ou Ctrl+Q/O/N) dès le démarrage plante")
def test_fermer_la_fenetre_des_la_premiere_image(fichier, monkeypatch):
    e = editeur.Editeur(str(fichier), echelle=1.0)        # sans e.modifie posé à la main
    jouer(monkeypatch, e, [((5, 5), [pygame.event.Event(pygame.QUIT)])])
    assert not e.en_cours


@pytest.mark.parametrize("onglet", [cle for cle, _ in editeur.ONGLETS])
def test_chaque_onglet_se_dessine(ed, monkeypatch, capsys, onglet):
    ed.onglet = onglet
    ed.doc.destinataires = [["Moi", "123"], ["Groupe", "-100"]]
    ed.doc.menu("principal")["boutons"][0]["actions"].append("ouvrir Absent")   # erreur affichée
    ed.doc.valeurs["avance"]["camera"] = 1                # valeur modifiée : bouton « valeur par défaut »
    ed.valider(ed.doc.vers_brut(), force=True)            # panneau des erreurs dès la première image
    ed.afficher_toast("message")
    jouer(monkeypatch, ed, [((700, 400), [])] * 2)
    assert ed.erreurs
    assert ed.onglet == onglet
    if onglet in ("menus", "ecran"):                      # aperçu dessiné par interface.Rendu
        assert ed._apercu[1] is not None
    assert "Aperçu impossible" not in capsys.readouterr().out


def test_fermeture_apres_une_image(ed, monkeypatch):
    jouer(monkeypatch, ed, [((5, 5), []), ((5, 5), [pygame.event.Event(pygame.QUIT)])] + [((5, 5), [])] * 5)
    assert not ed.en_cours


def test_fermeture_avec_modifications_demande_confirmation(ed, monkeypatch):
    ed.doc.valeurs["reglages"]["duree_clic"] = 5.0
    jouer(monkeypatch, ed, [((5, 5), []), ((5, 5), [pygame.event.Event(pygame.QUIT)]), ((5, 5), [])])
    assert ed.modal["titre"] == "Modifications non enregistrées"


def test_clic_sur_un_onglet(ed, monkeypatch):
    onglet_ecran = (105, 74 + 42 + 19)                    # 2e onglet de la colonne de gauche
    jouer(monkeypatch, ed, [(onglet_ecran, []), (onglet_ecran, [clic(onglet_ecran)]), ((700, 400), [])])
    assert ed.onglet == "ecran"


def test_clic_ajouter_un_menu(ed, monkeypatch):
    plus_menu = (386, 88)                                 # bouton « + Menu » de la liste des menus
    jouer(monkeypatch, ed, [(plus_menu, []), (plus_menu, [clic(plus_menu)]), ((5, 5), [])])
    assert ed.doc.noms_menus() == ["principal", "Raccourcis", "Nouveau menu"]
    assert ed.menu_sel == "Nouveau menu"


def test_fenetre_de_saisie_du_chemin_se_dessine(ed, monkeypatch, tmp_path):
    ed.demander_chemin("Enregistrer sous", str(tmp_path / "x.yaml"), lambda c: None)
    saisie = pygame.event.Event(pygame.TEXTINPUT, text="z")
    jouer(monkeypatch, ed, [((5, 5), [saisie]), ((5, 5), [])])
    assert ed.modal_valeur == str(tmp_path / "x.yamlz")    # le champ de la fenêtre a le focus


def test_clic_sur_un_menu_de_la_liste(ed, monkeypatch):
    raccourcis = (325, 136 + 48)                          # 2e ligne de la liste des menus
    jouer(monkeypatch, ed, [(raccourcis, []), (raccourcis, [clic(raccourcis)]), ((5, 5), [])])
    assert (ed.menu_sel, ed.bouton_sel) == ("Raccourcis", 0)


@pytest.mark.parametrize("ligne, outil, textes, choisi", [
    (1, 0, ["Non", "Oui", "Copier", "Coller", "Raccourcis"], 0),            # monter
    (0, 0, ["Oui", "Non", "Copier", "Coller", "Raccourcis"], None),         # monter le premier : rien
    (0, 1, ["Non", "Oui", "Copier", "Coller", "Raccourcis"], 1),            # descendre
    (0, 2, ["Oui", "Oui", "Non", "Copier", "Coller", "Raccourcis"], 1),     # dupliquer
    (4, 3, ["Oui", "Non", "Copier", "Coller"], 3),                          # supprimer le dernier
])
def test_outils_de_la_liste_des_boutons(ed, monkeypatch, ligne, outil, textes, choisi):
    """Les outils (monter, descendre, dupliquer, supprimer) apparaissent au survol d'un bouton."""
    pos = (641 + 28 * outil, 120 + 62 * ligne + 28)
    jouer(monkeypatch, ed, [(pos, []), (pos, [clic(pos)]), ((5, 5), [])])
    assert [b["texte"] for b in ed.doc.menu("principal")["boutons"]] == textes
    if choisi is not None:
        assert ed.bouton_sel == choisi


def test_clic_sur_une_case_de_l_apercu(ed, monkeypatch):
    from eyetracker.interface import Disposition
    ra = ed.rect_apercu(pygame.Rect(784, 100, 552, int(780 * 0.42)))   # aperçu de la colonne d'édition
    kx, ky = ra.w / 1280, ra.h / 720
    case = Disposition(1280, 720, ed.cfg_apercu().ecran).cartes[3]
    pos = (ra.x + round(case.centerx * kx), ra.y + round(case.centery * ky))
    jouer(monkeypatch, ed, [(pos, []), (pos, [clic(pos)]), ((5, 5), [])])
    assert ed.bouton_sel == 3


def test_clic_ajouter_un_bouton_puis_saisir_son_texte(ed, monkeypatch):
    ajouter = (600, 451)                                  # « + Ajouter un bouton » sous les 5 boutons
    saisie = pygame.event.Event(pygame.TEXTINPUT, text=" !")
    jouer(monkeypatch, ed, [(ajouter, []), (ajouter, [clic(ajouter)]), ((5, 5), [saisie]), ((5, 5), [])])
    boutons = ed.doc.menu("principal")["boutons"]
    assert len(boutons) == 6 and ed.bouton_sel == 5
    assert boutons[5]["texte"] == "Nouveau bouton !"


# --- widgets (mode immédiat) -----------------------------------------------------------------
@pytest.fixture
def ui(monkeypatch):
    pygame.init()
    surface = pygame.display.set_mode((800, 600))
    u = editeur.Ui(1.0)
    souris = {"pos": (-100, -100)}
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: souris["pos"])

    def image(evenements=(), pos=(-100, -100)):
        souris["pos"] = pos
        u.debut(list(evenements), surface)
    u.image = image
    return u


def test_conversion_logique_vers_pixels_sans_trou():
    u = SimpleNamespace(e=1.5)
    a = editeur.Ui.P(u, (0, 0, 10, 10))
    b = editeur.Ui.P(u, (10, 0, 10, 10))
    assert a.right == b.left
    assert editeur.Ui.P(u, pygame.Rect(1, 1, 3, 3)) == pygame.Rect(2, 2, 4, 4)


def editer(ui, texte, curseur, *evenements, saisie=()):
    ui.focus, ui.tampon, ui.curseur = "champ", texte, curseur
    ui.touches, ui.saisie, ui.tab = list(evenements), list(saisie), 0
    ui._editer()
    return ui.tampon, ui.curseur


def test_edition_du_texte(ui):
    ctrl = pygame.KMOD_LCTRL
    assert editer(ui, "bonjour monde", 13, touche(pygame.K_BACKSPACE)) == ("bonjour mond", 12)
    assert editer(ui, "bonjour monde", 13, touche(pygame.K_BACKSPACE, ctrl)) == ("bonjour ", 8)
    assert editer(ui, "abc", 0, touche(pygame.K_BACKSPACE)) == ("abc", 0)
    assert editer(ui, "abc", 0, touche(pygame.K_DELETE)) == ("bc", 0)
    assert editer(ui, "abc", 3, touche(pygame.K_DELETE)) == ("abc", 3)
    assert editer(ui, "abc", 1, touche(pygame.K_LEFT), touche(pygame.K_LEFT)) == ("abc", 0)
    assert editer(ui, "abc", 2, touche(pygame.K_RIGHT), touche(pygame.K_RIGHT)) == ("abc", 3)
    assert editer(ui, "un deux", 0, touche(pygame.K_RIGHT, ctrl)) == ("un deux", 2)
    assert editer(ui, "un deux", 7, touche(pygame.K_LEFT, ctrl)) == ("un deux", 3)
    assert editer(ui, "abc", 1, touche(pygame.K_END)) == ("abc", 3)
    assert editer(ui, "abc", 1, touche(pygame.K_HOME)) == ("abc", 0)
    assert editer(ui, "ac", 1, saisie=["b", "é"]) == ("abéc", 3)


def test_edition_entree_tab_et_presse_papiers(ui, monkeypatch):
    editer(ui, "x", 1, touche(pygame.K_RETURN))
    assert ui.focus is None
    editer(ui, "x", 1, touche(pygame.K_TAB))
    assert ui.tab == 1
    editer(ui, "x", 1, touche(pygame.K_TAB, pygame.KMOD_LSHIFT))
    assert ui.tab == -1
    copie = []
    monkeypatch.setattr(editeur, "_presse_papiers_lire", lambda: "un\r\ndeux")
    monkeypatch.setattr(editeur, "_presse_papiers_ecrire", copie.append)
    ctrl = pygame.KMOD_LCTRL
    assert editer(ui, "[]", 1, touche(pygame.K_v, ctrl)) == ("[un deux]", 8)
    assert editer(ui, "abc", 1, touche(pygame.K_c, ctrl)) == ("abc", 1)
    assert editer(ui, "abc", 1, touche(pygame.K_x, ctrl)) == ("", 0)
    assert copie == ["abc", "abc"]


def test_couper_en_lignes(ui):
    lignes = ui.couper("un deux trois quatre cinq six sept huit neuf dix", 14, 80)
    assert len(lignes) > 1
    assert " ".join(lignes) == "un deux trois quatre cinq six sept huit neuf dix"
    assert ui.couper("a\n\nb", 14, 500) == ["a", "", "b"]


def test_ecrire_tronque_avec_points_de_suspension(ui):
    ui.image()
    r = ui.ecrire("un texte beaucoup trop long pour la place", (0, 0), 14, largeur_max=60)
    assert r.w <= 62


def test_champ_numerique(ui):
    ui.image()
    ui.focus, ui.tampon = "n", "2,5"
    assert ui.nombre("n", (0, 0, 200, 32), 1.0, 0, 10) == 2.5
    ui.image()
    ui.tampon = "12"
    assert ui.nombre("n", (0, 0, 200, 32), 1.0, 0, 10) == 1.0       # hors bornes : inchangé
    ui.image()
    ui.tampon = "2.5"
    assert ui.nombre("n", (0, 0, 200, 32), 3, 1, 4, entier=True) == 3   # entier attendu
    ui.image()
    ui.tampon = "abc"
    assert ui.nombre("n", (0, 0, 200, 32), 3, 1, 4) == 3


@pytest.mark.parametrize("valeur, bouton, entier, pas, attendu", [
    (3, "+", True, 1, 4), (4, "+", True, 1, 4), (1, "−", True, 1, 1), (3, "−", True, 1, 2),
    (0.2, "+", False, 0.1, 0.3), (0.25, "−", False, 0.1, 0.15),
])
def test_boutons_plus_moins(ui, valeur, bouton, entier, pas, attendu):
    # rect (0, 0, 200, 32) : champ de 140 de large, puis « − » en x = 144..170 et « + » en x = 174..200
    pos = (157, 16) if bouton == "−" else (187, 16)
    ui.image([clic(pos)], pos)
    v = ui.nombre("n", (0, 0, 200, 32), valeur, 1 if entier else 0, 4, entier, pas)
    assert v == attendu and type(v) is type(attendu)


def test_interrupteur_et_segments(ui):
    ui.image([clic((10, 10))], (10, 10))
    assert ui.interrupteur((0, 0, 46, 24), False) is True
    ui.image([], (10, 10))
    assert ui.interrupteur((0, 0, 46, 24), False) is False            # sans clic : inchangé
    ui.image([clic((150, 10))], (150, 10))
    assert ui.segments((0, 0, 200, 32), [("sombre", "Sombre"), ("clair", "Clair")], "sombre") == "clair"


def test_un_seul_widget_prend_le_clic(ui):
    ui.image([clic((10, 10))], (10, 10))
    assert ui.bouton((0, 0, 50, 50), "A")
    assert not ui.bouton((0, 0, 50, 50), "B")


def test_fenetre_modale_bloque_le_fond(ui):
    ui.image([clic((10, 10))], (10, 10))
    ui.bloque = True
    assert not ui.bouton((0, 0, 50, 50), "A")


def test_tab_passe_au_champ_suivant(ui):
    ui.image()
    ui.focus = "a"
    for ident in ("a", "b", "c"):
        ui.champ(ident, (0, 0, 100, 30), "")
    ui.tab = 1
    ui.fin()
    assert ui.focus == "b"
    ui.image()
    for ident in ("a", "b", "c"):
        ui.champ(ident, (0, 0, 100, 30), "")
    ui.focus, ui.tab = "a", -1
    ui.fin()
    assert ui.focus == "c"


def test_champ_qui_disparait_perd_le_focus(ui):
    ui.image()
    ui.focus = "absent"
    ui.fin()
    assert ui.focus is None
    ui.image()
    ui.donner_focus("plus_tard")                          # dessiné seulement à l'image suivante
    ui.fin()
    assert ui.focus == "plus_tard"


def test_zone_defilante_bornee(ui):
    zone = pygame.Rect(0, 0, 200, 100)
    ui.image(pos=(50, 50))
    y = ui.debut_zone("z", zone)
    ui.fin_zone("z", zone, y + 300)                       # contenu de 300 pour 100 visibles
    ui.image([pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=-10, precise_y=-10.0)], (50, 50))
    y = ui.debut_zone("z", zone)
    assert y == -200                                       # défilement borné à la fin du contenu
    ui.fin_zone("z", zone, y + 300)
    ui.remonter("z")
    ui.image(pos=(50, 50))
    assert ui.debut_zone("z", zone) == 0
    ui.fin_zone("z", zone, 300)
