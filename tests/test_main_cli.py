"""Point d'entrée main.main : lecture des arguments (fichier, --v2, --souris), configuration
invalide, et quelques images de la boucle principale en mode souris (pygame sans affichage, horloge
et évènements simulés, actions exécutées tout de suite) : sélection par fixation, navigation,
rechargement à chaud et sortie."""
import queue
import sys
from types import SimpleNamespace

import pytest

pygame = pytest.importorskip("pygame")
from eyetracker import actions, config, main  # noqa: E402

DT = 0.04
CONFIG = """
ecran:
  taille_fenetre: [800, 600]
  grille: 2x2
  animations: non
reglages:
  duree_clic: 0.5
  duree_message: 0.2
menus:
  principal:
    - texte: Oui
      action: afficher "oui !"
    - texte: Sous-menu
      action: ouvrir Sous
  Sous:
    - texte: A
      action: afficher "A"
"""
# centres des cases en 800 x 600, grille 2x2, bandes de 7 % (56 px) : loin de la zone morte
CASE_0, CASE_1, CASE_3 = (228, 150), (572, 150), (572, 450)


@pytest.fixture(autouse=True)
def sans_affichage(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:test")


@pytest.fixture
def fichier(tmp_path):
    chemin = tmp_path / "config.yaml"
    chemin.write_text(CONFIG, encoding="utf-8")
    return chemin


class ExecuteurImmediat:
    """actions.Executeur sans thread : chaque séquence est exécutée dès qu'elle est lancée."""

    def __init__(self):
        self.vers_interface = queue.Queue()
        self.lancees = []

    def lancer(self, etapes):
        self.lancees.append(etapes)
        for nom, args in etapes:
            actions.ACTIONS[nom](self, *args)


class Scenario:
    """Horloge simulée (DT par image) et position de la souris / évènements image par image.
    `images` : liste de (position souris, [évènements], fonction à appeler ou None)."""

    def __init__(self, images):
        self.images, self.i, self.t = images, -1, 100.0

    def tick(self, fps=0):
        self.t += DT
        return DT * 1000

    def evenements(self):
        self.i += 1
        if self.i >= len(self.images):
            return [pygame.event.Event(pygame.QUIT)]
        self.pos, evs, f = self.images[self.i]
        if f:
            f()
        return evs


@pytest.fixture
def lancer(monkeypatch):
    """Lance main.main avec les arguments donnés ; renvoie l'état observé (navigation, actions...)."""
    def faire(argv, images=(), tracker=None):
        """tracker : tracker factice rendu par creer_tracker (sans --souris) ; son regard suit
        la position « souris » de chaque image."""
        sc = Scenario(list(images))
        espion = SimpleNamespace(navs=[], messages=[], executeurs=[], scenario=sc)
        if tracker is not None:
            monkeypatch.setattr(main, "creer_tracker", lambda *a: tracker)
            tracker.scenario = sc

        class Nav(main.Navigation):
            def __init__(self, *a):
                super().__init__(*a)
                espion.navs.append(self)

        class Rendu(main.Rendu):
            def message(self, texte, duree=None):
                espion.messages.append(texte)
                super().message(texte, duree)

        def executeur():
            e = ExecuteurImmediat()
            espion.executeurs.append(e)
            return e

        monkeypatch.setattr(main, "Navigation", Nav)
        monkeypatch.setattr(main, "Rendu", Rendu)
        monkeypatch.setattr(main.actions, "Executeur", executeur)
        monkeypatch.setattr(main, "time", SimpleNamespace(monotonic=lambda: sc.t))
        monkeypatch.setattr(pygame.time, "Clock", lambda: sc)
        monkeypatch.setattr(pygame.event, "get", sc.evenements)
        monkeypatch.setattr(pygame.mouse, "get_pos", lambda: sc.pos)
        monkeypatch.setattr(pygame.mouse, "get_focused", lambda: True)
        monkeypatch.setattr(sys, "argv", ["eyetracker", *argv])
        main.main()
        return espion
    return faire


# --- arguments -------------------------------------------------------------------------------
def test_configuration_invalide_quitte_avec_le_code_1(tmp_path, monkeypatch, capsys):
    chemin = tmp_path / "config.yaml"
    chemin.write_text("ecran:\n  theme: violet\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["eyetracker", str(chemin)])
    with pytest.raises(SystemExit) as e:
        main.main()
    assert e.value.code == 1
    assert "ecran.theme" in capsys.readouterr().out


def test_sans_argument_cherche_la_configuration_du_depot(tmp_path, monkeypatch):
    (tmp_path / "config.toml").write_text("", encoding="utf-8")
    lus = []

    def charger(chemin):
        lus.append(chemin)
        raise config.ErreurConfig("arrêt du test")
    monkeypatch.setattr(main, "DOSSIER_CONFIG", tmp_path)
    monkeypatch.setattr(main.config, "charger", charger)
    for argv in (["--souris"], ["--v2"], []):
        monkeypatch.setattr(sys, "argv", ["eyetracker", *argv])
        with pytest.raises(SystemExit):
            main.main()
    assert lus == [str(tmp_path / "config.toml")] * 3    # les options ne sont pas prises pour un fichier


@pytest.mark.parametrize("argv, v2", [([], False), (["--v2"], True)])
def test_option_v2_choisit_le_tracker(fichier, monkeypatch, capsys, argv, v2):
    crees = []

    class Tracker:
        alive = False          # la boucle principale ne tourne pas
        calibration_file = None
        demarre = ferme = False

        def start(self):
            self.demarre = True

        def close(self):
            self.ferme = True

    def creer_tracker(av, version_2, fichier_calib=None):
        t = Tracker()
        crees.append((t, av, version_2, fichier_calib))
        return t
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setattr(main, "creer_tracker", creer_tracker)
    monkeypatch.setattr(main.actions, "Executeur", ExecuteurImmediat)
    monkeypatch.setattr(sys, "argv", ["eyetracker", *argv, str(fichier)])
    main.main()
    (t, av, version_2, fichier_calib), = crees
    assert version_2 is v2
    assert av.camera == 0                                  # réglages lus dans le fichier donné
    assert fichier_calib == main.fichier_calibration(av, v2)
    assert t.demarre and t.ferme                           # tracker toujours fermé à la sortie
    assert "la caméra ne donne plus d'image" in capsys.readouterr().out   # arrêt expliqué


# --- boucle principale (mode souris) ---------------------------------------------------------
def test_mode_souris_quitte_sur_fermeture_de_fenetre(fichier, lancer):
    espion = lancer(["--souris", str(fichier)], [(CASE_3, [], None)] * 3)
    assert espion.scenario.i == 3                          # 3 images puis QUIT
    assert espion.executeurs[0].lancees == []              # case vide : rien n'est déclenché


def test_echap_quitte(fichier, lancer):
    echap = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, mod=0)
    espion = lancer(["--souris", str(fichier)], [(CASE_3, [], None), (CASE_3, [echap], None)] + [(CASE_3, [], None)] * 5)
    assert espion.scenario.i == 1


def test_fixation_declenche_le_bouton_et_affiche_son_texte(fichier, lancer):
    espion = lancer(["--souris", str(fichier)], [(CASE_0, [], None)] * 30)
    assert espion.executeurs[0].lancees == [[("afficher", ["oui !"])]]   # une seule fois malgré 1,2 s
    assert "Oui" in espion.messages                        # texte du bouton
    assert "oui !" in espion.messages                      # message de l'action afficher
    assert espion.navs[0].pile == [["principal", 0]]


def test_fixation_sur_un_sous_menu_navigue(fichier, lancer):
    images = [(CASE_0, [], None)] * 5 + [(CASE_1, [], None)] * 20
    espion = lancer(["--souris", str(fichier)], images)
    assert espion.navs[0].pile == [["principal", 0], ["Sous", 0]]
    assert espion.executeurs[0].lancees == [[("ouvrir", ["Sous"])]]
    assert "Sous-menu" not in espion.messages              # un bouton de navigation n'affiche pas son texte


def test_retour_apres_navigation_demande_de_quitter_la_case(fichier, lancer):
    """Après « ouvrir », la case sous le regard (même index) n'est pas déclenchée tout de suite."""
    images = [(CASE_1, [], None)] * 40
    espion = lancer(["--souris", str(fichier)], images)
    # case 1 du sous-menu = bouton A : il faut d'abord quitter la case pour le déclencher
    assert espion.executeurs[0].lancees == [[("ouvrir", ["Sous"])]]


def test_bouton_retour_du_sous_menu(fichier, lancer):
    images = [(CASE_1, [], None)] * 20 + [(CASE_0, [], None)] * 30
    espion = lancer(["--souris", str(fichier)], images)
    assert espion.executeurs[0].lancees == [[("ouvrir", ["Sous"])], [("retour", [])]]
    assert espion.navs[0].pile == [["principal", 0]]


def test_rechargement_a_chaud(fichier, lancer):
    """Le fichier modifié pendant que Sous est ouvert : Sous a disparu -> retour au principal,
    nouvelle grille appliquée, message affiché."""
    def modifier():
        fichier.write_text(CONFIG.replace("grille: 2x2", "grille: 1x3").split("  Sous:")[0]
                           .replace("ouvrir Sous", "retour"), encoding="utf-8")
    images = [(CASE_1, [], None)] * 20 + [(CASE_3, [], modifier)] + [(CASE_3, [], None)] * 20
    espion = lancer(["--souris", str(fichier)], images)
    nav = espion.navs[0]
    assert "Configuration rechargée" in espion.messages
    assert nav.pile == [["principal", 0]]
    assert nav.taille_page == 3


def test_rechargement_invalide_garde_l_ancienne_configuration(fichier, lancer, capsys):
    def casser():
        fichier.write_text("ecran:\n  grille: 9x9\n", encoding="utf-8")
    images = [(CASE_3, [], casser)] + [(CASE_3, [], None)] * 20 + [(CASE_0, [], None)] * 20
    espion = lancer(["--souris", str(fichier)], images)
    assert "Configuration invalide : voir la console" in espion.messages
    assert espion.navs[0].taille_page == 4
    assert espion.executeurs[0].lancees == [[("afficher", ["oui !"])]]   # l'ancienne config marche encore
    assert "modification ignorée" in capsys.readouterr().out


def test_retour_apres_action_revient_a_l_accueil(fichier, lancer):
    fichier.write_text(CONFIG.replace("duree_message: 0.2", "duree_message: 0.2\n  retour_apres_action: oui"),
                       encoding="utf-8")
    images = [(CASE_1, [], None)] * 20 + [(CASE_3, [], None)] * 10 + [(CASE_1, [], None)] * 20
    espion = lancer(["--souris", str(fichier)], images)
    lancees = espion.executeurs[0].lancees
    assert lancees == [[("ouvrir", ["Sous"])], [("afficher", ["A"])], [("accueil", [])]]
    assert espion.navs[0].pile == [["principal", 0]]


def test_regard_hors_de_l_ecran_active_le_mode_safe(fichier, lancer, capsys):
    """Souris hors de la fenêtre (regard hors zone) pendant la fixation : pas de déclenchement."""
    images = [(CASE_0, [], None)] * 8 + [((-500, -500), [], None)] * 20 + [(CASE_0, [], None)] * 8
    espion = lancer(["--souris", str(fichier)], images)
    assert espion.executeurs[0].lancees == []              # 0,32 s + 0,32 s : jamais 0,5 s d'affilée
    sortie = capsys.readouterr().out
    assert "[SAFE] regard hors de l'écran" in sortie and "[SAFE] regard revenu" in sortie


# --- boucle principale avec un tracker (sans --souris) ----------------------------------------
class TrackerFactice:
    """Tracker sans caméra : le regard suit la position du scénario (pixels d'une fenêtre 800 x 600)."""
    alive, calibrated, calibrating, frame, frame_id, qualite, calibration_file = True, True, False, None, 0, None, None

    def __init__(self):
        self.points, self.appels, self.frais, self.ferme = [], [], True, False

    @property
    def gaze(self):
        x, y = self.scenario.pos
        return x / 799, y / 599

    def gaze_fresh(self, delai):
        return self.frais

    def calibration_state(self):
        return (0.5, 0.5), 0.5, True, 1, 9

    def add_calibration_point(self, point, now, poids=1.0):
        self.points.append((point, poids))

    def start(self):
        pass

    def close(self):
        self.ferme = True

    def start_calibration(self):
        self.appels.append("calibrer")
        self.calibrating = True

    def cancel_calibration(self):
        self.appels.append("annuler")
        self.calibrating = False

    def recenter(self):
        self.appels.append("recentrer")

    def reset(self):
        self.appels.append("oublier")


def carte_0(fichier):
    from eyetracker.interface import Disposition
    return Disposition(800, 600, config.charger(str(fichier)).ecran).cartes[0]


def test_recalibration_au_clic_regard_au_centre(fichier, lancer):
    t = TrackerFactice()
    case = carte_0(fichier)
    lancer([str(fichier)], [(case.center, [], None)] * 20, tracker=t)
    assert t.ferme
    (point, poids), = t.points
    assert poids == pytest.approx(1.0)
    assert point == pytest.approx((case.centerx / 799, case.centery / 599))


def test_recalibration_au_clic_regard_decentre(fichier, lancer):
    """Regard à 60 % de la demi-largeur : poids réduit, point à mi-chemin du centre et du regard."""
    t = TrackerFactice()
    case = carte_0(fichier)
    regard = (round(case.centerx + 0.6 * case.w / 2), case.centery)
    lancer([str(fichier)], [(regard, [], None)] * 20, tracker=t)
    (point, poids), = t.points
    assert poids == pytest.approx(main.poids_recalibration(regard, case))
    assert 0 < poids < 1
    assert point[0] == pytest.approx((0.5 * case.centerx + 0.5 * regard[0]) / 799)


def test_recalibration_ignoree_si_regard_au_bord(fichier, lancer, capsys):
    t = TrackerFactice()
    case = carte_0(fichier)
    regard = (case.right - 2, case.centery)
    espion = lancer([str(fichier)], [(regard, [], None)] * 20, tracker=t)
    assert t.points == []
    assert espion.executeurs[0].lancees == [[("afficher", ["oui !"])]]   # le clic a bien lieu
    assert "[RECALIBRATION] clic ignoré" in capsys.readouterr().out


def test_pas_de_recalibration_si_desactivee(fichier, lancer):
    fichier.write_text(CONFIG + "avance:\n  recalibration_clic: non\n", encoding="utf-8")
    t = TrackerFactice()
    lancer([str(fichier)], [(carte_0(fichier).center, [], None)] * 20, tracker=t)
    assert t.points == []


def test_regard_perdu_aucune_selection(fichier, lancer):
    t = TrackerFactice()
    t.frais = False
    espion = lancer([str(fichier)], [(CASE_0, [], None)] * 30, tracker=t)
    assert espion.executeurs[0].lancees == []


def test_touches_du_tracker(fichier, lancer):
    t = TrackerFactice()
    evs = [touche for touche in (pygame.K_SPACE, pygame.K_r, pygame.K_d)]
    images = [(CASE_3, [pygame.event.Event(pygame.KEYDOWN, key=k, mod=0)], None) for k in evs]
    espion = lancer([str(fichier)], images + [(CASE_3, [], None)], tracker=t)
    assert t.appels == ["recentrer", "oublier"]
    assert "Calibration oubliée" in espion.messages
    assert t.annotate is True                              # D : image caméra affichée


def test_calibration_puis_message_de_fin(fichier, lancer):
    t = TrackerFactice()

    def finir():
        t.calibrating = False
        t.message_calibration = "Erreur moyenne : 30 px"
    c = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_c, mod=0)
    images = [(CASE_0, [c], None)] + [(CASE_0, [], None)] * 30 + [(CASE_3, [], finir), (CASE_3, [], None)]
    espion = lancer([str(fichier)], images, tracker=t)
    assert t.appels == ["calibrer"]
    assert espion.executeurs[0].lancees == []              # aucune sélection pendant la calibration
    assert "Erreur moyenne : 30 px" in espion.messages


def test_echap_pendant_la_calibration_l_annule(fichier, lancer):
    t = TrackerFactice()
    c = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_c, mod=0)
    echap = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, mod=0)
    espion = lancer([str(fichier)], [(CASE_3, [c], None), (CASE_3, [echap], None), (CASE_3, [], None)],
                    tracker=t)
    assert t.appels == ["calibrer", "annuler"]
    assert espion.scenario.i == 3                          # Échap n'a pas quitté le programme
    assert "Calibration annulée" not in espion.messages    # calibrated reste vrai : ancien modèle gardé
    assert "Calibration terminée" in espion.messages


def test_bandes_font_defiler_les_pages(fichier, lancer):
    """5 boutons en grille 2x2 : 2 pages ; fixer la bande de droite fait défiler (et se répète)."""
    autres = "".join(f"    - texte: B{i}\n      action: afficher B{i}\n" for i in range(3))
    fichier.write_text(CONFIG.replace("  Sous:", autres + "  Sous:"), encoding="utf-8")
    droite, gauche = (790, 300), (10, 300)
    espion = lancer([str(fichier)], [(droite, [], None)] * 15, tracker=TrackerFactice())
    assert espion.navs[0].page == 1                        # un défilement après 0,5 s
    espion = lancer([str(fichier)], [(gauche, [], None)] * 28, tracker=TrackerFactice())
    assert espion.navs[0].page == 0                        # deux défilements (1 -> 0 -> 1 ... -> 0)
    assert espion.executeurs[0].lancees == []


def test_bande_inactive_avec_une_seule_page(fichier, lancer):
    espion = lancer([str(fichier)], [((790, 300), [], None)] * 30, tracker=TrackerFactice())
    assert espion.navs[0].page == 0


def test_action_calibrer_et_tracker_non_calibre(fichier, lancer, capsys):
    fichier.write_text(CONFIG.replace('afficher "oui !"', "calibrer"), encoding="utf-8")
    t = TrackerFactice()
    t.calibrated, t.qualite, t.calibration_hint = False, "Visage perdu", "Bouge doucement la tête"
    lancer([str(fichier)], [(CASE_0, [], None)] * 20, tracker=t)
    assert t.appels == ["calibrer"]                        # commande « calibrer » venue de l'action
    assert t.points == []                                  # pas de recalibration sans calibration
    assert "[SUIVI] Visage perdu" in capsys.readouterr().out


def test_yeux_fermes_verrouillent_puis_deux_clins_deverrouillent(fichier, lancer, capsys):
    """Yeux fermés 3 s : plus aucune sélection malgré la fixation ; deux clins d'œil du même œil
    rendent la main et la fixation déclenche de nouveau le bouton."""
    t = TrackerFactice()
    t.paupieres = None

    def paupieres(valeur):
        def changer():
            t.paupieres = valeur
            t.frais = min(valeur) < 0.6                    # deux yeux fermés : regard gelé, comme le vrai tracker
        return changer
    n3s = round(3.2 / DT)
    images = ([(CASE_0, [], paupieres((0.9, 0.9)))] + [(CASE_0, [], None)] * n3s     # yeux fermés 3,2 s
              + [(CASE_0, [], paupieres((0.1, 0.1)))] + [(CASE_0, [], None)] * 30     # rouverts, fixation
              + [(CASE_0, [], paupieres((0.9, 0.1)))] + [(CASE_0, [], None)] * 3      # clin gauche
              + [(CASE_0, [], paupieres((0.1, 0.1)))] + [(CASE_0, [], None)] * 3
              + [(CASE_0, [], paupieres((0.9, 0.1)))] + [(CASE_0, [], None)] * 3      # 2e clin gauche
              + [(CASE_0, [], paupieres((0.1, 0.1)))] + [(CASE_0, [], None)] * 30)    # fixation
    espion = lancer([str(fichier)], images, tracker=t)
    lancees = espion.executeurs[0].lancees
    assert len(lancees) == 1                               # seule la fixation après les clins déclenche
    sortie = capsys.readouterr().out
    assert "[SAFE] yeux fermés" in sortie and "[SAFE] clins d'œil reçus" in sortie


def test_mode_safe_yeux_desactivable(fichier, lancer):
    fichier.write_text(CONFIG + "\navance:\n  safe_yeux_fermes: non\n", encoding="utf-8")
    t = TrackerFactice()
    t.paupieres = (0.9, 0.9)                               # yeux « fermés » en permanence
    espion = lancer([str(fichier)], [(CASE_0, [], None)] * 120, tracker=t)
    assert espion.executeurs[0].lancees                    # la fixation déclenche quand même


# --- retour de confiance (boucle principale, tracker factice) ---------------------------------------
class TrackerBruite(TrackerFactice):
    """Regard brut très dispersé : l'incertitude estimée dépasse la moitié de la demi-case."""

    @property
    def regard_brut(self):
        import numpy as np
        rng = np.random.default_rng(int(self.scenario.t * 1000))
        x, y = self.gaze
        return self.scenario.t, (x + rng.normal(0, 0.08), y + rng.normal(0, 0.08))


def test_confiance_basse_propose_le_recentrage_et_la_fixation_du_centre_le_valide(fichier, lancer, capsys):
    cfg = fichier.read_text(encoding="utf-8") + "avance:\n  confiance_delai_recentrage: 2\n"
    fichier.write_text(cfg, encoding="utf-8")
    t = TrackerBruite()
    centre = (400, 300)
    espion = lancer([str(fichier)], [(centre, [], None)] * 140, tracker=t)
    assert t.appels == ["recentrer"]                   # une fois : puis pause avant une nouvelle proposition
    assert "Regard recentré" in espion.messages
    assert "recentrage proposé" in capsys.readouterr().out


def test_sans_fixation_du_centre_pas_de_recentrage(fichier, lancer):
    cfg = fichier.read_text(encoding="utf-8") + "avance:\n  confiance_delai_recentrage: 2\n"
    fichier.write_text(cfg, encoding="utf-8")
    t = TrackerBruite()
    lancer([str(fichier)], [(CASE_0, [], None)] * 140, tracker=t)
    assert t.appels == []


def test_retour_de_confiance_desactive_par_le_reglage(fichier, lancer, capsys):
    cfg = fichier.read_text(encoding="utf-8") + "avance:\n  confiance_halo: non\n  confiance_delai_recentrage: 2\n"
    fichier.write_text(cfg, encoding="utf-8")
    t = TrackerBruite()
    lancer([str(fichier)], [((400, 300), [], None)] * 140, tracker=t)
    assert t.appels == [] and "recentrage proposé" not in capsys.readouterr().out
