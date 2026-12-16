"""Validation et fusion de la configuration : valeurs par défaut, types, bornes, menus, boutons,
destinataires Telegram, voix, lecture des fichiers et rechargement à chaud."""
import copy
import os

import pytest

from eyetracker import actions, config


@pytest.fixture
def chemin(tmp_path):
    """Chemin (fictif) du fichier de configuration : sert à résoudre icônes et modèle de voix."""
    return str(tmp_path / "config.yaml")


def erreurs(brut, chemin):
    with pytest.raises(config.ErreurConfig) as e:
        config.valider(brut, chemin)
    return e.value.erreurs


def une_erreur(brut, chemin):
    (err,) = erreurs(brut, chemin)
    return err


def bouton(action, **autres):
    return {"menus": {"principal": [{"texte": "B", "action": action, **autres}]}}


# --- Valeurs par défaut et fusion --------------------------------------------------------------
def test_contenu_vide_donne_tous_les_defauts(chemin):
    cfg = config.valider({}, chemin)
    assert cfg.ecran.plein_ecran is False
    assert cfg.ecran.taille_fenetre == [1280, 720]
    assert cfg.ecran.grille == (2, 2)
    assert cfg.ecran.couleur_accent == (0x4F, 0x8E, 0xF7)
    assert cfg.ecran.zone_morte.largeur == 22
    assert cfg.reglages.duree_clic == 2.0
    assert cfg.reglages.texte_retour == "← Retour"
    assert cfg.avance.zone_safe == 110
    assert cfg.voix.vitesse == 1.0 and cfg.voix.modele == ""
    assert cfg.telegram.jeton == "" and vars(cfg.telegram.destinataires) == {}
    assert cfg.menus == {"principal": []}


def test_fusion_partielle_garde_les_autres_defauts(chemin):
    cfg = config.valider({"ecran": {"zone_morte": {"largeur": 30}, "theme": "clair"},
                          "avance": {"camera": 2}}, chemin)
    assert cfg.ecran.zone_morte.largeur == 30
    assert cfg.ecran.zone_morte.hauteur == 34            # voisine conservée
    assert cfg.ecran.theme == "clair"
    assert cfg.ecran.largeur_bandes == 7
    assert cfg.avance.camera == 2
    assert cfg.avance.images_par_seconde == 30


@pytest.mark.parametrize("section", ["ecran", "reglages", "avance", "voix", "telegram"])
def test_section_vide_donne_les_defauts(chemin, section):
    cfg = config.valider({section: None}, chemin)
    assert vars(getattr(cfg, section)).keys() >= config.DEFAUTS[section].keys()


def test_valider_ne_modifie_ni_les_defauts_ni_le_contenu(chemin):
    defauts = copy.deepcopy(config.DEFAUTS)
    brut = {"telegram": {"jeton": "1:a", "destinataires": {"Moi": 1}}, "ecran": {"grille": "3x3"},
            "voix": {"vitesse": 2}}
    copie = copy.deepcopy(brut)
    config.valider(brut, chemin)
    assert config.DEFAUTS == defauts
    assert brut == copie                                  # destinataires toujours présents


@pytest.mark.parametrize("valeur, attendu", [
    (True, True), (False, False), ("oui", True), ("Non", False), (" vrai ", True), ("faux", False),
    ("o", True), ("n", False), ("true", True), ("FALSE", False),
])
def test_booleens_en_francais(chemin, valeur, attendu):
    assert config.valider({"ecran": {"plein_ecran": valeur}}, chemin).ecran.plein_ecran is attendu


@pytest.mark.parametrize("valeur", ["peut-être", 1, 0, None, "1"])
def test_booleen_invalide(chemin, valeur):
    assert "ecran.plein_ecran : attendu : oui ou non" in une_erreur({"ecran": {"plein_ecran": valeur}}, chemin)


def test_nombres_acceptent_entiers_et_decimaux(chemin):
    cfg = config.valider({"reglages": {"duree_clic": 3}, "avance": {"zone_safe": 150.5}}, chemin)
    assert cfg.reglages.duree_clic == 3 and cfg.avance.zone_safe == 150.5


@pytest.mark.parametrize("valeur", ["2", True, None, [1], "deux"])
def test_nombre_invalide(chemin, valeur):
    err = une_erreur({"reglages": {"duree_clic": valeur}}, chemin)
    assert err.startswith("reglages.duree_clic : attendu un nombre")


@pytest.mark.parametrize("cle, valeur", [
    ("reglages.duree_clic", 0.1), ("reglages.duree_clic", 31), ("ecran.taille_texte", 29),
    ("avance.zone_safe", 99), ("avance.zone_safe", 301), ("ecran.zone_morte.aplatissement_haut", 1.5),
    ("voix.vitesse", 0.2), ("voix.vitesse", 5), ("avance.seuil_clignement", float("nan")),
])
def test_bornes_numeriques(chemin, cle, valeur):
    *sections, nom = cle.split(".")
    brut = d = {}
    for s in sections:
        d = d.setdefault(s, {})
    d[nom] = valeur
    assert une_erreur(brut, chemin).startswith(f"{cle} : doit être entre")


@pytest.mark.parametrize("cle, valeur", [
    ("reglages.duree_clic", 0.2), ("reglages.duree_clic", 30), ("avance.zone_safe", 100),
    ("avance.zone_safe", 300), ("voix.vitesse", 0.25), ("voix.vitesse", 4),
])
def test_bornes_incluses(chemin, cle, valeur):
    section, nom = cle.split(".")
    cfg = config.valider({section: {nom: valeur}}, chemin)
    assert getattr(getattr(cfg, section), nom) == valeur


def test_toutes_les_bornes_designent_un_reglage_numerique():
    for cle, (lo, hi) in config.BORNES.items():
        v = config.DEFAUTS
        for morceau in cle.split("."):
            v = v[morceau]
        assert isinstance(v, (int, float)) and not isinstance(v, bool), cle
        assert lo <= v <= hi, f"la valeur par défaut de {cle} sort de ses bornes"


@pytest.mark.parametrize("valeur", [[1280], [1280, 720, 3], [1280, "720"], [True, 720], "1280x720", 1280])
def test_liste_de_nombres_invalide(chemin, valeur):
    err = une_erreur({"ecran": {"taille_fenetre": valeur}}, chemin)
    assert err == "ecran.taille_fenetre : attendu une liste de 2 nombres, ex : [1280, 720]"


def test_texte_converti_et_none_vide(chemin):
    cfg = config.valider({"ecran": {"police": 12}, "reglages": {"texte_retour": None}}, chemin)
    assert cfg.ecran.police == "12" and cfg.reglages.texte_retour == ""


@pytest.mark.parametrize("valeur", ["bleu", None, "Sombre"])
def test_choix_du_theme(chemin, valeur):
    assert "ecran.theme : choix possibles : sombre, clair" in une_erreur({"ecran": {"theme": valeur}}, chemin)


def test_reglage_inconnu_avec_suggestion(chemin):
    assert une_erreur({"ecran": {"grile": "2x2"}}, chemin) == 'ecran.grile : réglage inconnu, voulais-tu dire "grille" ?'


def test_reglage_inconnu_imbrique(chemin):
    err = une_erreur({"ecran": {"zone_morte": {"largeurr": 10}}}, chemin)
    assert err.startswith('ecran.zone_morte.largeurr : réglage inconnu, voulais-tu dire "largeur"')


def test_section_inconnue_sans_suggestion_liste_les_sections(chemin):
    err = une_erreur({"zzz": 1}, chemin)
    assert err == "zzz : réglage inconnu (connus : ecran, reglages, avance, voix, telegram)"


@pytest.mark.xfail(strict=True, reason="bug: « menus » est retiré des sections avant _fusionner (config.py:367), "
                                       "donc une faute de frappe comme « menu: » ne suggère jamais « menus »")
def test_faute_de_frappe_sur_menus_suggere_menus(chemin):
    assert 'voulais-tu dire "menus"' in une_erreur({"menu": {"principal": []}}, chemin)


@pytest.mark.parametrize("valeur", [3, "texte", [1, 2]])
def test_section_qui_n_est_pas_un_dictionnaire(chemin, valeur):
    assert une_erreur({"ecran": valeur}, chemin) == "ecran : attendu une liste de réglages « clé: valeur »"


@pytest.mark.parametrize("brut", [[], "texte", None, 3])
def test_racine_qui_n_est_pas_un_dictionnaire(chemin, brut):
    with pytest.raises(config.ErreurConfig, match="le fichier doit contenir des réglages"):
        config.valider(brut, chemin)


def test_valeur_fautive_remplacee_par_le_defaut_et_erreurs_comptees(chemin):
    errs = erreurs({"reglages": {"duree_clic": 0, "duree_message": "x"}, "ecran": {"theme": "bleu"}}, chemin)
    assert len(errs) == 3
    with pytest.raises(config.ErreurConfig, match=r"^3 erreur\(s\) dans .*config.yaml :\n  - "):
        config.valider({"reglages": {"duree_clic": 0, "duree_message": "x"}, "ecran": {"theme": "bleu"}}, chemin)


@pytest.mark.xfail(strict=True, reason="bug suspecté: les réglages entiers (avance.camera, voir ENTIERS dans "
                                       "editeur_modele.py) acceptent un décimal ; main.py passe avance.camera tel "
                                       "quel à la caméra")
def test_camera_doit_etre_un_entier(chemin):
    une_erreur({"avance": {"camera": 1.5}}, chemin)


# --- Grille et couleur d'accent ----------------------------------------------------------------
@pytest.mark.parametrize("texte, attendu", [
    ("2x2", (2, 2)), ("2X3", (2, 3)), ("3×1", (3, 1)), (" 4 x 4 ", (4, 4)), ("1x1", (1, 1)),
])
def test_grille(chemin, texte, attendu):
    assert config.valider({"ecran": {"grille": texte}}, chemin).ecran.grille == attendu


@pytest.mark.parametrize("texte, message", [
    ("0x2", "entre 1 et 4"), ("5x1", "entre 1 et 4"), ("2x2x2", "attendu lignes x colonnes"),
    ("deux", "attendu lignes x colonnes"), ("2*2", "attendu lignes x colonnes"),
])
def test_grille_invalide(chemin, texte, message):
    err = une_erreur({"ecran": {"grille": texte}}, chemin)
    assert err.startswith("ecran.grille : ") and message in err


def test_couleur_accent_nommee_et_invalide(chemin):
    assert config.valider({"ecran": {"couleur_accent": "Vert"}}, chemin).ecran.couleur_accent == (0x30, 0xA4, 0x6C)
    assert une_erreur({"ecran": {"couleur_accent": "#12345"}}, chemin).startswith("ecran.couleur_accent : couleur")


@pytest.mark.parametrize("valeur", ["#12345", "#1234567", "123456", "#GGGGGG", "", None])
def test_lire_couleur_formats_invalides(valeur):
    with pytest.raises(ValueError, match="noms connus"):
        config.lire_couleur(valeur)


def test_toutes_les_couleurs_nommees_sont_valides():
    for nom in config.COULEURS:
        assert len(config.lire_couleur(nom.upper())) == 3


# --- Voix --------------------------------------------------------------------------------------
def test_modele_de_voix_relatif_au_fichier(tmp_path, chemin):
    (tmp_path / "voix").mkdir()
    (tmp_path / "voix" / "fr.onnx").write_bytes(b"")
    cfg = config.valider({"voix": {"modele": "voix/fr.onnx"}}, chemin)
    assert cfg.voix.modele == str(tmp_path / "voix" / "fr.onnx")


def test_modele_de_voix_absolu(tmp_path, chemin):
    modele = tmp_path / "ailleurs.onnx"
    modele.write_bytes(b"")
    autre = str(tmp_path / "sous" / "config.yaml")
    assert config.valider({"voix": {"modele": str(modele)}}, autre).voix.modele == str(modele)


def test_modele_de_voix_tilde(tmp_path, chemin, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "fr.onnx").write_bytes(b"")
    assert config.valider({"voix": {"modele": "~/fr.onnx"}}, chemin).voix.modele == str(tmp_path / "fr.onnx")


def test_modele_de_voix_introuvable(chemin):
    assert une_erreur({"voix": {"modele": "absent.onnx"}}, chemin).startswith("voix.modele : fichier introuvable")


# --- Destinataires Telegram --------------------------------------------------------------------
def test_destinataires_valides(chemin):
    cfg = config.valider({"telegram": {"destinataires": {
        "Famille": 123456789, "Groupe": -1001234567890, "Texte": " 42 ", "Canal": " @mon_canal ", 7: 8,
    }}}, chemin)
    # dans l'objet de configuration, les destinataires deviennent un espace de noms (comme les sections)
    assert vars(cfg.telegram.destinataires) == {"Famille": 123456789, "Groupe": -1001234567890, "Texte": 42,
                                                "Canal": "@mon_canal", "7": 8}


@pytest.mark.parametrize("ident", [True, 1.5, "@abc", "abc", None, "", [1]])
def test_destinataire_invalide(chemin, ident):
    err = une_erreur({"telegram": {"destinataires": {"Moi": ident}}}, chemin)
    assert err.startswith("telegram.destinataires.Moi : identifiant")


def test_destinataires_pas_un_dictionnaire(chemin):
    err = une_erreur({"telegram": {"destinataires": [1, 2]}}, chemin)
    assert err == "telegram.destinataires : attendu une liste « Nom: identifiant »"


def test_telegram_non_dictionnaire_n_empeche_pas_la_suite(chemin):
    assert une_erreur({"telegram": "jeton"}, chemin).startswith("telegram : attendu")


# --- Transmission des réglages aux actions -----------------------------------------------------
def test_reglages_voix_et_telegram_transmis_aux_actions(chemin):
    config.valider({"voix": {"vitesse": 1.5, "lecteur": "aplay"},
                    "telegram": {"jeton": "1:a", "destinataires": {"Moi": 5}}}, chemin)
    etat = actions.etat()
    assert etat["voix"]["vitesse"] == 1.5 and etat["voix"]["lecteur"] == "aplay"
    assert etat["telegram"] == {"jeton": "1:a", "destinataires": {"Moi": 5}}


def test_destinataires_connus_avant_l_analyse_des_menus(chemin, monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    brut = {"telegram": {"jeton": "1:a", "destinataires": {"Famille": 5}},
            **bouton('telegram "Bonjour" Famille')}
    assert config.valider(brut, chemin).menus["principal"][0].etapes == [("telegram", ["Bonjour", "Famille"])]


def test_bouton_telegram_sans_jeton(chemin, monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    brut = {"telegram": {"destinataires": {"Famille": 5}}, **bouton('telegram "Bonjour"')}
    assert "jeton du bot absent" in une_erreur(brut, chemin)


def test_configuration_invalide_restaure_les_reglages_precedents(chemin):
    config.valider({"voix": {"vitesse": 1.5}, "telegram": {"jeton": "1:ancien"}}, chemin)
    avant = actions.etat()
    with pytest.raises(config.ErreurConfig):
        config.valider({"voix": {"vitesse": 3}, "telegram": {"jeton": "2:nouveau"},
                        "ecran": {"theme": "bleu"}}, chemin)
    assert actions.etat() == avant


# --- Menus et boutons --------------------------------------------------------------------------
def test_bouton_complet(tmp_path, chemin):
    (tmp_path / "icones").mkdir()
    (tmp_path / "icones" / "lampe.png").write_bytes(b"")
    cfg = config.valider({"menus": {"principal": [
        {"texte": "Lampe", "action": "gpio_allumer 17", "icone": "icones/lampe.png", "duree_clic": 1.5,
         "couleur": "jaune"},
    ]}}, chemin)
    (b,) = cfg.menus["principal"]
    assert b == config.Bouton("Lampe", [("gpio_allumer", ["17"])], str(tmp_path / "icones" / "lampe.png"), 1.5,
                              (0xF5, 0xD9, 0x0A))
    assert not b.navigue and not b.est_retour


def test_bouton_icone_sans_texte(tmp_path, chemin):
    (tmp_path / "i.png").write_bytes(b"")
    (b,) = config.valider({"menus": {"principal": [{"action": "accueil", "icone": "i.png"}]}},
                          chemin).menus["principal"]
    assert b.texte == "" and b.icone == str(tmp_path / "i.png") and b.navigue


def test_sequence_d_actions(chemin):
    cfg = config.valider(bouton(["touches CTRL+A", "attendre 0.5", 'ecrire "x"', "ouvrir principal"]), chemin)
    b = cfg.menus["principal"][0]
    assert b.etapes == [("touches", ["CTRL+A"]), ("attendre", ["0.5"]), ("ecrire", ["x"]), ("ouvrir", ["principal"])]
    assert b.navigue


def test_sequence_signale_chaque_action_fautive(chemin):
    errs = erreurs(bouton(["touches CTRL+A", "toucher B", "attendre 99"]), chemin)
    assert len(errs) == 2
    assert all(e.startswith("menus.principal, bouton 1 « B » : ") for e in errs)


def test_texte_retour_personnalise_et_ordre_des_menus(chemin):
    cfg = config.valider({"reglages": {"texte_retour": "Revenir"}, "menus": {
        "principal": [{"texte": "A", "action": "ouvrir Lumières"}],
        "Lumières": [{"texte": "Salon", "action": "ouvrir Salon"}],
        "Salon": None,
    }}, chemin)
    assert list(cfg.menus) == ["principal", "Lumières", "Salon"]
    retour, salon = cfg.menus["Lumières"]
    assert retour.texte == "Revenir" and retour.etapes == [("retour", [])] and retour.est_retour
    assert [b.est_retour for b in cfg.menus["Salon"]] == [True]


def test_ouvrir_un_menu_avec_espaces(chemin):
    cfg = config.valider({"menus": {"principal": [{"texte": "A", "action": 'ouvrir "Mes lumières"'}],
                                    "Mes lumières": []}}, chemin)
    assert cfg.menus["principal"][0].etapes == [("ouvrir", ["Mes lumières"])]


def test_texte_numerique_converti(chemin):
    assert config.valider(bouton("retour", texte=42), chemin).menus["principal"][0].texte == "42"


@pytest.mark.parametrize("brut, message", [
    ({"menus": [1, 2]}, "menus : attendu une liste de menus"),
    ({"menus": {"Autre": []}}, 'menus : il manque le menu "principal"'),
    ({"menus": {"principal": "texte"}}, "menus.principal : attendu une liste de boutons"),
    ({"menus": {"principal": ["touches CTRL+C"]}}, "menus.principal, bouton 1 : attendu « texte: ... »"),
    ({"menus": {"principal": [{"texte": "A"}]}}, "menus.principal, bouton 1 « A » : il manque « action: ... »"),
    ({"menus": {"principal": [{"texte": "A", "action": "retour", "icon": "x.png"}]}},
     'réglage "icon" inconnu, voulais-tu dire "icone" ?'),
    ({"menus": {"principal": [{"texte": "A", "action": "retour", "zzz": 1}]}},
     "(connus : texte, action, icone, duree_clic, couleur)"),
    ({"menus": {"principal": [{"texte": "A", "action": "retour", "icone": "absente.png"}]}}, "icône introuvable"),
    ({"menus": {"principal": [{"texte": "A", "action": "retour", "couleur": "fuchsia"}]}}, 'couleur "fuchsia"'),
    ({"menus": {"principal": [{"action": "retour"}]}}, "il faut au moins un texte ou une icône"),
    ({"menus": {"principal": [{"texte": "", "action": "retour"}]}}, "il faut au moins un texte ou une icône"),
    ({"menus": {"principal": [{"texte": "A", "action": "ouvrir Inconnu"}]}}, 'le menu "Inconnu" n\'existe pas'),
])
def test_erreurs_de_menus(chemin, brut, message):
    assert message in une_erreur(brut, chemin)


@pytest.mark.parametrize("duree", [0.1, 31, "2", True])
def test_duree_clic_du_bouton_invalide(chemin, duree):
    assert "duree_clic doit être un nombre entre 0.2 et 30" in une_erreur(bouton("retour", duree_clic=duree), chemin)


@pytest.mark.parametrize("duree", [0.2, 30, 5])
def test_duree_clic_du_bouton_bornes(chemin, duree):
    assert config.valider(bouton("retour", duree_clic=duree), chemin).menus["principal"][0].duree_clic == duree


def test_menus_absents_ou_vides(chemin):
    assert config.valider({"menus": None}, chemin).menus == {"principal": []}
    assert config.valider({"menus": {}}, chemin).menus == {"principal": []}
    assert config.valider({"menus": {"principal": None}}, chemin).menus == {"principal": []}


def test_bouton_est_navigation_calcule():
    assert config.Bouton("A", [("accueil", [])]).navigue
    assert not config.Bouton("A", [("touches", ["A"])]).navigue


@pytest.mark.xfail(strict=True, reason="bug: un nom de menu non textuel (clé YAML « 2: ») fait planter "
                                       "difflib.get_close_matches dans _verifier_ouvrir (TypeError au lieu "
                                       "d'ErreurConfig) ; les noms de menus ne sont pas convertis en texte")
def test_nom_de_menu_numerique(chemin):
    brut = {"menus": {"principal": [{"texte": "A", "action": "ouvrir 2"}], 2: [{"texte": "B", "action": "retour"}]}}
    try:
        config.valider(brut, chemin)
    except config.ErreurConfig:
        pass


# --- Fichiers ----------------------------------------------------------------------------------
def test_extension_non_reconnue(tmp_path):
    f = tmp_path / "config.ini"
    f.write_text("[ecran]\n")
    with pytest.raises(config.ErreurConfig, match="extension « .ini » non reconnue"):
        config.charger(str(f))


def test_extension_insensible_a_la_casse_et_yml(tmp_path):
    f = tmp_path / "CONFIG.YML"
    f.write_text("ecran:\n  grille: 3x2\n", encoding="utf-8")
    assert config.charger(str(f)).ecran.grille == (3, 2)


@pytest.mark.parametrize("nom", ["config.yaml", "config.json", "config.toml"])
def test_fichier_non_utf8(tmp_path, nom):
    f = tmp_path / nom
    f.write_bytes("texte_retour = 'é'".encode("latin-1"))
    with pytest.raises(config.ErreurConfig, match="UTF-8"):
        config.charger(str(f))


def test_bom_utf8_tolere(tmp_path):
    f = tmp_path / "config.json"
    f.write_bytes('{"reglages": {"texte_retour": "Arrière"}}'.encode("utf-8-sig"))
    assert config.charger(str(f)).reglages.texte_retour == "Arrière"


@pytest.mark.parametrize("contenu", ["", "# que des commentaires\n"])
def test_yaml_vide(tmp_path, contenu):
    f = tmp_path / "config.yaml"
    f.write_text(contenu, encoding="utf-8")
    assert config.charger(str(f)).menus == {"principal": []}


@pytest.mark.parametrize("nom, contenu", [("config.json", "[1, 2]"), ("config.yaml", "- a\n- b\n"),
                                          ("config.json", "null")])
def test_fichier_dont_la_racine_n_est_pas_un_dictionnaire(tmp_path, nom, contenu):
    f = tmp_path / nom
    f.write_text(contenu, encoding="utf-8")
    with pytest.raises(config.ErreurConfig, match="le fichier doit contenir des réglages"):
        config.charger(str(f))


def test_erreur_de_syntaxe_yaml_donne_la_position(tmp_path):
    f = tmp_path / "config.yaml"
    f.write_text("ecran:\n  grille: 2x2\n    theme: clair\n", encoding="utf-8")
    with pytest.raises(config.ErreurConfig, match=r"erreur de syntaxe \(ligne 3, colonne \d+\)\.\nVérifie l'indentation"):
        config.charger(str(f))


def test_erreur_de_syntaxe_json_donne_la_position(tmp_path):
    f = tmp_path / "config.json"
    f.write_text('{\n  "ecran": {"grille": "2x2",}\n}', encoding="utf-8")
    with pytest.raises(config.ErreurConfig, match=r"\(ligne 2, colonne \d+ : .*\)\.\nVérifie les guillemets doubles"):
        config.charger(str(f))


def test_toml_complet(tmp_path):
    f = tmp_path / "config.toml"
    f.write_text('[ecran]\ngrille = "1x3"\nplein_ecran = true\n\n'
                 '[[menus.principal]]\ntexte = "Copier"\naction = ["touches CTRL+C", "attendre 1"]\n',
                 encoding="utf-8")
    cfg = config.charger(str(f))
    assert cfg.ecran.grille == (1, 3) and cfg.ecran.plein_ecran is True
    assert cfg.menus["principal"][0].etapes == [("touches", ["CTRL+C"]), ("attendre", ["1"])]


def test_chercher_ordre_de_priorite(tmp_path):
    for nom in ("config.json", "config.toml", "config.yml"):
        (tmp_path / nom).write_text("")
    assert config.chercher(tmp_path) == str(tmp_path / "config.yml")
    (tmp_path / "config.yaml").write_text("")
    assert config.chercher(tmp_path) == str(tmp_path / "config.yaml")


def test_chercher_dossier_vide_propose_config_yaml(tmp_path):
    assert config.chercher(tmp_path) == str(tmp_path / "config.yaml")


def test_erreur_config_garde_la_liste_des_erreurs():
    assert config.ErreurConfig("seule").erreurs == ["seule"]
    assert config.ErreurConfig("titre", ["a", "b"]).erreurs == ["a", "b"]


# --- Rechargement à chaud ----------------------------------------------------------------------
def ecrire(f, texte, mtime_ns):
    f.write_text(texte, encoding="utf-8")
    os.utime(f, ns=(mtime_ns, mtime_ns))


def test_surveillant_recharge_quand_le_fichier_change(tmp_path):
    f = tmp_path / "config.yaml"
    ecrire(f, "ecran:\n  grille: 2x2\n", 1_000_000_000)
    s = config.Surveillant(str(f), periode=0.5)
    assert s.verifier(now=0.0) is None                     # rien n'a changé
    ecrire(f, "ecran:\n  grille: 3x3\n", 2_000_000_000)
    assert s.verifier(now=0.1) is None                     # trop tôt : pas relu
    cfg = s.verifier(now=0.6)
    assert cfg.ecran.grille == (3, 3)
    assert s.verifier(now=1.2) is None                     # déjà pris en compte


def test_surveillant_detecte_un_changement_de_taille_a_date_egale(tmp_path):
    f = tmp_path / "config.yaml"
    ecrire(f, "ecran:\n  grille: 2x2\n", 1_000_000_000)
    s = config.Surveillant(str(f))
    ecrire(f, "ecran:\n  grille: 2x3\n  theme: clair\n", 1_000_000_000)
    assert s.verifier(now=10.0).ecran.theme == "clair"


def test_surveillant_fichier_supprime_puis_recree(tmp_path):
    f = tmp_path / "config.yaml"
    ecrire(f, "", 1_000_000_000)
    s = config.Surveillant(str(f))
    f.unlink()
    assert s.verifier(now=1.0) is None                     # absent (éditeur en train de remplacer)
    ecrire(f, "ecran:\n  theme: clair\n", 3_000_000_000)
    assert s.verifier(now=2.0).ecran.theme == "clair"


def test_surveillant_fichier_cree_apres_le_demarrage(tmp_path):
    f = tmp_path / "config.yaml"
    s = config.Surveillant(str(f))
    assert s.verifier(now=0.0) is None
    ecrire(f, "ecran:\n  grille: 1x1\n", 1_000_000_000)
    assert s.verifier(now=1.0).ecran.grille == (1, 1)


def test_surveillant_fichier_invalide_puis_corrige(tmp_path):
    f = tmp_path / "config.yaml"
    ecrire(f, "", 1_000_000_000)
    s = config.Surveillant(str(f))
    ecrire(f, "ecran:\n  theme: bleu\n", 2_000_000_000)
    with pytest.raises(config.ErreurConfig):
        s.verifier(now=1.0)
    assert s.verifier(now=2.0) is None                     # pas de nouvelle tentative sans modification
    ecrire(f, "ecran:\n  theme: clair\n", 3_000_000_000)
    assert s.verifier(now=3.0).ecran.theme == "clair"


def test_surveillant_horloge_par_defaut(tmp_path):
    f = tmp_path / "config.yaml"
    ecrire(f, "", 1_000_000_000)
    s = config.Surveillant(str(f), periode=0)
    assert s.verifier() is None


def test_nouveaux_reglages_de_recalibration_et_filtre(chemin):
    av = config.valider({}, chemin).avance
    assert av.filtre_stabilite_vertical == 0.0
    assert av.recalibration_mise_en_place == 60.0 and av.recalibration_mise_en_place_facteur == 2.0
    assert av.controle_calibration is True
    av = config.valider({"avance": {"filtre_stabilite_vertical": 0.3, "recalibration_mise_en_place": 0,
                                    "recalibration_mise_en_place_facteur": 1, "controle_calibration": False}},
                        chemin).avance
    assert (av.filtre_stabilite_vertical, av.recalibration_mise_en_place) == (0.3, 0)
    assert av.controle_calibration is False


@pytest.mark.parametrize("cle, valeur", [("filtre_stabilite_vertical", 6), ("filtre_stabilite_vertical", -0.1),
                                         ("recalibration_mise_en_place", -1),
                                         ("recalibration_mise_en_place_facteur", 0.5)])
def test_nouveaux_reglages_hors_bornes(chemin, cle, valeur):
    assert cle in une_erreur({"avance": {cle: valeur}}, chemin)
