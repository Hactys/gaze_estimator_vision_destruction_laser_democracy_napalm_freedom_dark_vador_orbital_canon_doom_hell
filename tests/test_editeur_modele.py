import pytest

from eyetracker import config
from eyetracker import editeur_modele as modele
from eyetracker.chemins import DOSSIER_CONFIG


@pytest.fixture(autouse=True)
def jeton(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:test")


@pytest.mark.parametrize("source", ["config.yaml", "exemples/config.toml", "exemples/config.json"])
@pytest.mark.parametrize("ext", ["yaml", "toml", "json"])
def test_aller_retour_sans_perte(source, ext, tmp_path):
    """Lire une configuration fournie puis l'écrire dans chaque format redonne les mêmes données,
    et le fichier écrit est accepté par l'application."""
    doc, avertissements = modele.ouvrir(str(DOSSIER_CONFIG / source))
    assert avertissements == []
    brut = doc.vers_brut()
    brut["voix"]["modele"] = ""   # chemin relatif au dossier config/, absent de tmp_path
    sortie = tmp_path / f"config.{ext}"
    modele.enregistrer(brut, str(sortie))
    relu, _ = modele.ouvrir(str(sortie))
    assert relu.vers_brut() == brut
    config.charger(str(sortie))


@pytest.mark.parametrize("texte", ['ecrire "Oui"', "ecrire 'L''eau'", "oui", "yes", "123", "a: b", "x # y",
                                   "- tiret", "[liste]", "{x}", "", " espace", "← Retour", "@canal", "*étoile"])
def test_textes_yaml_relus_a_l_identique(texte, tmp_path):
    doc = modele.Document()
    doc.valeurs["reglages"]["texte_retour"] = texte
    doc.menus[0]["boutons"] = [modele.nouveau_bouton(texte or "x", "afficher 'ok'")]
    chemin = tmp_path / "c.yaml"
    modele.enregistrer(doc.vers_brut(), str(chemin))
    relu, _ = modele.ouvrir(str(chemin))
    assert relu.valeurs["reglages"]["texte_retour"] == texte
    assert relu.menus[0]["boutons"][0]["texte"] == (texte or "x")


def test_renommer_menu_met_a_jour_les_actions_ouvrir():
    doc = modele.Document.exemple()
    assert doc.renommer_menu("Raccourcis", "Mes raccourcis")
    actions = [a for b in doc.menu("principal")["boutons"] for a in b["actions"]]
    assert "ouvrir 'Mes raccourcis'" in actions
    config.valider(doc.vers_brut(), str(DOSSIER_CONFIG / "config.yaml"))


def test_renommer_refuse_principal_et_doublon():
    doc = modele.Document.exemple()
    assert not doc.renommer_menu("principal", "Accueil")
    assert not doc.renommer_menu("Raccourcis", "principal")


def test_exemple_valide():
    config.valider(modele.Document.exemple().vers_brut(), str(DOSSIER_CONFIG / "config.yaml"))


def test_valeurs_illisibles_signalees():
    doc, avertissements = modele.Document.depuis_brut(
        {"ecran": {"plein_ecran": "peut-être", "inconnu": 1}, "menus": {"Autre": []}})
    assert doc.valeurs["ecran"]["plein_ecran"] == config.DEFAUTS["ecran"]["plein_ecran"]
    assert doc.noms_menus() == ["principal", "Autre"]
    assert len(avertissements) == 3


def test_destinataires_et_actions_multiples():
    doc = modele.Document()
    doc.destinataires = [["Famille", "123"], ["Groupe", "-100"], ["Canal", "@mon_canal"]]
    doc.menus[0]["boutons"] = [modele.nouveau_bouton("A", "attendre 1") | {"actions": ["attendre 1", "retour"]}]
    brut = doc.vers_brut()
    assert brut["telegram"]["destinataires"] == {"Famille": 123, "Groupe": -100, "Canal": "@mon_canal"}
    assert brut["menus"]["principal"][0]["action"] == ["attendre 1", "retour"]


def test_sauvegarde_bak(tmp_path):
    chemin = tmp_path / "config.yaml"
    chemin.write_text("# mes commentaires\nmenus: {principal: []}\n", encoding="utf-8")
    assert modele.enregistrer(modele.Document().vers_brut(), str(chemin))
    assert (tmp_path / "config.yaml.bak").read_text(encoding="utf-8").startswith("# mes commentaires")


# --- description des réglages ----------------------------------------------------------------
@pytest.mark.parametrize("section", list(config.DEFAUTS))
def test_chaque_reglage_a_un_libelle(section):
    """Un réglage ajouté à config.DEFAUTS doit être décrit pour apparaître proprement dans l'éditeur."""
    for chemin in modele.chemins_reglages(section):
        assert chemin in modele.REGLAGES, chemin
        assert modele.defaut(chemin) == modele.Document().lire(chemin)
    assert section in modele.TITRES_SECTIONS and section in modele.ENTETES_FICHIER


def test_chemins_reglages_dans_l_ordre_avec_sous_sections():
    chemins = modele.chemins_reglages("ecran")
    assert chemins[:3] == ["ecran.plein_ecran", "ecran.taille_fenetre", "ecran.grille"]
    assert "ecran.zone_morte.aplatissement_haut" in chemins and "ecran.zone_morte" not in chemins


def test_entiers_sont_des_reglages_entiers():
    for chemin in modele.ENTIERS:
        v = modele.defaut(chemin)
        assert all(isinstance(x, int) for x in (v if isinstance(v, list) else [v])), chemin


def test_exemple_action_sans_l_aide():
    for nom in ("touches", "ecrire", "ouvrir", "retour"):
        exemple = modele.exemple_action(nom)
        assert exemple.split()[0] == nom and "   " not in exemple
    from eyetracker import actions
    assert actions.analyser(modele.exemple_action("touches"), []) == ("touches", ["CTRL+C"])


# --- document : accès, menus -----------------------------------------------------------------
def test_lire_ecrire_par_chemin():
    doc = modele.Document()
    doc.ecrire("ecran.zone_morte.largeur", 40)
    doc.ecrire("reglages.duree_clic", 1.5)
    assert doc.lire("ecran.zone_morte.largeur") == 40
    assert doc.vers_brut()["ecran"]["zone_morte"]["largeur"] == 40
    assert config.DEFAUTS["ecran"]["zone_morte"]["largeur"] == 22      # les défauts ne sont pas modifiés


def test_nom_libre():
    doc = modele.Document()
    assert doc.nom_libre() == "Nouveau menu"
    doc.menus.append({"nom": "Nouveau menu", "boutons": []})
    doc.menus.append({"nom": "Nouveau menu 2", "boutons": []})
    assert doc.nom_libre() == "Nouveau menu 3"
    assert doc.nom_libre("principal") == "principal 2"


def test_menu_inconnu():
    assert modele.Document().menu("absent") is None


def test_renommer_avec_espaces_et_guillemets():
    doc = modele.Document.exemple()
    assert doc.renommer_menu("Raccourcis", "Mes raccourcis d'été")
    action = doc.menu("principal")["boutons"][4]["actions"][0]
    from eyetracker import actions
    assert actions.analyser(action, doc.noms_menus()) == ("ouvrir", ["Mes raccourcis d'été"])
    assert doc.renommer_menu("Mes raccourcis d'été", "R")
    assert doc.menu("principal")["boutons"][4]["actions"] == ["ouvrir R"]


def test_renommer_ne_touche_pas_aux_autres_actions():
    doc = modele.Document.exemple()
    doc.menus[0]["boutons"].append(modele.nouveau_bouton("x", 'ecrire "ouvrir Raccourcis"'))
    doc.menus[0]["boutons"].append(modele.nouveau_bouton("y", 'ouvrir "Raccourcis'))   # guillemet non fermé
    doc.menus[0]["boutons"].append(modele.nouveau_bouton("z", "ouvrir Raccourcis Autre"))
    assert doc.renommer_menu("Raccourcis", "R")
    assert [b["actions"][0] for b in doc.menus[0]["boutons"][-3:]] == [
        'ecrire "ouvrir Raccourcis"', 'ouvrir "Raccourcis', "ouvrir Raccourcis Autre"]


def test_renommer_refuse_menu_inconnu_et_nom_vide():
    doc = modele.Document.exemple()
    assert not doc.renommer_menu("absent", "X")
    assert not doc.renommer_menu("Raccourcis", "")
    assert doc.noms_menus() == ["principal", "Raccourcis"]


# --- conversion depuis le fichier ------------------------------------------------------------
@pytest.mark.parametrize("brut", [None, [], "texte", 3])
def test_fichier_sans_dictionnaire(brut):
    doc, avertissements = modele.Document.depuis_brut(brut)
    assert len(avertissements) == 1
    assert doc.vers_brut() == modele.Document().vers_brut()


def test_avertissements_detailles():
    doc, avert = modele.Document.depuis_brut({
        "inconnu": 1,
        "reglages": "pas un dict",
        "avance": {"camera": True, "images_par_seconde": "vite", "resolution_camera": [640]},
        "telegram": {"destinataires": ["Famille"]},
        "menus": {"principal": ["pas un bouton", {"texte": "ok", "action": "retour"}], "Autre": "illisible"},
    })
    assert any(a.startswith("inconnu : réglage inconnu") for a in avert)
    assert any(a.startswith("reglages : attendu") for a in avert)
    assert any(a.startswith("avance.camera : valeur") for a in avert)
    assert any(a.startswith("avance.images_par_seconde") for a in avert)
    assert any(a.startswith("avance.resolution_camera") for a in avert)
    assert "telegram.destinataires : illisible, ignoré" in avert
    assert "menus.principal : bouton illisible ignoré" in avert
    assert len(avert) == 7
    assert doc.valeurs["avance"]["camera"] == 0
    assert [b["texte"] for b in doc.menu("principal")["boutons"]] == ["ok"]
    assert doc.menu("Autre")["boutons"] == []


def test_menus_illisibles():
    doc, avert = modele.Document.depuis_brut({"menus": ["principal"]})
    assert avert == ["menus : illisibles, ignorés"]
    assert doc.noms_menus() == ["principal"]


@pytest.mark.parametrize("donne, attendu", [("2,5", 2.5), ("3", 3.0), (4, 4), (1.25, 1.25)])
def test_nombres_ecrits_en_texte(donne, attendu):
    doc, avert = modele.Document.depuis_brut({"reglages": {"duree_clic": donne}})
    assert avert == []
    assert doc.valeurs["reglages"]["duree_clic"] == attendu


@pytest.mark.parametrize("donne", [True, "deux", [1, 2]])
def test_nombre_illisible_remplace_par_le_defaut(donne):
    doc, avert = modele.Document.depuis_brut({"reglages": {"duree_clic": donne}})
    assert len(avert) == 1 and "duree_clic" in avert[0]
    assert doc.valeurs["reglages"]["duree_clic"] == config.DEFAUTS["reglages"]["duree_clic"]


def test_oui_non_et_textes():
    doc, avert = modele.Document.depuis_brut({"ecran": {"plein_ecran": "oui", "police": None, "theme": 3}})
    assert avert == []
    assert doc.valeurs["ecran"]["plein_ecran"] is True
    assert doc.valeurs["ecran"]["police"] == ""
    assert doc.valeurs["ecran"]["theme"] == "3"            # signalé ensuite par config.valider


def test_boutons_champs_optionnels_et_types():
    doc, avert = modele.Document.depuis_brut({"menus": {"principal": [
        {"texte": None, "action": None, "duree_clic": True, "couleur": None, "icone": None},
        {"texte": 12, "action": ["retour", 3], "duree_clic": 1.5, "couleur": "vert", "icone": "a.png"},
    ]}})
    assert avert == []
    vide, plein = doc.menu("principal")["boutons"]
    assert vide == {"texte": "", "actions": [], "couleur": "", "icone": "", "duree_clic": None}
    assert plein == {"texte": "12", "actions": ["retour", "3"], "couleur": "vert", "icone": "a.png",
                     "duree_clic": 1.5}


def test_noms_de_menus_et_destinataires_non_textes():
    doc, _ = modele.Document.depuis_brut({"menus": {"principal": [], 2024: []},
                                          "telegram": {"destinataires": {"Moi": 42, 7: "@canal"}}})
    assert doc.noms_menus() == ["principal", "2024"]
    assert doc.destinataires == [["Moi", "42"], ["7", "@canal"]]


# --- conversion vers le fichier --------------------------------------------------------------
def test_vers_brut_actions_vides_et_options():
    doc = modele.Document()
    doc.menus[0]["boutons"] = [
        modele.nouveau_bouton("A", "") | {"actions": ["  ", ""]},
        modele.nouveau_bouton("B", "retour") | {"icone": "b.png", "couleur": "#112233", "duree_clic": 0},
    ]
    a, b = doc.vers_brut()["menus"]["principal"]
    assert a == {"texte": "A", "action": []}                # actions vides retirées, options absentes
    assert b == {"texte": "B", "action": "retour", "icone": "b.png", "couleur": "#112233", "duree_clic": 0}


def test_vers_brut_identifiants_telegram():
    doc = modele.Document()
    doc.destinataires = [["A", " 12 "], ["B", "-5"], ["C", "@canal"], ["D", "1e3"]]
    assert doc.vers_brut()["telegram"]["destinataires"] == {"A": 12, "B": -5, "C": "@canal", "D": "1e3"}


def test_vers_brut_ne_partage_pas_les_valeurs():
    doc = modele.Document()
    brut = doc.vers_brut()
    brut["ecran"]["taille_fenetre"].append(1)
    assert doc.valeurs["ecran"]["taille_fenetre"] == [1280, 720]


# --- écriture des fichiers -------------------------------------------------------------------
@pytest.mark.parametrize("cle, attendu", [("principal", "principal"), ("Mes raccourcis", "Mes raccourcis"),
                                          ("yes", '"yes"'), ("123", '"123"'), ("a: b", '"a: b"'),
                                          ("", '""'), (" x", '" x"'), ("[x]", '"[x]"'), ("null", '"null"')])
def test_yaml_cle(cle, attendu):
    assert modele.yaml_cle(cle) == attendu
    import yaml
    assert yaml.safe_load(f"{modele.yaml_cle(cle)}: 1") == {cle: 1}


@pytest.mark.parametrize("valeur, attendu", [(True, "oui"), (False, "non"), (3, "3"), (2.5, "2.5"),
                                             ([1280, 720], "[1280, 720]"), ("sombre", "sombre"),
                                             ("", '""'), ("yes", '"yes"'), ("oui", "oui")])
def test_yaml_valeur(valeur, attendu):
    assert modele.yaml_valeur(valeur) == attendu


@pytest.mark.xfail(strict=True, reason="bug: yaml_valeur écrit les petits flottants avec repr() (« 1e-05 »), "
                                       "que PyYAML relit comme un texte : l'application refuse le fichier")
def test_petit_flottant_relu_comme_un_nombre(tmp_path):
    doc = modele.Document()
    doc.valeurs["reglages"]["tolerance_sortie"] = 0.00001   # saisi au clavier dans l'éditeur : accepté
    config.valider(doc.vers_brut(), str(tmp_path / "config.yaml"))
    chemin = tmp_path / "config.yaml"
    modele.enregistrer(doc.vers_brut(), str(chemin))
    assert config.charger(str(chemin)).reglages.tolerance_sortie == 0.00001


@pytest.mark.parametrize("ext", ["toml", "json"])
def test_petit_flottant_en_toml_et_json(ext, tmp_path):
    doc = modele.Document()
    doc.valeurs["reglages"]["tolerance_sortie"] = 0.00001
    chemin = tmp_path / f"config.{ext}"
    modele.enregistrer(doc.vers_brut(), str(chemin))
    assert config.charger(str(chemin)).reglages.tolerance_sortie == 0.00001


@pytest.mark.parametrize("ext", ["yaml", "toml", "json"])
def test_aller_retour_menus_et_noms_speciaux(ext, tmp_path):
    doc = modele.Document()
    doc.destinataires = [["Mamie Jo", "123"], ["Canal: infos", "@infos"]]
    doc.menus = [
        {"nom": "principal", "boutons": [modele.nouveau_bouton("Aller", "ouvrir 'Menu été'"),
                                         modele.nouveau_bouton("Rien", "") | {"actions": []}]},
        {"nom": "Menu été", "boutons": []},
        {"nom": "a.b", "boutons": [modele.nouveau_bouton("Dit \"oui\"", 'ecrire "oui"') | {"duree_clic": 1.5}]},
    ]
    chemin = tmp_path / f"config.{ext}"
    modele.enregistrer(doc.vers_brut(), str(chemin))
    relu, avert = modele.ouvrir(str(chemin))
    assert avert == []
    assert relu.vers_brut() == doc.vers_brut()
    assert sorted(relu.noms_menus()) == sorted(doc.noms_menus())


def test_yaml_commente_et_lisible(tmp_path):
    texte = modele.vers_yaml(modele.Document.exemple().vers_brut())
    assert texte.startswith("# ")
    assert "# ---- Menus " in texte
    assert "duree_clic: 2.0" in texte and "# secondes à fixer un bouton" in texte
    assert "plein_ecran: non" in texte
    assert "    - texte: Oui" in texte
    assert texte.endswith("\n") and not texte.endswith("\n\n")


def test_yaml_sans_menus_ni_destinataires():
    texte = modele.vers_yaml({"telegram": {"jeton": "", "destinataires": {}}, "menus": {}})
    assert "destinataires: {}" in texte and "menus: {}" in texte
    import yaml
    assert yaml.safe_load(texte) == {"telegram": {"jeton": "", "destinataires": {}}, "menus": {}}


def test_serialiser_extension_inconnue():
    with pytest.raises(ValueError, match="extension non reconnue"):
        modele.serialiser({}, "config.txt")
    assert modele.serialiser({"menus": {}}, "CONFIG.YML").startswith("# ")


def test_enregistrer_sans_bak_si_identique_ou_nouveau(tmp_path):
    chemin = tmp_path / "config.yaml"
    brut = modele.Document().vers_brut()
    assert not modele.enregistrer(brut, str(chemin))       # nouveau fichier
    assert not modele.enregistrer(brut, str(chemin))       # contenu identique
    assert not (tmp_path / "config.yaml.bak").exists()
    assert not (tmp_path / "config.yaml.tmp").exists()     # fichier temporaire remplacé


def test_enregistrer_extension_inconnue_ne_touche_a_rien(tmp_path):
    chemin = tmp_path / "config.txt"
    chemin.write_text("ancien", encoding="utf-8")
    with pytest.raises(ValueError):
        modele.enregistrer({}, str(chemin))
    assert chemin.read_text(encoding="utf-8") == "ancien"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.txt"]


def test_ouvrir_fichier_illisible(tmp_path):
    chemin = tmp_path / "config.yaml"
    chemin.write_text("ecran: [\n", encoding="utf-8")
    with pytest.raises(config.ErreurConfig):
        modele.ouvrir(str(chemin))


@pytest.mark.xfail(strict=True, reason="bug (mineur): vers_toml écrit les menus vides avant les autres "
                                       "(« X = [] » sous [menus]) : l'ordre des menus change à la relecture")
def test_ordre_des_menus_conserve_en_toml(tmp_path):
    doc = modele.Document()
    doc.menus = [{"nom": "principal", "boutons": [modele.nouveau_bouton("A", "ouvrir Brouillon")]},
                 {"nom": "Brouillon", "boutons": []}]
    chemin = tmp_path / "config.toml"
    modele.enregistrer(doc.vers_brut(), str(chemin))
    relu, _ = modele.ouvrir(str(chemin))
    assert relu.noms_menus() == ["principal", "Brouillon"]


@pytest.mark.parametrize("ext", ["yaml", "json"])
def test_ordre_des_menus_conserve(ext, tmp_path):
    doc = modele.Document()
    doc.menus = [{"nom": "principal", "boutons": [modele.nouveau_bouton("A", "ouvrir Brouillon")]},
                 {"nom": "Brouillon", "boutons": []}, {"nom": "Autre", "boutons": [modele.nouveau_bouton()]}]
    chemin = tmp_path / f"config.{ext}"
    modele.enregistrer(doc.vers_brut(), str(chemin))
    relu, _ = modele.ouvrir(str(chemin))
    assert relu.noms_menus() == ["principal", "Brouillon", "Autre"]
