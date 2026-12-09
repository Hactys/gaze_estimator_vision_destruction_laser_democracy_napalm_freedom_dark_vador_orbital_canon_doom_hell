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
