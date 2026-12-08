import pytest

from eyetracker import config
from eyetracker.chemins import DOSSIER_CONFIG


@pytest.mark.parametrize("nom", ["config.yaml", "exemples/config.toml", "exemples/config.json"])
def test_configurations_fournies_valides(nom, monkeypatch):
    # les boutons « telegram » exigent un jeton ; il n'est jamais écrit dans le dépôt
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:test")
    cfg = config.charger(str(DOSSIER_CONFIG / nom))
    assert "principal" in cfg.menus
    assert all(isinstance(b, config.Bouton) for b in cfg.menus["principal"])


def test_chargements_successifs_independants(tmp_path):
    """Rechargement à chaud : un chargement ne doit pas modifier les valeurs par défaut."""
    absent = str(tmp_path / "absent.yaml")
    assert config.charger(absent).ecran.couleur_accent == config.charger(absent).ecran.couleur_accent


def test_chercher_trouve_config_yaml_du_depot():
    assert config.chercher(DOSSIER_CONFIG) == str(DOSSIER_CONFIG / "config.yaml")


def test_chercher_prend_le_premier_format_present(tmp_path):
    (tmp_path / "config.toml").write_text("")
    assert config.chercher(tmp_path) == str(tmp_path / "config.toml")


def test_fichier_absent_donne_les_reglages_par_defaut(tmp_path):
    cfg = config.charger(str(tmp_path / "absent.yaml"))
    assert cfg.ecran.grille == (2, 2)
    assert cfg.menus == {"principal": []}


def test_sous_menu_recoit_un_bouton_retour(tmp_path):
    chemin = tmp_path / "config.yaml"
    chemin.write_text(
        "menus:\n"
        "  principal:\n"
        "    - texte: Raccourcis\n"
        "      action: ouvrir Raccourcis\n"
        "  Raccourcis:\n"
        "    - texte: Copier\n"
        "      action: touches CTRL+C\n",
        encoding="utf-8",
    )
    cfg = config.charger(str(chemin))
    assert cfg.menus["principal"][0].navigue
    retour, copier = cfg.menus["Raccourcis"]
    assert retour.est_retour
    assert copier.etapes == [("touches", ["CTRL+C"])]


def test_erreurs_regroupees_et_lisibles(tmp_path):
    chemin = tmp_path / "config.yaml"
    chemin.write_text(
        "ecran:\n"
        "  grille: 9x9\n"
        "menus:\n"
        "  principal:\n"
        "    - texte: A\n"
        "      action: toucher CTRL+C\n",
        encoding="utf-8",
    )
    with pytest.raises(config.ErreurConfig) as e:
        config.charger(str(chemin))
    message = str(e.value)
    assert "2 erreur(s)" in message
    assert "ecran.grille" in message
    assert 'voulais-tu dire "touches"' in message


@pytest.mark.parametrize("contenu, extension", [
    ("menus: [\n", ".yaml"),
    ("{,}", ".json"),
    ("menus = [", ".toml"),
])
def test_erreur_de_syntaxe(tmp_path, contenu, extension):
    chemin = tmp_path / f"config{extension}"
    chemin.write_text(contenu, encoding="utf-8")
    with pytest.raises(config.ErreurConfig, match="erreur de syntaxe"):
        config.charger(str(chemin))


@pytest.mark.parametrize("valeur, attendu", [
    ("#4F8EF7", (0x4F, 0x8E, 0xF7)),
    ("  #ffffff ", (255, 255, 255)),
])
def test_lire_couleur(valeur, attendu):
    assert config.lire_couleur(valeur) == attendu


def test_lire_couleur_nommee():
    assert len(config.lire_couleur("rouge")) == 3


def test_lire_couleur_invalide():
    with pytest.raises(ValueError):
        config.lire_couleur("pas-une-couleur")
