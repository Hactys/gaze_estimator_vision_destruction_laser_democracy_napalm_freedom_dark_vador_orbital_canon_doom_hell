import pytest

from eyetracker import actions

MENUS = ["principal", "Raccourcis"]


@pytest.mark.parametrize("texte, attendu", [
    ("touches CTRL+C", ("touches", ["CTRL+C"])),
    ("touches CTRL+A CTRL+C", ("touches", ["CTRL+A", "CTRL+C"])),
    ('ecrire "Bonjour !"', ("ecrire", ["Bonjour !"])),
    ("ouvrir Raccourcis", ("ouvrir", ["Raccourcis"])),
    ("attendre 1.5", ("attendre", ["1.5"])),
    ("retour", ("retour", [])),
])
def test_analyser_actions_valides(texte, attendu):
    assert actions.analyser(texte, MENUS) == attendu


@pytest.mark.parametrize("texte, message", [
    ("", "action vide"),
    ("toucher CTRL+C", 'voulais-tu dire "touches"'),
    ("touches CTRL+ZZ", "inconnue"),
    ("ouvrir Inexistant", "n'existe pas"),
    ("attendre 120", "entre 0 et 60"),
    ("retour en_trop", "mauvais nombre d'arguments"),
    ('ecrire "non fermé', "guillemets mal fermés"),
])
def test_analyser_actions_invalides(texte, message):
    with pytest.raises(ValueError, match=message):
        actions.analyser(texte, MENUS)


def test_est_navigation():
    assert actions.est_navigation([("touches", ["CTRL+C"]), ("ouvrir", ["Raccourcis"])])
    assert not actions.est_navigation([("touches", ["CTRL+C"])])
