import pytest

from eyetracker import actions


@pytest.fixture(autouse=True)
def reglages_actions_isoles():
    """config.charger modifie les réglages globaux de actions (voix, telegram) : on les restaure."""
    avant = actions.etat()
    yield
    actions.configurer(**avant)
