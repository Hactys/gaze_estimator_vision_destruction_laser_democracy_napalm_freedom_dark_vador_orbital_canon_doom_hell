import pytest

pytest.importorskip("pygame")
from eyetracker.main import ModeSafe  # noqa: E402


@pytest.mark.parametrize("gaze, hors", [
    ((0.5, 0.5), False),
    ((0.0, 1.0), False),
    ((-0.05, 1.05), False),   # limite exacte de la zone à 110 %
    ((-0.06, 0.5), True),
    ((0.5, 1.06), True),
])
def test_hors_zone_110(gaze, hors):
    assert ModeSafe.hors_zone(gaze, 110) is hors


def test_zone_100_est_l_ecran():
    assert not ModeSafe.hors_zone((1.0, 0.0), 100)
    assert ModeSafe.hors_zone((1.01, 0.5), 100)


def test_activation_apres_le_delai():
    s = ModeSafe()
    assert s.update((1.2, 0.5), 0.0, 110, 0.3) is True
    assert not s.actif                      # hors zone mais pas encore safe
    s.update((1.2, 0.5), 0.2, 110, 0.3)
    assert not s.actif
    s.update((1.2, 0.5), 0.31, 110, 0.3)
    assert s.actif


def test_retour_dans_la_zone_desactive_et_remet_le_chrono():
    s = ModeSafe()
    s.update((-0.5, 0.5), 0.0, 110, 0.3)
    s.update((-0.5, 0.5), 1.0, 110, 0.3)
    assert s.actif
    assert s.update((0.5, 0.5), 1.1, 110, 0.3) is False
    assert not s.actif
    s.update((-0.5, 0.5), 1.2, 110, 0.3)    # nouvelle sortie : le délai repart de zéro
    assert not s.actif


def test_delai_nul_active_immediatement():
    s = ModeSafe()
    s.update((0.5, 2.0), 0.0, 110, 0)
    assert s.actif


def test_zone_200_et_300():
    assert not ModeSafe.hors_zone((-0.5, 1.5), 200)
    assert ModeSafe.hors_zone((-0.51, 0.5), 200)
    assert not ModeSafe.hors_zone((2.0, -1.0), 300)
    assert ModeSafe.hors_zone((2.01, 0.5), 300)


def test_hors_zone_sur_un_seul_axe():
    assert ModeSafe.hors_zone((0.5, -0.2), 110)
    assert ModeSafe.hors_zone((1.2, 0.5), 110)


def test_etat_initial_et_reset():
    s = ModeSafe()
    assert not s.actif and s.depuis is None
    s.update((2.0, 0.5), 0.0, 110, 0)
    assert s.actif and s.depuis == 0.0
    s.reset()
    assert not s.actif and s.depuis is None


def test_activation_exactement_au_delai():
    s = ModeSafe()
    s.update((2.0, 0.5), 1.0, 110, 0.5)
    s.update((2.0, 0.5), 1.5, 110, 0.5)
    assert s.actif


def test_reste_actif_tant_que_hors_zone():
    s = ModeSafe()
    for t in (0.0, 0.4, 1.0, 5.0):
        assert s.update((0.5, -1.0), t, 110, 0.3) is True
    assert s.actif and s.depuis == 0.0       # le chrono part de la première sortie


def test_dans_la_zone_ne_s_active_jamais():
    s = ModeSafe()
    for t in range(10):
        assert s.update((0.5, 0.5), float(t), 110, 0) is False
    assert not s.actif
