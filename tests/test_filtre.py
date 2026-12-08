import pytest

pytest.importorskip("mediapipe")
from eyetracker.utils import OneEuroFilter  # noqa: E402


def test_premiere_valeur_inchangee():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0, d_cutoff=1.0)
    assert f(5.0, 0.0) == 5.0


def test_signal_constant_reste_constant():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0, d_cutoff=1.0)
    for i in range(50):
        y = f(3.0, i / 30)
    assert y == pytest.approx(3.0)


def test_lisse_un_saut_puis_converge():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0, d_cutoff=1.0)
    f(0.0, 0.0)
    premier = f(1.0, 1 / 30)
    assert 0.0 < premier < 1.0
    for i in range(2, 300):
        y = f(1.0, i / 30)
    assert y == pytest.approx(1.0, abs=1e-3)


def test_reset_oublie_l_historique():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0, d_cutoff=1.0)
    f(0.0, 0.0)
    f(1.0, 0.1)
    f.reset()
    assert f(7.0, 10.0) == 7.0
