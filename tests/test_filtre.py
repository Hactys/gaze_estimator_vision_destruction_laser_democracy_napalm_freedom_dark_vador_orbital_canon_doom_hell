import pytest

pytest.importorskip("mediapipe")
import numpy as np  # noqa: E402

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


def test_beta_reduit_le_retard_pendant_un_mouvement():
    lent = OneEuroFilter(min_cutoff=1.0, beta=0.0, d_cutoff=1.0)
    rapide = OneEuroFilter(min_cutoff=1.0, beta=3.0, d_cutoff=1.0)
    for i in range(30):                               # rampe : 1 unité par seconde
        x = i / 30
        y_lent, y_rapide = lent(x, i / 30), rapide(x, i / 30)
    assert x - y_rapide < x - y_lent
    assert y_rapide < x                               # toujours en retard, jamais en avance


def test_min_cutoff_plus_bas_lisse_plus():
    rng = np.random.default_rng(0)
    bruit = rng.normal(0, 0.05, 200)

    def ecart(min_cutoff):
        f = OneEuroFilter(min_cutoff=min_cutoff, beta=0.0, d_cutoff=1.0)
        return np.std([f(0.5 + b, i / 30) for i, b in enumerate(bruit)][20:])
    assert ecart(0.3) < ecart(3.0) < np.std(bruit)


def test_meme_instant_pas_de_division_par_zero():
    f = OneEuroFilter(min_cutoff=1.0, beta=3.0, d_cutoff=1.0)
    f(0.0, 1.0)
    y = f(1.0, 1.0)                                   # deux images avec le même horodatage
    assert np.isfinite(y) and 0.0 <= y < 1.0
    assert np.isfinite(f(0.5, 0.5))                   # horloge qui recule : dt borné aussi
