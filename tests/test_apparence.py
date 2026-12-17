"""Régresseurs et caractéristiques d'apparence de l'œil (apparence.py), sur données synthétiques."""
import numpy as np
import pytest

from eyetracker import apparence


def test_ridge_retrouve_une_droite_et_ignore_une_colonne_constante():
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.normal(size=200), np.ones(200)])
    y = 3 * x[:, 0] + 1 + rng.normal(0, 0.01, 200)
    r = apparence.Ridge(lam=1e-6).fit(x, y)
    np.testing.assert_allclose(r.predict([[0.0, 1.0], [1.0, 1.0]]), [1, 4], atol=0.01)


def test_ridge_poids_nuls_et_sorties_multiples():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(100, 2))
    y = np.column_stack([x[:, 0], -x[:, 1]])
    poids = np.ones(100)
    y_faux = y.copy()
    y_faux[:10] += 50
    poids[:10] = 0
    r = apparence.Ridge(lam=1e-8).fit(x, y_faux, poids)
    np.testing.assert_allclose(r.predict(x), y, atol=1e-6)


def test_ridge_la_penalite_retrecit():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(50, 1))
    y = x[:, 0]
    assert abs(apparence.Ridge(lam=10).fit(x, y).predict([[1.0]])[0]) < 0.2
    assert apparence.Ridge(lam=0).fit(x, y).predict([[1.0]])[0] == pytest.approx(1.0)


def vignettes_aleatoires(rng, n=6, forme=(2, 36, 60)):
    return rng.integers(0, 255, (n, *forme)).astype(np.uint8)


def test_normaliser_insensible_au_gain_et_au_decalage():
    rng = np.random.default_rng(3)
    v = vignettes_aleatoires(rng).astype(float) * 0.5 + 20
    np.testing.assert_allclose(apparence.normaliser(v), apparence.normaliser(v * 1.5 + 10), atol=1e-4)
    n = apparence.normaliser(v)
    np.testing.assert_allclose(n.mean(axis=(-2, -1)), 0, atol=1e-4)


def test_pixels_et_profils_formes():
    v = vignettes_aleatoires(np.random.default_rng(4))
    assert apparence.pixels(v, 3).shape == (6, 2 * 12 * 20)
    assert apparence.profils(v).shape == (6, 2 * (36 + 60))
    np.testing.assert_allclose(apparence.reduire(np.arange(16.0).reshape(4, 4), 2), [[2.5, 4.5], [10.5, 12.5]])


def test_profil_vertical_suit_une_bande_sombre():
    v = np.full((2, 2, 36, 60), 200, dtype=np.uint8)
    v[0, :, 10:14] = 20
    v[1, :, 20:24] = 20
    p = apparence.profils(v)[:, :36]          # profil vertical de l'œil A
    assert np.argmin(p[0]) in range(10, 14) and np.argmin(p[1]) in range(20, 24)


def test_ridge_acp_retrouve_un_signal_dans_les_pixels():
    rng = np.random.default_rng(5)
    y = rng.uniform(-1, 1, 120)
    x = rng.normal(0, 0.1, (120, 50))
    x[:, :5] += y[:, None]
    r = apparence.RidgeACP(5, lam=1e-6).fit(x[:100], y[:100])
    assert np.abs(r.predict(x[100:]) - y[100:]).mean() < 0.1


def test_cnn_gradients_par_differences_finies():
    rng = np.random.default_rng(6)
    cnn = apparence.PetitCNN(forme=(2, 20, 28), f1=2, f2=3, n_cache=4)
    x = cnn._entree(vignettes_aleatoires(rng, 3, (2, 20, 28))).astype(np.float64)
    cnn._init(x, rng)
    cnn.params = {k: v.astype(np.float64) for k, v in cnn.params.items()}
    y = rng.normal(size=3)

    def perte():
        return ((cnn._avant(x)[0] - y) ** 2).sum()
    pred, cache = cnn._avant(x)
    grads = cnn._arriere(2 * (pred - y), cache)
    for k in ("w1", "w2", "w3", "b3", "w4"):
        idx = tuple(rng.integers(0, s) for s in cnn.params[k].shape)
        old = cnn.params[k][idx]
        cnn.params[k][idx] = old + 1e-6
        p1 = perte()
        cnn.params[k][idx] = old - 1e-6
        p2 = perte()
        cnn.params[k][idx] = old
        assert grads[k][idx] == pytest.approx((p1 - p2) / 2e-6, rel=1e-3, abs=1e-6), k


def test_cnn_apprend_la_position_d_une_tache_sombre():
    """Une tache sombre (l'iris) dont la hauteur code la cible : le CNN généralise à des hauteurs
    intermédiaires jamais vues."""
    rng = np.random.default_rng(7)

    def images(ys):
        v = np.full((len(ys), 2, 36, 60), 180.0)
        yy, xx = np.mgrid[0:36, 0:60]
        for i, y in enumerate(ys):
            v[i] -= 120 * np.exp(-((yy - (12 + 12 * y)) ** 2 + (xx - 30) ** 2) / 30)
        return np.clip(v + rng.normal(0, 5, v.shape), 0, 255).astype(np.uint8)
    y_app = rng.uniform(0, 1, 150)
    y_test = np.linspace(0.1, 0.9, 20)
    cnn = apparence.PetitCNN(epoques=40).fit(images(y_app), y_app)
    assert np.abs(cnn.predict(images(y_test)) - y_test).mean() < 0.08
