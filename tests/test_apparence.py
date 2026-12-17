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
