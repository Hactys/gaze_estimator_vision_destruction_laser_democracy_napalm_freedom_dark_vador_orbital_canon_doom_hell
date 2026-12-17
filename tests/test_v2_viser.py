"""GeoGazeModel découpé en corriger / projeter, et son inverse viser (angles qui envoient le regard
sur une cible) : base de l'apprentissage d'une autre source de φ'."""
import math

import pytest

pytest.importorskip("mediapipe")
import numpy as np  # noqa: E402

from eyetracker import utils_v2 as v2  # noqa: E402


def obs_aleatoires(rng, n=40):
    rots = [v2.rot_y(a) @ v2.rot_x(b) for a, b in rng.normal(0, 0.15, (n, 2))]
    return {"O": np.column_stack([rng.normal(0, 3, n), rng.normal(8, 2, n), rng.uniform(40, 60, n)]),
            "R": np.array(rots), "ang": rng.normal(0, 0.15, (n, 2)), "bv": rng.uniform(0.3, 0.6, n),
            "ap": rng.uniform(0.3, 0.4, n)}


def params(rng):
    p = np.zeros(v2.N_PARAMS)
    p[0:6] = [0.03, 0.002, 0.5, -0.001, 0.05, 0.1]
    p[v2.P_TH:v2.P_TH + v2.N_BASIS] = rng.normal(0, 0.05, v2.N_BASIS)
    p[v2.P_PH:v2.P_PH + v2.N_BASIS] = rng.normal(0, 0.05, v2.N_BASIS)
    p[v2.P_TILT:v2.P_TILT + 2] = [0.1, -0.05]
    p[v2.P_KF] = 0.05
    return p


def test_predict_egale_projeter_de_corriger():
    rng = np.random.default_rng(0)
    obs, p = obs_aleatoires(rng), params(rng)
    th, ph = v2.GeoGazeModel.corriger(p, obs, 0.35)
    np.testing.assert_allclose(v2.GeoGazeModel.projeter(p, obs, th, ph), v2.GeoGazeModel.predict_with(p, obs, 0.35))


def test_viser_inverse_projeter():
    rng = np.random.default_rng(1)
    obs, p = obs_aleatoires(rng), params(rng)
    th, ph = v2.GeoGazeModel.corriger(p, obs, 0.35)
    cibles = v2.GeoGazeModel.projeter(p, obs, th, ph)
    th2, ph2 = v2.GeoGazeModel.viser(p, obs, cibles)
    np.testing.assert_allclose(th2, th, atol=1e-9)
    np.testing.assert_allclose(ph2, ph, atol=1e-9)


def test_viser_seulement_phi_change_quand_la_cible_monte():
    rng = np.random.default_rng(2)
    obs, p = obs_aleatoires(rng, 1), params(rng)
    p[v2.P_TILT:v2.P_TILT + 2] = 0.0
    p[0:6] = [1, 0, 0, 0, 1, 0]
    obs["R"][:] = np.eye(3)
    obs["O"][:] = [0.0, 0.0, 50.0]
    p[v2.P_KF] = 0.0
    th0, ph0 = v2.GeoGazeModel.viser(p, obs, [[0.0, 0.0]])
    assert abs(th0[0]) < 1e-12 and abs(ph0[0]) < 1e-12
    th1, ph1 = v2.GeoGazeModel.viser(p, obs, [[0.0, 10.0]])
    assert abs(th1[0]) < 1e-12 and ph1[0] == pytest.approx(math.atan(10 / 50))
