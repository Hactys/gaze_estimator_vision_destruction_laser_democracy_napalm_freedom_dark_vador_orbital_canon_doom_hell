"""Calibration courte d'un modèle de regard : peu de paramètres, donc peu de points.

Un modèle « appearance-based » donne déjà des angles à peu près justes (gain ≈ 1, biais de quelques
degrés). Il reste à apprendre, par utilisateur : où est l'écran (transformation affine plan de
l'écran -> fenêtre, 6 paramètres) et le biais propre à l'œil (offset et gain de θ et de φ, 4
paramètres, ramenés vers 0 par un a priori). Le reste du modèle géométrique de la v2 (termes
quadratiques, `bv`, ouverture des yeux, inclinaison de l'écran, focale) est figé à zéro.

Le modèle obtenu est un `utils_v2.GeoGazeModel` ordinaire : la prédiction, la sauvegarde et la
recalibration au clic (qui ajuste les mêmes 4 paramètres) restent celles de la v2.
"""
import numpy as np

from ..utils_v2 import (FIT_SIGMA, N_PARAMS, P_PH, P_TH, RECAL_PARAMS, RECAL_SIGMA, GeoGazeModel,
                        levenberg_marquardt)

PARAMS_ECRAN = np.arange(6)
PARAMS_COURTS = np.concatenate([PARAMS_ECRAN, RECAL_PARAMS])   # 10 paramètres
assert set(RECAL_PARAMS) == {P_TH, P_PH, P_TH + 1, P_PH + 2}


def ajuster_court(obs, cibles, poids=None, iters=40):
    """GeoGazeModel ajusté sur les seuls PARAMS_COURTS (perte soft-L1, a priori RECAL_SIGMA)."""
    cibles = np.asarray(cibles, float)
    poids = np.ones(len(cibles)) if poids is None else np.asarray(poids, float)
    p = np.zeros(N_PARAMS)
    p[[0, 4]] = 1.0
    ab = GeoGazeModel.predict_with(p, obs, 0.0)
    sw = np.sqrt(poids)[:, None]
    coef = np.linalg.lstsq(np.column_stack([ab, np.ones(len(ab))]) * sw, cibles * sw, rcond=None)[0]
    p[0:3], p[3:6] = coef[:, 0], coef[:, 1]
    sw = np.sqrt(poids)

    def residus(x):
        q = p.copy()
        q[PARAMS_COURTS] = x
        r = ((GeoGazeModel.predict_with(q, obs, 0.0) - cibles) / FIT_SIGMA).ravel()
        r = np.sign(r) * np.sqrt(2.0 * (np.sqrt(1.0 + r * r) - 1.0))
        return np.concatenate([r * np.repeat(sw, 2), x[6:] / RECAL_SIGMA])

    x = levenberg_marquardt(residus, p[PARAMS_COURTS].copy(), iters=iters)
    p[PARAMS_COURTS] = x
    return GeoGazeModel(p, 0.0)
