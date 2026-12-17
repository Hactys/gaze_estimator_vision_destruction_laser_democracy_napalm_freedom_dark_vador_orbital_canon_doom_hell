"""Sources de regard vertical autres que la géométrie de l'iris (branche v2.c) : régresseurs légers
(numpy seul) utilisés par l'analyse hors ligne du banc (banc/vertical.py, banc/yeux.py).

Un régresseur a la forme `fit(x, y, poids=None) -> self` et `predict(x) -> y`."""
import numpy as np


class Ridge:
    """Régression ridge sur des colonnes centrées réduites (lam : par échantillon), avec ordonnée à
    l'origine non pénalisée. Poids par échantillon facultatifs (renormalisés à leur moyenne)."""

    def __init__(self, lam=1e-3):
        self.lam = lam

    def fit(self, x, y, poids=None):
        x = np.asarray(x, dtype=float).reshape(len(y), -1)
        y = np.asarray(y, dtype=float)
        w = np.ones(len(x)) if poids is None else np.asarray(poids, dtype=float)
        w = w / w.mean()
        self.mu = np.average(x, axis=0, weights=w)
        sd = np.sqrt(np.average((x - self.mu) ** 2, axis=0, weights=w))
        self.sd = np.where(sd > 1e-12, sd, 1.0)
        a = np.column_stack([(x - self.mu) / self.sd, np.ones(len(x))])
        sw = np.sqrt(w)[:, None]
        pen = self.lam * len(x) * np.diag([1.0] * x.shape[1] + [0.0])
        aw = a * sw
        self.coef = np.linalg.solve(aw.T @ aw + pen, aw.T @ (y[:, None] * sw if y.ndim == 1 else y * sw))
        if y.ndim == 1:
            self.coef = self.coef[:, 0]
        return self

    def predict(self, x):
        x = np.asarray(x, dtype=float).reshape(len(x), -1)
        return np.column_stack([(x - self.mu) / self.sd, np.ones(len(x))]) @ self.coef
