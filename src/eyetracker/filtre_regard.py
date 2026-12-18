"""Filtres temporels du regard : One Euro (défaut) et filtre à saccades.

Le One Euro fait un seul compromis entre bruit et retard. Le filtre à saccades (FiltreSaccade) y
ajoute un détecteur de changement de régime : en fixation il lisse plus fort, et quand le regard
change de cible il saute tout de suite sur la nouvelle position au lieu de la rejoindre lentement."""
import math
from collections import deque

import numpy as np


class OneEuroFilter:
    """Filtre One Euro (Casiez et al., 2012) pour un signal scalaire."""

    def __init__(self, min_cutoff, beta, d_cutoff):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.t_prev = None
        self.x_prev = 0.0
        self.dx_prev = 0.0

    @staticmethod
    def _alpha(dt, cutoff):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t, min_cutoff=None):
        """`min_cutoff` : coupure minimale pour cet appel seul (None : celle du filtre)."""
        if self.t_prev is None:
            self.t_prev, self.x_prev, self.dx_prev = t, x, 0.0
            return x
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(dt, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = (self.min_cutoff if min_cutoff is None else min_cutoff) + self.beta * abs(dx_hat)
        a = self._alpha(dt, cutoff)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.t_prev, self.x_prev, self.dx_prev = t, x_hat, dx_hat
        return x_hat

    def sauter(self, x, t):
        """Place le filtre sur `x` sans lissage (changement de cible détecté)."""
        self.t_prev, self.x_prev, self.dx_prev = t, x, 0.0


# Filtre à régimes : valeurs par défaut (réglées hors ligne sur les passations, voir docs/filtre_temporel_*.md)
KALMAN_Q_FIXATION = 0.05    # accélération du regard attendue en fixation (fraction de fenêtre / s²)
KALMAN_Q_MOUVEMENT = 5.0    # ... en saccade ou en poursuite
KALMAN_SEUIL = 3.0          # innovation (en écarts-types) au-delà de laquelle le regard change de régime
KALMAN_IMAGES = 2           # images consécutives au-dessus du seuil pour entrer en régime « mouvement »
KALMAN_MAINTIEN_S = 0.15    # durée du régime « mouvement » après la dernière innovation forte
KALMAN_BRUIT_MIN = 0.004    # plancher de l'écart-type de la mesure (fraction de fenêtre)
KALMAN_BRUIT_INIT = 0.02
KALMAN_BRUIT_IMAGES = 25    # images (écarts d'une image à l'autre) sur lesquelles le bruit de mesure est estimé


class FiltreKalman:
    """Regard 2D (x, y normalisés) : filtre de Kalman position-vitesse à deux régimes.

    - Fixation : peu d'accélération attendue (`q_fixation`), le filtre lisse fort.
    - Saccade ou poursuite : l'innovation (écart entre la mesure et la prédiction) dépasse `seuil`
      écarts-types sur `images` images consécutives. Le filtre passe en régime « mouvement »
      (`q_mouvement`, grande accélération attendue) : il suit la mesure presque sans retard, et sa
      vitesse estimée prolonge une poursuite. Il y reste `maintien_s` secondes après la dernière
      innovation forte, puis revient au lissage fort.
    Le bruit de mesure est estimé en continu, par axe, par la médiane des écarts d'une mesure à la
    suivante (robuste aux saccades, qui sont rares)."""

    filters = ()   # pas de filtres One Euro par axe à régler à chaud (main.appliquer_au_tracker)

    def __init__(self, q_fixation=KALMAN_Q_FIXATION, q_mouvement=KALMAN_Q_MOUVEMENT, seuil=KALMAN_SEUIL,
                 images=KALMAN_IMAGES, maintien_s=KALMAN_MAINTIEN_S):
        self.q_fixation, self.q_mouvement, self.seuil = q_fixation, q_mouvement, seuil
        self.images, self.maintien_s = max(int(images), 1), maintien_s
        self.reset()

    def reset(self):
        self._t = None
        self._x = np.zeros((2, 2))                 # [axe][position, vitesse]
        self._p = np.zeros((2, 2, 2))              # covariance par axe
        self._r = np.full(2, KALMAN_BRUIT_INIT ** 2)
        self._ecarts = deque(maxlen=KALMAN_BRUIT_IMAGES)
        self._brut = None
        self._forts = 0
        self._mouvement_jusqu = -math.inf
        self.sauts = 0

    @property
    def mouvement(self):
        return self._t is not None and self._t < self._mouvement_jusqu

    def _estimer_bruit(self, brut):
        self._ecarts.append(np.abs(brut - self._brut))
        if len(self._ecarts) >= 5:
            sigma = 1.4826 * np.median(self._ecarts, axis=0) / math.sqrt(2)
            self._r = np.maximum(sigma, KALMAN_BRUIT_MIN) ** 2

    def __call__(self, brut, t):
        brut = np.asarray(brut, dtype=float)
        if self._t is None:
            self._brut = brut
            self._x[:] = np.stack([brut, np.zeros(2)], axis=1)
            for a in range(2):
                self._p[a] = np.diag([self._r[a], 1.0])
            self._t = t
            return brut.copy()
        dt = max(t - self._t, 1e-3)
        self._estimer_bruit(brut)
        q = self.q_mouvement if t < self._mouvement_jusqu else self.q_fixation
        f = np.array([[1.0, dt], [0.0, 1.0]])
        qm = q ** 2 * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        pred, innov, s = [], np.zeros(2), np.zeros(2)
        for a in range(2):
            x = f @ self._x[a]
            p = f @ self._p[a] @ f.T + qm
            pred.append((x, p))
            innov[a], s[a] = brut[a] - x[0], p[0, 0] + self._r[a]
        z = float(np.sqrt(np.mean(innov ** 2 / s)))
        fort = z > self.seuil
        self._forts = self._forts + 1 if fort else 0
        if self._forts >= self.images and t >= self._mouvement_jusqu:
            self.sauts += 1
        if self._forts >= self.images:
            self._mouvement_jusqu = t + self.maintien_s
        for a in range(2):
            x, p = pred[a]
            k = p[:, 0] / s[a]
            self._x[a] = x + k * innov[a]
            self._p[a] = p - np.outer(k, p[0, :])
        self._t, self._brut = t, brut
        return self._x[:, 0].copy()


# Filtre à sauts : valeurs par défaut (réglées hors ligne, voir docs/filtre_temporel_*.md)
SAUT_SEUIL = 0.08           # écart du regard brut au regard filtré (fraction de fenêtre) qui signale un changement de cible
SAUT_IMAGES = 2             # images consécutives qui doivent s'écarter dans le même sens
SAUT_RAPIDE_S = 0.15        # durée pendant laquelle le filtre est relâché après un saut
SAUT_COUPURE_RAPIDE = 4.0   # Hz : coupure minimale pendant ce temps


class FiltreSaccade:
    """Regard 2D (x, y normalisés) : One Euro par axe, plus une détection de saccade.

    - Fixation : le regard brut reste près du regard filtré (bruit de quelques % de la fenêtre) ; le
      filtre lisse avec sa coupure minimale `min_cutoff`, plus basse que celle du One Euro seul puisque
      le retard sur les sauts est rattrapé par la détection.
    - Saccade : les `images` dernières mesures s'écartent toutes de plus de `seuil` (fraction de fenêtre,
      norme 2D), dans le même sens. Le filtre saute alors sur leur moyenne et reste relâché `rapide_s`
      secondes (coupure minimale `coupure_rapide`), le temps que le regard brut se pose.
    - Poursuite : le `beta` du One Euro augmente la coupure avec la vitesse.
    Les filtres d'axe (`filters`) restent réglables à chaud (min_cutoff, beta)."""

    def __init__(self, min_cutoff, beta, d_cutoff, min_cutoff_y=None, seuil=SAUT_SEUIL, images=SAUT_IMAGES,
                 rapide_s=SAUT_RAPIDE_S, coupure_rapide=SAUT_COUPURE_RAPIDE):
        coupure_y = min_cutoff_y if min_cutoff_y else min_cutoff
        self.filters = [OneEuroFilter(c, beta, d_cutoff) for c in (min_cutoff, coupure_y)]
        self.seuil, self.images = seuil, max(int(images), 1)
        self.rapide_s, self.coupure_rapide = rapide_s, coupure_rapide
        self.reset()

    def reset(self):
        for f in self.filters:
            f.reset()
        self._recent = []                       # mesures brutes depuis le dernier saut
        self._rapide_jusqu = -math.inf
        self._vu = False
        self.sauts = 0

    def _saccade(self, sortie):
        """Les dernières mesures s'écartent-elles toutes du regard filtré, dans le même sens ?"""
        if len(self._recent) < self.images:
            return False
        ecarts = np.array(self._recent) - sortie                                     # (images, 2)
        normes = np.linalg.norm(ecarts, axis=1)
        if np.any(normes < self.seuil):
            return False
        sens = ecarts / normes[:, None]
        return bool(np.all(np.sum(sens[1:] * sens[:-1], axis=1) > 0.5))

    def __call__(self, brut, t):
        brut = np.asarray(brut, dtype=float)
        rapide = t < self._rapide_jusqu
        sortie = np.array([f(float(v), t, self.coupure_rapide if rapide else None)
                           for f, v in zip(self.filters, brut)])
        self._recent = (self._recent + [brut])[-self.images:]
        if self._vu and self._saccade(sortie):
            cible = np.mean(self._recent, axis=0)
            for f, v in zip(self.filters, cible):
                f.sauter(float(v), t)
            sortie = cible
            self._rapide_jusqu = t + self.rapide_s
            self._recent = []
            self.sauts += 1
        self._vu = True
        return sortie


FILTRES = ("oneeuro", "saccade", "kalman")


class OneEuro2D:
    """Le One Euro (un filtre par axe) sous la forme commune des filtres du regard :
    `filters` (réglables à chaud), reset() et filtre(brut (x, y), t) -> (x, y)."""

    def __init__(self, min_cutoff, beta, d_cutoff, min_cutoff_y=None):
        self.filters = [OneEuroFilter(c, beta, d_cutoff) for c in (min_cutoff, min_cutoff_y or min_cutoff)]

    def reset(self):
        for f in self.filters:
            f.reset()

    def __call__(self, brut, t):
        return np.array([f(float(v), t) for f, v in zip(self.filters, brut)])


def creer_filtre(nom, min_cutoff, beta, d_cutoff, min_cutoff_y=None):
    """Filtre du regard `nom` (voir FILTRES). Le filtre de Kalman n'utilise pas les réglages One Euro."""
    if nom == "kalman":
        return FiltreKalman()
    if nom == "saccade":
        return FiltreSaccade(min_cutoff, beta, d_cutoff, min_cutoff_y)
    if nom == "oneeuro":
        return OneEuro2D(min_cutoff, beta, d_cutoff, min_cutoff_y)
    raise ValueError(f"filtre inconnu : {nom!r} (attendu : {', '.join(FILTRES)})")
