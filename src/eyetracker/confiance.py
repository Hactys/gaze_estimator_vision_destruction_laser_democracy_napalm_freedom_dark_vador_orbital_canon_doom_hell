"""Confiance du suivi : incertitude estimée en direct sur la position du curseur.

Tout est exprimé en fraction de la fenêtre (comme le regard : x en largeurs, y en hauteurs). Le module
ne touche ni au tracker ni à l'interface : la boucle principale lui donne des valeurs simples (regard
brut, lumière, pose de la tête, écart au clic) et lit `incertitude()`.

L'incertitude vient de cinq sources, combinées en quadrature (elles sont supposées indépendantes) :
  * la dispersion du regard brut sur la dernière seconde et demie (écart-type robuste, MAD) : le bruit ;
  * l'erreur de calibration annoncée (plancher, pondéré) ;
  * l'écart entre le regard et le centre de la case aux derniers clics : le décalage (la dérive) ;
  * la tête qui s'écarte de sa pose habituelle (au-delà de la moitié de l'angle où la mesure est rejetée) ;
  * la lumière trop faible.
Sans visage, l'incertitude est inconnue (None) : le curseur n'est pas fiable du tout.
"""
import collections
import math

import numpy as np

QUALITE_DELAI_S = 0.6      # un état de qualité doit durer ce temps avant d'être affiché (ou effacé)

# Fenêtre de dispersion du regard brut
FENETRE_S = 1.5
MIN_ECHANTILLONS = 8
MAD_VERS_SIGMA = 1.4826
# Poids de chaque source (ajustés sur les passations réelles : l'estimation est la médiane de l'erreur, voir docs/COMPTE_RENDU_RETOUR_CONFIANCE.md)
K_BRUIT = 3.0              # incertitude = K_BRUIT x écart-type robuste du regard brut (la dispersion sous-estime l'erreur)
K_CALIBRATION = 0.5        # part de l'erreur de calibration gardée comme plancher
PLANCHER = 0.01            # incertitude minimale (fraction de la fenêtre) : un suivi n'est jamais parfait
POSE_DEBUT = 0.5           # la pénalité de pose commence à cette part de l'angle de rejet
POSE_TAU_S = 60.0          # la pose « habituelle » (référence) est une moyenne glissante sur cette durée
K_POSE = 0.06              # incertitude ajoutée quand la tête atteint l'angle de rejet
LUMIERE_BONNE = 80         # en dessous (0..255), la pénalité de lumière croît
K_LUMIERE = 0.05           # incertitude ajoutée dans le noir complet
# Écarts au clic
N_ECARTS = 5
AGE_ECART_S = 90.0         # un écart plus ancien est oublié
DECALAGE_MIN = 0.03        # décalage moyen (fraction de la fenêtre) au-delà duquel on dit « le regard s'est décalé »
DECALAGE_CLICS_MIN = 3     # nombre minimal de clics pour parler de décalage
# Proposition de recentrage : incertitude supérieure au seuil pendant ce temps
DELAI_BAISSE_S = 8.0


class Qualite:
    """Stabilise le diagnostic dans le temps : un état (ou son absence) n'est adopté qu'après
    `delai` secondes sans changement. Évite le clignotement de l'alerte (et les redessins complets)."""

    def __init__(self, delai=QUALITE_DELAI_S):
        self.delai = delai
        self.etat, self._candidat, self._depuis = None, None, None

    def update(self, mesure, now):
        if mesure != self._candidat:
            self._candidat, self._depuis = mesure, now
        if mesure != self.etat and now - self._depuis >= self.delai:
            self.etat = mesure
        return self.etat


def en_degres(valeur_px, largeur_px, largeur_cm, distance_cm):
    """Convertit une longueur en pixels sur l'écran en degrés de regard (ou None si on ne sait pas)."""
    if not (largeur_px and largeur_cm and distance_cm):
        return None
    return math.degrees(2 * math.atan(valeur_px / largeur_px * largeur_cm / (2 * distance_cm)))


def ecart_au_dela(dx, dy, tolere):
    """Part de l'écart (dx, dy) qui dépasse la longueur `tolere` (même unité), dans la même direction.
    Un utilisateur ne vise jamais le centre exact d'une case : seul le dépassement signale un décalage."""
    n = math.hypot(dx, dy)
    if n <= tolere or n == 0:
        return 0.0, 0.0
    k = (n - tolere) / n
    return dx * k, dy * k


class Confiance:
    """Estime l'incertitude (sx, sy) du regard, en fraction de la fenêtre, image après image."""

    def __init__(self, fenetre=FENETRE_S, delai_baisse=DELAI_BAISSE_S):
        self.fenetre, self.delai_baisse = fenetre, delai_baisse
        self.reset()

    def reset(self):
        self._brut = collections.deque()    # (instant, x, y)
        self._ecarts = collections.deque(maxlen=N_ECARTS)   # (instant, ex, ey)
        self._visage, self._now = True, None
        self._pose, self._lum, self._cal = 0.0, None, None
        self._ref_pose, self._t_pose = None, None
        self._depuis_baisse = None
        self.sx = self.sy = None

    # --- entrées -----------------------------------------------------------------------------
    def ajouter_brut(self, t, x, y):
        """Un regard brut (avant filtre), à l'instant t. Les instants doivent croître."""
        if self._brut and t <= self._brut[-1][0]:
            return
        self._brut.append((t, float(x), float(y)))
        while self._brut and t - self._brut[0][0] > self.fenetre:
            self._brut.popleft()

    def ecart_clic(self, now, ex, ey):
        """Écart entre le regard et le centre de la case au moment d'un clic (fractions de la fenêtre)."""
        self._ecarts.append((now, float(ex), float(ey)))

    def maj(self, now, visage=True, lum=None, angles=None, angles_max=(1.0, 1.0), erreur_calibration=None):
        """À appeler à chaque tour : met à jour l'incertitude. angles = (yaw, pitch) en degrés (absolus : l'écart à la pose habituelle est calculé ici)."""
        self._now, self._visage, self._lum = now, bool(visage), lum
        self._cal = None if erreur_calibration is None else np.asarray(erreur_calibration, dtype=float)[:2]
        self._pose = 0.0
        if angles is not None:
            a = np.asarray(angles, dtype=float)
            if self._ref_pose is None:
                self._ref_pose = a
            else:   # la pose habituelle suit lentement la tête : seul l'écart à cette habitude pénalise
                k = 1 - math.exp(-max(now - self._t_pose, 0.0) / POSE_TAU_S)
                self._ref_pose = self._ref_pose + k * (a - self._ref_pose)
            self._t_pose = now
            self._pose = max(abs(x - r) / m for x, r, m in zip(a, self._ref_pose, angles_max))
        while self._brut and now - self._brut[0][0] > self.fenetre:
            self._brut.popleft()
        self.sx, self.sy = self._calculer(now)

    # --- sources -----------------------------------------------------------------------------
    def bruit(self):
        """Écart-type robuste (x, y) du regard brut sur la fenêtre, ou None si trop peu d'images."""
        if len(self._brut) < MIN_ECHANTILLONS:
            return None
        p = np.array([(x, y) for _, x, y in self._brut])
        return MAD_VERS_SIGMA * np.median(np.abs(p - np.median(p, axis=0)), axis=0)

    def decalage(self, now=None):
        """Décalage moyen (x, y) aux derniers clics récents, et leur nombre. (None, 0) s'il y en a trop peu."""
        now = self._now if now is None else now
        e = [(ex, ey) for t, ex, ey in self._ecarts if now is None or now - t <= AGE_ECART_S]
        if not e:
            return None, 0
        return np.array(e), len(e)

    def _calculer(self, now):
        if not self._visage:
            return None, None
        carre = np.full(2, PLANCHER ** 2)
        b = self.bruit()
        if b is not None:
            carre += (K_BRUIT * b) ** 2
        if self._cal is not None and len(self._cal) == 2:
            carre += (K_CALIBRATION * self._cal) ** 2
        e, n = self.decalage(now)
        if n:
            carre += np.mean(e ** 2, axis=0)   # valeur quadratique moyenne des écarts récents
        if self._pose > POSE_DEBUT:
            carre += (K_POSE * (self._pose - POSE_DEBUT) / (1 - POSE_DEBUT)) ** 2
        if self._lum is not None and self._lum < LUMIERE_BONNE:
            carre += (K_LUMIERE * (LUMIERE_BONNE - self._lum) / LUMIERE_BONNE) ** 2
        s = np.sqrt(carre)
        return float(s[0]), float(s[1])

    # --- sorties -----------------------------------------------------------------------------
    def incertitude(self):
        """(sx, sy) en fraction de la fenêtre, ou None sans visage / avant la première mesure."""
        return None if self.sx is None else (self.sx, self.sy)

    def rayon_px(self, w, h):
        """Rayon du halo en pixels (moyenne quadratique des deux axes), ou None."""
        if self.sx is None:
            return None
        return math.hypot(self.sx * w, self.sy * h) / math.sqrt(2)

    def decalage_message(self, now=None):
        """True si les derniers clics montrent un décalage net et constant du regard."""
        e, n = self.decalage(now)
        if n < DECALAGE_CLICS_MIN:
            return False
        return bool(np.hypot(*np.mean(e, axis=0)) > DECALAGE_MIN)

    def baisse_durable(self, now, seuil_px, w, h):
        """True si l'incertitude reste au-dessus de seuil_px depuis `delai_baisse` secondes."""
        r = self.rayon_px(w, h)
        if r is None or r <= seuil_px:
            self._depuis_baisse = None
            return False
        if self._depuis_baisse is None:
            self._depuis_baisse = now
        return now - self._depuis_baisse >= self.delai_baisse
