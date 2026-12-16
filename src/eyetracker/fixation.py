"""Détection de fixations et position robuste pendant la fixation en cours.

Pour une interface à clic par fixation, seule compte la position moyenne du regard pendant que
l'œil est posé : le bruit d'une image à l'autre ne doit pas décider du bouton survolé. Ce module est
pur (aucune dépendance à pygame ni au tracker) : on lui donne les échantillons un par un
`(t, x, y)`, dans l'unité de son choix (main.Visee passe des largeurs d'écran, sur les deux axes), et
il tient à jour la fixation en cours. Les valeurs par défaut des seuils sont en largeurs d'écran.

Deux détecteurs, au choix :
- `ivt` (vitesse) : un échantillon est un mouvement si sa vitesse par rapport au dernier échantillon
  retenu dépasse `vitesse` (unités par seconde) ;
- `idt` (dispersion) : un échantillon est un mouvement s'il s'écarte de la position médiane de la
  fixation de plus de `dispersion / 2`.

Un échantillon isolé en mouvement (clignement mal filtré, pic) est ignoré. La saccade n'est
confirmée qu'à partir de `CONFIRMATION` échantillons consécutifs : la fixation repart alors de zéro
sur le dernier. Un trou de données de plus de `trou_max` secondes remet aussi tout à zéro.

La position estimée est la médiane (par axe) des échantillons de la fixation, après rejet des
aberrants : on retire ceux dont l'écart à la médiane dépasse `rejet` fois l'écart absolu médian
(MAD) des écarts, puis on recalcule la médiane. Elle n'existe qu'une fois la fixation établie
(`duree_min` secondes) ; avant, l'appelant garde le regard filtré habituel."""
from collections import deque

import numpy as np

METHODES = ("ivt", "idt")
CONFIRMATION = 2        # échantillons consécutifs en mouvement pour confirmer une saccade
MAD_ECHELLE = 1.4826    # MAD -> écart type pour une loi normale


class Fixation:
    """Détecteur de fixation à état, alimenté échantillon par échantillon.

    - `update(t, x, y)` (ou `update(t, None, None)` pour une perte de données) renvoie `en_fixation` ;
    - `position` : position médiane robuste (x, y) de la fixation établie, sinon None ;
    - `debut` : instant du début de la fixation en cours (None s'il n'y en a pas) ;
    - `duree` : secondes écoulées depuis `debut` jusqu'au dernier échantillon ;
    - `fenetre_max` borne la mémoire : seuls les échantillons des dernières secondes servent à la
      médiane (la durée de la fixation, elle, n'est pas bornée)."""

    def __init__(self, methode="idt", vitesse=1.0, dispersion=0.1, duree_min=0.15,
                 trou_max=0.3, rejet=2.5, fenetre_max=1.5):
        if methode not in METHODES:
            raise ValueError(f"méthode de fixation inconnue : {methode!r} (attendu : {', '.join(METHODES)})")
        self.methode, self.vitesse, self.dispersion = methode, vitesse, dispersion
        self.duree_min, self.trou_max, self.rejet, self.fenetre_max = duree_min, trou_max, rejet, fenetre_max
        self.reset()

    def reset(self):
        self._ech = deque()     # échantillons retenus (t, x, y) de la fixation candidate ou établie
        self._pend = []         # échantillons consécutifs en mouvement, pas encore confirmés
        self.debut = None
        self._t_dernier = None
        self._cache = None

    # -- état ---------------------------------------------------------------------------------
    @property
    def duree(self):
        return 0.0 if self.debut is None else self._ech[-1][0] - self.debut

    @property
    def en_fixation(self):
        return self.debut is not None and self.duree >= self.duree_min

    @property
    def position(self):
        """(x, y) médiane robuste de la fixation établie, ou None."""
        if not self.en_fixation:
            return None
        if self._cache is None:
            self._cache = self._estimer()
        return self._cache

    def _estimer(self):
        pts = np.array([(x, y) for _, x, y in self._ech], dtype=float)
        med = np.median(pts, axis=0)
        if self.rejet and len(pts) >= 4:
            d = np.hypot(*(pts - med).T)
            mad = np.median(np.abs(d - np.median(d))) * MAD_ECHELLE
            garde = d <= np.median(d) + self.rejet * mad + 1e-9
            if garde.sum() >= 2:
                med = np.median(pts[garde], axis=0)
        return (float(med[0]), float(med[1]))

    # -- alimentation -------------------------------------------------------------------------
    def _mouvement(self, t, x, y):
        if not self._ech:
            return False
        if self.methode == "ivt":
            t0, x0, y0 = self._ech[-1]
            return np.hypot(x - x0, y - y0) / max(t - t0, 1e-6) > self.vitesse
        mx, my = np.median(np.array([(a, b) for _, a, b in self._ech]), axis=0)
        return np.hypot(x - mx, y - my) > self.dispersion / 2

    def update(self, t, x, y):
        """Ajoute un échantillon (x et y valent None si le regard est perdu). Renvoie `en_fixation`."""
        if self._t_dernier is not None and t - self._t_dernier > self.trou_max and self._ech:
            self.reset()                       # trou de données : on ne prolonge pas la fixation
        if x is None or y is None:
            return self.en_fixation
        self._t_dernier = t
        if self._mouvement(t, x, y):
            self._pend.append((t, x, y))
            if len(self._pend) < CONFIRMATION:
                return self.en_fixation        # sans doute un pic isolé : ignoré pour l'instant
            self._ech.clear()                  # saccade confirmée : nouvelle fixation sur le dernier point
            self._ech.append(self._pend[-1])
            self.debut = t
        else:
            if not self._ech:
                self.debut = t
            self._ech.append((t, x, y))
        self._pend = []
        self._cache = None
        while t - self._ech[0][0] > self.fenetre_max:
            self._ech.popleft()
        return self.en_fixation
