"""Tracker « modèle de regard » : la v2, dont la mesure des yeux vient d'un réseau préentraîné.

Tout le reste est celui de la v2 (`utils_v2.GazeTracker`) : MediaPipe, modèle de tête et pose,
rayon de regard intersecté avec l'écran, filtre, clignements, contrôle de dérive, recalibration au
clic, sauvegarde. Seuls changent :

- la mesure : à chaque image, l'estimateur donne le regard dans le repère caméra ; il est converti
  en angles (θ, φ) œil/tête avec la pose de la tête et remplace les angles de l'iris (fusion
  « modele »), ou seulement l'angle vertical φ (fusion « hybride » : θ de l'iris, φ du modèle) ;
- la calibration : 9 cibles fixes (grille 3 × 3) puis les cibles « tête en mouvement », et un
  ajustement court (`calibration.ajuster_court` : écran + offset et gain des angles, 10 paramètres).

Le regard estimé voyage avec les landmarks, comme une ligne supplémentaire du tableau (voir
`completer_landmarks`) : la calibration de la v2, qui ne garde que les landmarks des images, le
retrouve ainsi à la fin, quand le modèle de tête définitif est construit.

Avant la première calibration, la pose de tête nécessaire à la normalisation vient d'un modèle de tête
provisoire construit sur les premières images.
"""
from collections import deque

import numpy as np

from ..utils import CAL_MARGIN
from ..utils_v2 import Calibration3D, GazeTracker, HeadModel
from . import geometrie as geo
from .calibration import ajuster_court
from .estimateurs import Visage

FUSIONS = ("modele", "hybride")
IMAGES_TETE_PROVISOIRE = 30     # images pour le modèle de tête provisoire (avant toute calibration)
GRILLE_REGARD = 3               # grille de calibration GRILLE_REGARD × GRILLE_REGARD


class TeteRegard(HeadModel):
    """Modèle de tête dont l'observation prend les angles du modèle de regard (dernière ligne des
    landmarks : regard dans le repère caméra, NaN si l'estimateur n'a rien donné)."""
    fusion = "modele"

    def observe(self, lmk):
        o = super().observe(lmk)
        if o is None:
            return None
        g = np.asarray(lmk[-1], float)
        if not np.all(np.isfinite(g)):
            return None
        ang = geo.angles_tete(g, o["R"])
        o["ang_iris"] = o["ang"]
        o["ang"] = np.array([o["ang"][0], ang[1]]) if self.fusion == "hybride" else ang
        return o


class CalibrationRegard(Calibration3D):
    """Grille 3 × 3 de cibles fixes, puis la phase « tête en mouvement » ; ajustement court."""
    min_points = 7

    def __init__(self, head_phase=True, classe_tete=TeteRegard):
        super().__init__(head_phase=head_phase, plisser=0)
        n = GRILLE_REGARD
        pas = (1 - 2 * CAL_MARGIN) / (n - 1)
        grille = [(CAL_MARGIN + pas * c, CAL_MARGIN + pas * r) for r in range(n) for c in range(n)]
        rng = np.random.default_rng()
        grille = [grille[i] for i in rng.permutation(len(grille))]
        self.steps = [(t, "fix") for t in grille] + [s for s in self.steps if s[1] == "head"]
        self.plisse = set()
        self.classe_tete = classe_tete

    @staticmethod
    def ajuster(obs, targets, weights, p0=None, iters=60, ap_ref=None):
        return ajuster_court(obs, targets, weights)


class GazeTrackerModele(GazeTracker):
    """Tracker v2 dont la mesure des yeux vient de `estimateur` (voir estimateurs.Estimateur).

    Même interface que utils_v2.GazeTracker ; en plus : `estimateur`, `fusion` et `regard_modele`
    (dernier regard estimé, repère caméra, ou None)."""

    def __init__(self, estimateur, fusion="modele", **kw):
        if fusion not in FUSIONS:
            raise ValueError(f"fusion inconnue : {fusion} (choix : {', '.join(FUSIONS)})")
        kw.setdefault("plisser", 0)
        super().__init__(**kw)
        self.estimateur, self.fusion = estimateur, fusion
        self.VERSION_CALIBRATION = f"regard-{estimateur.nom}-{fusion}"
        self.classe_tete = type(f"TeteRegard_{fusion}", (TeteRegard,), {"fusion": fusion})
        self.regard_modele = None
        self._tete_provisoire = None
        self._images_provisoires = deque(maxlen=IMAGES_TETE_PROVISOIRE)

    def nouvelle_calibration(self):
        return CalibrationRegard(head_phase=self.head_phase, classe_tete=self.classe_tete)

    def _tete_pour_pose(self, lmk):
        """Modèle de tête pour la normalisation : celui de la calibration, sinon un provisoire."""
        if self.head is not None:
            return self.head
        if self._tete_provisoire is None:
            self._images_provisoires.append(lmk)
            if len(self._images_provisoires) < IMAGES_TETE_PROVISOIRE or self.cam is None:
                return None
            try:
                self._tete_provisoire = HeadModel.build(list(self._images_provisoires), self.cam)
            except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
                self._images_provisoires.clear()
                return None
        return self._tete_provisoire

    def completer_landmarks(self, lmk, image):
        g = None
        tete = self._tete_pour_pose(lmk)
        if tete is not None:
            try:
                pose = tete.pose(lmk)
                g = self.estimateur.estimer(Visage(image, lmk, self.cam, pose))
            except (np.linalg.LinAlgError, ValueError, ZeroDivisionError) as e:
                print(f"[REGARD] estimation impossible : {e}")
                g = None
        self.regard_modele = g
        ligne = np.full((1, 3), np.nan) if g is None else np.asarray(g, float).reshape(1, 3)
        return np.vstack([lmk, ligne])

    def close(self):
        super().close()
        self.estimateur.fermer()


def lire_choix(texte):
    """« NOM » ou « NOM:fusion » -> (nom, fusion)."""
    nom, _, fusion = texte.partition(":")
    return nom, fusion or "modele"
