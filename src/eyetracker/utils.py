"""Briques réutilisables de l'eye tracker (reprises de test_xav.py).

Usage typique (tracker dans un thread de fond, l'interface lit tracker.gaze quand elle veut) :

    with GazeTracker().start() as tracker:
        while tracker.alive:
            x, y = tracker.gaze          # position normalisée [0, 1] dans la fenêtre
            ...

Le modèle de regard (calibration 16 points + ridge, compensation de la tête, One Euro,
gel pendant les clignements) est identique à test_xav.py.
"""
import math
import os
import queue
import random
import sys
import threading
import time
import urllib.request
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

from . import iris_ellipse
from .chemins import DOSSIER_MODELES

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = str(DOSSIER_MODELES / "face_landmarker.task")

# Points de repère par œil (indices du modèle 478 points). Les coins sont triés par x dans le code,
# donc peu importe quel œil du sujet c'est : A = œil à gauche de l'image affichée, B = à droite.
EYE_A = {"outer": 33, "inner": 133, "top": 159, "bottom": 145, "iris": 468, "contour": [469, 470, 471, 472]}
EYE_B = {"outer": 263, "inner": 362, "top": 386, "bottom": 374, "iris": 473, "contour": [474, 475, 476, 477]}
NOSE_TIP = 1

# --- Réglages ---------------------------------------------------------------------------------
CAM_WIDTH, CAM_HEIGHT, CAM_FPS = 1280, 720, 30   # plus de pixels sur l'œil ; 640x480 si le Raspberry Pi peine

CAL_COLS, CAL_ROWS = 4, 4        # grille de calibration (16 points, ~45 s)
CAL_MARGIN = 0.05                # marge des cibles par rapport au bord (les bandes latérales font 7 % : on les couvre)
CAL_LEAD_S = 2.5                 # préparation avant la 1re cible (lecture de la consigne)
CAL_SETTLE_S = 0.8               # temps laissé à l'œil pour atteindre la cible (échantillons jetés)
CAL_COLLECT_S = 2.0              # durée de collecte par cible : la tête bouge doucement pendant ce temps
CAL_MIN_SAMPLES = 15             # échantillons minimum par cible pour la valider
CAL_MIN_POINTS = 10              # cibles validées minimum pour accepter la calibration
CAL_HEAD_MIN_SD = 0.8            # degrés : mouvement de tête minimal (écart-type intra-cible, sur le yaw ET le pitch)
                                 # pour que la tête soit « apprise » ; en dessous, avertissement (calibration gardée)
CAL_ERREUR_MAX = 0.12            # erreur validée (fraction de fenêtre, par axe) au-delà de laquelle on conseille de recalibrer

# Régularisation ridge (par échantillon, choisie par validation croisée « une cible laissée de côté »)
RIDGE_LAMBDAS = (0.002, 0.01, 0.05, 0.2, 1.0)
HEAD_CLIP_Z = 3.0                # les features de tête sont bornées à ±3 écarts-types appris (pas d'extrapolation folle)
MAX_YAW_DEG, MAX_PITCH_DEG = 40.0, 35.0   # au-delà, mesure ignorée (visage trop de profil)

ONE_EURO_MIN_CUTOFF = 0.6        # Hz : plus bas = plus stable en fixation, plus de lag
ONE_EURO_BETA = 3.0              # plus haut = moins de lag pendant les mouvements rapides
ONE_EURO_D_CUTOFF = 1.0

BLINK_THRESHOLD = 0.6            # score moyen eyeBlinkLeft/Right au-dessus duquel on gèle
BLINK_HOLD_S = 0.15              # gel supplémentaire après le clignement (paupière qui remonte)
# Début de clignement : la paupière qui commence à se fermer fausse déjà l'iris avant que le score
# n'atteigne le seuil. Une montée rapide du score suffit donc à jeter l'image (sans gel supplémentaire).
BLINK_MONTEE = 0.2               # montée du score en une image...
BLINK_MONTEE_PART = 0.5          # ... jusqu'au-dessus de cette fraction du seuil (0,3 pour un seuil de 0,6)

# Sortie du regard (SortieRegard, trackers v1 et v2) : tampon d'une image et rejet des images aberrantes
SAUT_MAX = 0.25                  # saut (fraction de fenêtre) au-delà duquel deux images voisines ne se confirment pas
HORS_ECRAN_MARGE = 0.15          # une image qui sort de l'écran de plus que cette marge, loin de ses voisines, est jetée
COUPURE_RESET_S = 0.1            # au-delà de cet intervalle entre deux images sorties, le filtre One Euro repart de zéro

# Recalibration continue (add_calibration_point, ex. à chaque clic) : correction offset + gain par axe,
# appliquée à la sortie de la régression et ramenée vers 0 par un a priori (la calibration C reste l'ancre).
RECAL_WEIGHT = 1.0       # poids du point le plus récent (face à l'a priori)
RECAL_DECAY = 0.8        # à chaque nouveau point, le poids des précédents est multiplié par ce facteur
RECAL_MAX_POINTS = 20    # taille de la fenêtre glissante
RECAL_WINDOW_S = 0.5     # images prises avant l'instant du point
RECAL_NOISE = 0.03       # bruit typique par échantillon (fraction de fenêtre)
RECAL_SIGMA = np.array([0.1, 0.2])  # a priori : offset (fraction de fenêtre), gain (sans unité)

# Distance caméra approximative (head_pose) : largeur entre les coins externes des yeux et champ de la webcam
EYE_OUTER_SPAN_CM = 9.0
CAM_HFOV_DEG = 60.0

# Qualité du suivi (tracker.qualite) : seuils des alertes affichées dans l'en-tête de l'interface
LUMIERE_MIN, LUMIERE_MAX = 45, 225   # luminosité moyenne (0..255) du visage, ou de l'image sans visage
LUMIERE_TAILLE = (64, 48)            # image réduite sur laquelle la luminosité est mesurée
QUALITE_PART_TETE = 0.8              # alerte « tête trop tournée » à 80 % de l'angle où la mesure est rejetée
QUALITE_INSTABLE = 0.05              # médiane des sauts du regard brut d'une image à l'autre (fraction de fenêtre)
QUALITE_FENETRE = 10                 # images utilisées pour juger l'instabilité
QUALITE_DELAI_S = 0.6                # un état doit durer ce temps avant d'être affiché (ou effacé)
QUALITE_VISAGE, QUALITE_TETE = "Visage perdu", "Tête trop tournée"
QUALITE_SOMBRE, QUALITE_CLAIRE, QUALITE_INSTABLE_TEXTE = "Lumière faible", "Trop de lumière", "Regard instable"

# Sauvegarde de la calibration (fichier .npz) : format à incrémenter si son contenu change
CALIBRATION_FORMAT = 1

FALLBACK_GAIN_X = 3.0            # mapping approximatif utilisé tant qu'on n'est pas calibré
FALLBACK_GAIN_Y = 6.0

# fx, fy : iris dans le repère des coins de l'œil | fl : iris par rapport au milieu des paupières
# bv : blendshapes regard bas-haut | ap : ouverture de l'œil | yaw, pitch : orientation de la tête
# hx, hy : position du nez dans l'image | hs : taille du visage (~ 1 / distance caméra)
FEATURE_NAMES = ["fx", "fy", "fl", "bv", "ap", "yaw", "pitch", "hx", "hy", "hs"]
N_EYE = 5                                  # colonnes 0..4 : œil
HEAD_COLS = [5, 6, 7, 8, 9]                # colonnes « tête »
# Plancher d'écart-type par colonne du design (10 features + fx², fy², fx*fy) : évite d'amplifier
# du bruit quand une feature (ex : la tête) a très peu varié pendant la calibration.
SD_FLOORS = np.array([0.01, 0.005, 0.005, 0.05, 0.02, 1.0, 1.0, 0.005, 0.005, 0.003, 0.002, 0.0005, 0.0005])
# Pénalité relative par colonne (les termes quadratiques sont plus pénalisés)
PENALTY = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 4, 4, 4], dtype=float)


# --- Utilitaires de calcul --------------------------------------------------------------------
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

    def __call__(self, x, t):
        if self.t_prev is None:
            self.t_prev, self.x_prev, self.dx_prev = t, x, 0.0
            return x
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(dt, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(dt, cutoff)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.t_prev, self.x_prev, self.dx_prev = t, x_hat, dx_hat
        return x_hat


def debut_clignement(score, precedent, seuil):
    """True si l'image montre un clignement : score au-dessus du seuil, ou montée rapide du score
    (paupière qui commence à se fermer, le seuil n'est pas encore atteint). `precedent` = score de
    l'image précédente (None si elle n'avait pas de visage)."""
    if score > seuil:
        return True
    return precedent is not None and score > BLINK_MONTEE_PART * seuil and score - precedent > BLINK_MONTEE


class SortieRegard:
    """Du regard brut au regard affiché : partie commune aux trackers v1 et v2.

    1. Tampon d'une image : chaque mesure n'est sortie qu'à l'arrivée de l'image suivante (une
       image de retard, ~40 ms). On peut ainsi jeter l'image qui précède un clignement détecté : la
       paupière qui commence à se fermer fausse déjà l'iris sans que le score atteigne le seuil.
    2. Rejet des sauts impossibles : une image qui sort franchement de l'écran (marge) loin de
       l'image sortie avant elle ET de la suivante est jetée. Après une coupure, la première image
       doit être confirmée par la suivante (moins de saut_max entre les deux).
    3. Filtre One Euro, remis à zéro quand la mesure reprend après plus de `coupure` secondes sans
       image sortie : il repart de la nouvelle position au lieu de traîner l'ancienne.

    `min_cutoff_y` : coupure minimale du filtre de l'axe y seul (None ou 0 : la même que x). Le bruit
    vertical est plus lent et plus grand que l'horizontal (paupières), on peut donc le lisser plus.

    update() reçoit chaque image et renvoie l'image sortie à ce tour (ou None) :
    (instant de capture, brut, filtré, donnée), `donnee` étant rendue telle quelle."""

    def __init__(self, min_cutoff=ONE_EURO_MIN_CUTOFF, beta=ONE_EURO_BETA, d_cutoff=ONE_EURO_D_CUTOFF,
                 saut_max=SAUT_MAX, marge=HORS_ECRAN_MARGE, coupure=COUPURE_RESET_S, min_cutoff_y=None):
        coupure_y = min_cutoff_y if min_cutoff_y else min_cutoff
        self.filters = [OneEuroFilter(c, beta, d_cutoff) for c in (min_cutoff, coupure_y)]
        self.saut_max, self.marge, self.coupure = saut_max, marge, coupure
        self.reset()

    def reset(self):
        self._attente = None    # (instant, brut, donnée) : image reçue, pas encore sortie
        self._ref = None        # brut de la dernière image sortie ; None après une coupure
        self._t_sortie = None   # instant de capture de la dernière image sortie
        for f in self.filters:
            f.reset()

    def _hors(self, p):
        return bool(np.any((p < -self.marge) | (p > 1 + self.marge)))

    def _loin(self, a, b):
        return float(np.hypot(*(a - b))) > self.saut_max

    def _garder(self, p, suivante):
        """L'image en attente p est-elle plausible, vu la précédente sortie et la suivante (ou None) ?"""
        if self._ref is None:  # reprise après une coupure : il faut une confirmation
            return suivante is not None and not self._loin(p, suivante)
        if self._hors(p) and self._loin(p, self._ref):  # sortie franche de l'écran en une image
            return suivante is not None and not self._loin(p, suivante)  # ... gardée si la suivante y est aussi
        return True

    def update(self, t, brut=None, clignement=False, donnee=None):
        """t : instant de capture de l'image ; brut : regard (x, y) normalisé de cette image, None si
        inexploitable ; clignement : l'image montre un (début de) clignement -> la précédente est jetée."""
        attente, self._attente = self._attente, None
        brut = None if brut is None or clignement else np.asarray(brut, dtype=float)
        sortie = None
        if attente is not None and not clignement and self._garder(attente[1], brut):
            sortie = self._sortir(*attente)
        if brut is None:
            self._ref = None    # coupure : la prochaine image devra être confirmée
        else:
            self._attente = (t, brut, donnee)
        return sortie

    def _sortir(self, t, brut, donnee):
        if self._t_sortie is None or t - self._t_sortie > self.coupure:
            for f in self.filters:
                f.reset()
        filtre = np.array([f(float(v), t) for f, v in zip(self.filters, brut)])
        self._ref, self._t_sortie = brut, t
        return t, brut, filtre, donnee


class TamponClignement:
    """Tampon d'une image pour la calibration et le contrôle de dérive (le regard en usage passe par
    SortieRegard, qui a son propre tampon) : chaque échantillon n'est rendu qu'à l'image suivante, et
    jeté si cette image suivante est un clignement (la paupière qui commence à se fermer fausse déjà
    l'iris de l'image qui précède).

    update(t, echantillon, clignement) renvoie (instant, échantillon ou None) de l'image précédente,
    ou None s'il n'y en a pas encore. L'image du clignement est jetée elle aussi ; celle qui le suit
    doit être passée à None par l'appelant (il sait qu'elle suit un clignement)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._attente = None

    def update(self, t, echantillon, clignement):
        attente, self._attente = self._attente, (t, None if clignement else echantillon)
        if attente is None:
            return None
        return attente[0], None if clignement else attente[1]


def texte_erreur(err, taille_px=None, largeur_cm=None, distance_cm=None):
    """Erreur (x, y) en fraction de fenêtre -> texte. En pixels si la taille de la fenêtre est connue
    (les % de chaque axe sont trompeurs : 5 % de la hauteur valent à peu près 2,6 % de la largeur),
    plus en degrés si la largeur physique de la fenêtre (cm) et la distance œil-écran sont connues.
    Sinon en % de chaque axe."""
    err = np.asarray(err, dtype=float)
    if taille_px is None:
        return f"x {err[0] * 100:.1f}% y {err[1] * 100:.1f}%"
    px = err * np.asarray(taille_px, dtype=float)
    texte = f"x {px[0]:.0f} px y {px[1]:.0f} px"
    if largeur_cm and distance_cm:
        deg = np.degrees(np.arctan(px * largeur_cm / taille_px[0] / distance_cm))
        texte += f" ({deg[0]:.1f}° {deg[1]:.1f}°)"
    return texte


def message_fin_calibration(erreur, cv, defauts, conseil):
    """(message pour l'utilisateur, à refaire ?) après une calibration acceptée. `erreur` : erreur
    validée en texte (texte_erreur), `defauts` : problèmes détectés (textes courts), `conseil` :
    consigne pour recommencer."""
    defauts = list(defauts)
    if np.max(cv) > CAL_ERREUR_MAX:
        defauts.append(f"erreur élevée ({erreur})")
    if not defauts:
        return f"Calibration terminée · erreur {erreur}", False
    return "Calibration terminée, mais " + " ; ".join(defauts) + ".\n" + conseil, True


def eye_features(lm, eye, w, h, iris=None, lateral=False):
    """Position de l'iris dans le repère de l'œil, en unités de largeur d'œil.

    Retourne (fx, fy, fl, ap) : fx > 0 = iris vers la droite de l'image, fy > 0 = iris vers le bas
    (par rapport au milieu des coins), fl = idem par rapport au milieu des paupières (moins sensible à
    l'inclinaison de la tête), ap = ouverture verticale de l'œil / largeur.

    iris : centre d'iris (x, y) en pixels qui remplace le landmark MediaPipe (voir iris_ellipse).
    lateral : fl ne dépend plus des paupières (on reprend fy, mesuré par rapport aux coins), car le
    centre issu de l'ellipse n'utilise que les bords latéraux du limbe.
    """
    def p(i):
        return np.array([lm[i].x * w, lm[i].y * h])

    a, b = p(eye["outer"]), p(eye["inner"])
    left, right = (a, b) if a[0] <= b[0] else (b, a)
    width = float(np.linalg.norm(right - left))
    if width < 1e-6:
        return None
    u = (right - left) / width
    v = np.array([-u[1], u[0]])  # perpendiculaire à u, orientée vers le bas de l'image
    center = (left + right) / 2.0
    iris = p(eye["iris"]) if iris is None else np.asarray(iris, dtype=float)
    d = iris - center
    top, bottom = p(eye["top"]), p(eye["bottom"])
    ap = float(np.linalg.norm(top - bottom) / width)
    fl = float((iris - (top + bottom) / 2.0) @ v) / width
    if lateral:
        fl = float(d @ v) / width
    return float(d @ u) / width, float(d @ v) / width, fl, ap


def head_pose(result):
    """(yaw, pitch, roll) en degrés depuis la matrice de transformation du visage."""
    mats = result.facial_transformation_matrixes
    if mats is None or len(mats) == 0:
        return 0.0, 0.0, 0.0
    rot = np.array(mats[0], dtype=float)[:3, :3]
    norms = np.linalg.norm(rot, axis=0)
    if np.any(norms < 1e-9):
        return 0.0, 0.0, 0.0
    rot = rot / norms
    pitch = math.degrees(math.atan2(rot[2, 1], rot[2, 2]))
    yaw = math.degrees(math.atan2(-rot[2, 0], math.hypot(rot[2, 1], rot[2, 2])))
    roll = math.degrees(math.atan2(rot[1, 0], rot[0, 0]))
    if pitch > 90:
        pitch -= 180
    elif pitch < -90:
        pitch += 180
    return yaw, pitch, roll


def distance_cm(hs):
    """Distance caméra approximative (cm) depuis hs (largeur apparente des yeux, fraction de l'image)."""
    return EYE_OUTER_SPAN_CM / (2 * math.tan(math.radians(CAM_HFOV_DEG) / 2) * max(hs, 1e-3))


def scores_paupieres(result):
    """(gauche, droite) : scores de fermeture de chaque paupière (blendshapes eyeBlinkLeft /
    eyeBlinkRight de MediaPipe, 0 = ouverte, 1 = fermée). None sans visage ou sans blendshapes."""
    if not result.face_landmarks or not result.face_blendshapes:
        return None
    bs = {c.category_name: c.score for c in result.face_blendshapes[0]}
    if "eyeBlinkLeft" not in bs or "eyeBlinkRight" not in bs:
        return None
    return float(bs["eyeBlinkLeft"]), float(bs["eyeBlinkRight"])


def affiner_iris_yeux(image, lm, w, h):
    """Ellipse du limbe de chaque œil (EYE_A, EYE_B) : liste de deux Ellipse ou None (repli MediaPipe)."""
    return [iris_ellipse.affiner_oeil(image, lm, eye, w, h) for eye in (EYE_A, EYE_B)]


def extract_features(result, w, h, image=None, details=None):
    """Vecteur de features (voir FEATURE_NAMES) + score de clignement. None si inexploitable.

    image : si elle est donnée (BGR ou gris, celle d'où viennent les landmarks), le centre d'iris
    est affiné au sous-pixel par ajustement d'ellipse (iris_ellipse), et fl n'utilise plus les
    paupières. Un œil dont l'ajustement échoue garde le landmark MediaPipe.
    details : dict rempli avec "iris" (centres affinés, ou None, pour A puis B), "ellipses" et
    "normales" (normales 3D du disque de l'iris, ou None)."""
    lm = result.face_landmarks[0]
    ell = affiner_iris_yeux(image, lm, w, h) if image is not None else [None, None]
    if details is not None:
        details["ellipses"] = ell
        details["iris"] = [None if e is None else np.array(e.centre) for e in ell]
        details["normales"] = [None if e is None else iris_ellipse.normale_iris(e) for e in ell]
    lateral = image is not None
    ea = eye_features(lm, EYE_A, w, h, None if ell[0] is None else ell[0].centre, lateral)
    eb = eye_features(lm, EYE_B, w, h, None if ell[1] is None else ell[1].centre, lateral)
    if ea is None or eb is None:
        return None
    fx, fy, fl, ap = [(a + b) / 2 for a, b in zip(ea, eb)]

    bs = {}
    if result.face_blendshapes:
        bs = {c.category_name: c.score for c in result.face_blendshapes[0]}
    if bs:
        blink = (bs.get("eyeBlinkLeft", 0.0) + bs.get("eyeBlinkRight", 0.0)) / 2
    else:
        blink = 1.0 if ap < 0.08 else 0.0
    down = (bs.get("eyeLookDownLeft", 0.0) + bs.get("eyeLookDownRight", 0.0)) / 2
    up = (bs.get("eyeLookUpLeft", 0.0) + bs.get("eyeLookUpRight", 0.0)) / 2
    bv = down - up

    yaw, pitch, _ = head_pose(result)
    hx, hy = lm[NOSE_TIP].x, lm[NOSE_TIP].y
    hs = math.hypot((lm[33].x - lm[263].x) * w, (lm[33].y - lm[263].y) * h) / w  # ~ 1 / distance caméra
    return np.array([fx, fy, fl, bv, ap, yaw, pitch, hx, hy, hs]), blink


def design_matrix(feats):
    fx, fy = feats[:, 0], feats[:, 1]
    return np.hstack([feats, (fx * fx)[:, None], (fy * fy)[:, None], (fx * fy)[:, None]])


class GazeModel:
    """Régression ridge pondérée : features -> point (x, y) normalisé dans la fenêtre.

    La tête entre dans le modèle de façon linéaire (yaw, pitch, position, distance) ; comme la
    calibration se fait tête en mouvement lent, ces coefficients sont réellement appris (l'œil
    compense le mouvement de la tête, la régression en tire la correction). En suivi, les features
    de tête sont bornées à ±HEAD_CLIP_Z écarts-types appris."""

    def __init__(self, lam):
        self.lam = lam  # par échantillon

    def fit(self, feats, targets, weights=None):
        """Apprend les coefficients à partir de feats (n, n_features) et targets (n, 2).

        weights : poids par échantillon (ex. group_weights), uniformes si None."""
        n = len(feats)
        # Poids renormalisés pour sommer à n : leur échelle ne change donc pas la force
        # effective de la régularisation (lam reste "par échantillon").
        sw = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
        sw = sw / sw.sum() * n
        # Features enrichies des termes quadratiques du regard (fx², fy², fx*fy).
        x = design_matrix(feats)
        # Standardisation pondérée de chaque colonne. L'écart-type est borné par SD_FLOORS
        # pour qu'une feature quasi constante pendant la calibration ne soit pas amplifiée 
        # démesurément puis n'explose en suivi.
        self.mu = np.average(x, axis=0, weights=sw)
        sd = np.sqrt(np.average((x - self.mu) ** 2, axis=0, weights=sw))
        self.sd = np.maximum(sd, SD_FLOORS)
        xs = (x - self.mu) / self.sd
        # Cible centrée : l'ordonnée à l'origine vaut ym et n'est pas pénalisée.
        self.ym = np.average(targets, axis=0, weights=sw)
        # Équations normales de la ridge pondérée :
        #   (Xs^T W Xs + lam*n*diag(PENALTY)) w = Xs^T W (y - ym)
        # PENALTY pénalise davantage (*4) les termes quadratiques que les termes linéaires.
        # Les deux colonnes de cibles (x, y) sont résolues d'un coup.
        a = xs.T @ (xs * sw[:, None]) + self.lam * n * np.diag(PENALTY)
        self.w = np.linalg.solve(a, (xs * sw[:, None]).T @ (targets - self.ym))
        return self

    def parametres(self):
        """Tableaux qui définissent le modèle (pour la sauvegarde de la calibration)."""
        return {"lam": self.lam, "mu": self.mu, "sd": self.sd, "ym": self.ym, "w": self.w}

    @classmethod
    def depuis_parametres(cls, d):
        n = len(SD_FLOORS)
        if any(k not in d for k in ("lam", "mu", "sd", "ym", "w")):
            raise ErreurCalibration("Calibration incomplète : ignorée")
        if d["mu"].shape != (n,) or d["sd"].shape != (n,) or d["ym"].shape != (2,) or d["w"].shape != (n, 2):
            raise ErreurCalibration("Calibration d'une autre version : ignorée")
        model = cls(float(d["lam"]))
        model.mu, model.sd, model.ym, model.w = (np.asarray(d[k], dtype=float) for k in ("mu", "sd", "ym", "w"))
        return model

    def predict(self, feats):
        z = (design_matrix(np.atleast_2d(feats)) - self.mu) / self.sd
        z[:, HEAD_COLS] = np.clip(z[:, HEAD_COLS], -HEAD_CLIP_Z, HEAD_CLIP_Z)
        return z @ self.w + self.ym


def group_weights(groups):
    """Poids 1/n par cible : chaque cible compte autant, quel que soit son nombre d'échantillons."""
    counts = {g: (groups == g).sum() for g in np.unique(groups)}
    return np.array([1.0 / counts[g] for g in groups])


def lopo_error(feats, targets, groups, lam):
    """Erreur absolue moyenne (x, y) en laissant à chaque fois une cible entière de côté."""
    wts = group_weights(groups)
    errs = []
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        if tr.sum() < 20:
            continue
        model = GazeModel(lam).fit(feats[tr], targets[tr], wts[tr])
        errs.append(np.abs(model.predict(feats[te]) - targets[te]).mean(axis=0))
    return np.vstack(errs).mean(axis=0) if errs else np.full(2, np.nan)


def reject_outliers(samples):
    """Retire les échantillons franchement aberrants (clignement partiel, saccade) d'une cible.

    Large volontairement : la tête bouge pendant la collecte, donc fx/fy varient légitimement
    (le tri fin se fait ensuite sur les résidus du modèle global)."""
    med = np.median(samples[:, :2], axis=0)
    mad = np.maximum(np.median(np.abs(samples[:, :2] - med), axis=0) * 1.4826, 0.01)
    keep = np.all(np.abs(samples[:, :2] - med) <= 5.0 * mad, axis=1)
    return samples[keep]


def fallback_gaze(feats):
    """Mapping approximatif avant calibration (le curseur bouge, mais sans précision)."""
    return np.array([0.5 + FALLBACK_GAIN_X * feats[0], 0.5 + FALLBACK_GAIN_Y * feats[1]])


class Calibration:
    """Machine à états : affiche une cible à la fois, collecte les features, rejette les aberrants.

    Pendant la collecte l'utilisateur bouge doucement la tête en gardant les yeux sur la cible :
    c'est ce qui permet au modèle d'apprendre la compensation de la tête."""

    def __init__(self):
        self.targets = [
            (CAL_MARGIN + (1 - 2 * CAL_MARGIN) * c / (CAL_COLS - 1),
             CAL_MARGIN + (1 - 2 * CAL_MARGIN) * r / (CAL_ROWS - 1))
            for r in range(CAL_ROWS) for c in range(CAL_COLS)
        ]
        random.shuffle(self.targets)  # ordre aléatoire : évite que l'œil anticipe la cible suivante
        self.idx = 0
        self.t0 = None
        self.retries = 0
        self.skipped = 0
        self.cur = []
        self.feats, self.targs, self.groups = [], [], []

    @property
    def done(self):
        return self.idx >= len(self.targets)

    @property
    def target(self):
        return self.targets[min(self.idx, len(self.targets) - 1)]

    @property
    def lead(self):
        """Préparation supplémentaire avant la toute première cible."""
        return CAL_LEAD_S if (self.idx == 0 and self.retries == 0) else 0.0

    @property
    def settle(self):
        return self.lead + CAL_SETTLE_S

    def phase_time(self, now):
        return 0.0 if self.t0 is None else now - self.t0

    def update(self, now, feats):
        """feats = vecteur valide (visage, pas de clignement) ou None."""
        if self.t0 is None:
            self.t0 = now
        t = now - self.t0
        if self.settle <= t < self.settle + CAL_COLLECT_S:
            if feats is not None:
                self.cur.append(feats)
        elif t >= self.settle + CAL_COLLECT_S:
            self._finish_point(now)

    def _finish_point(self, now):
        cur = np.array(self.cur) if self.cur else np.empty((0, len(FEATURE_NAMES)))
        self.cur = []
        if len(cur) >= CAL_MIN_SAMPLES:
            cur = reject_outliers(cur)
        if len(cur) >= CAL_MIN_SAMPLES:
            tx, ty = self.target
            self.feats.append(cur)
            self.targs.append(np.tile([tx, ty], (len(cur), 1)))
            self.groups.append(np.full(len(cur), self.idx))
            self.idx += 1
            self.retries = 0
        elif self.retries < 2:
            self.retries += 1  # on refait la même cible (visage perdu, clignements...)
        else:
            self.skipped += 1
            self.idx += 1
            self.retries = 0
        self.t0 = now

    def head_motion(self):
        """Écart-type moyen (yaw, pitch) en degrés à l'intérieur d'une cible : la tête a-t-elle bougé ?"""
        sds = [f[:, 5:7].std(axis=0) for f in self.feats if len(f) > 3]
        return np.mean(sds, axis=0) if sds else np.zeros(2)

    def distance(self):
        """Distance caméra médiane (cm, approximative) pendant la calibration, ou None."""
        if not self.feats:
            return None
        return distance_cm(float(np.median(np.vstack(self.feats)[:, 9])))

    def fit(self):
        """Retourne (modèle, erreur train x/y, erreur LOPO x/y, mouvement de tête) ou None si trop peu de cibles."""
        if len(self.feats) < CAL_MIN_POINTS:
            return None
        feats, targs, groups = np.vstack(self.feats), np.vstack(self.targs), np.concatenate(self.groups)
        # 1) choix de la régularisation par validation croisée (une cible entière laissée de côté)
        scores = [(lopo_error(feats, targs, groups, lam).sum(), lam) for lam in RIDGE_LAMBDAS]
        lam = min(scores)[1]
        wts = group_weights(groups)
        model = GazeModel(lam).fit(feats, targs, wts)
        # 2) retrait des échantillons aberrants d'après les résidus du modèle, puis réajustement
        res = np.linalg.norm(model.predict(feats) - targs, axis=1)
        med = np.median(res)
        mad = max(np.median(np.abs(res - med)) * 1.4826, 0.01)
        keep = res <= med + 3.5 * mad
        if keep.mean() >= 0.7 and not keep.all():
            feats, targs, groups, wts = feats[keep], targs[keep], groups[keep], wts[keep]
            model = GazeModel(lam).fit(feats, targs, wts)
        train = np.abs(model.predict(feats) - targs).mean(axis=0)
        cv = lopo_error(feats, targs, groups, lam)
        return model, train, cv, self.head_motion()


# --- Qualité du suivi -------------------------------------------------------------------------
def luminosite(image, lm=None):
    """Luminosité moyenne (0..255) de la boîte du visage (landmarks MediaPipe normalisés), ou de
    l'image entière sans visage. Mesurée sur une image réduite : coût négligeable."""
    lw, lh = LUMIERE_TAILLE
    gris = cv2.cvtColor(cv2.resize(image, (lw, lh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    if lm is not None:
        def bornes(v, n):  # intervalle de pixels (au moins 1) couvert par les coordonnées v, dans [0, n]
            a = min(max(int(min(v) * n), 0), n - 1)
            return a, min(max(math.ceil(max(v) * n), a + 1), n)
        (x0, x1), (y0, y1) = bornes([p.x for p in lm], lw), bornes([p.y for p in lm], lh)
        gris = gris[y0:y1, x0:x1]
    return float(gris.mean())


def instabilite(hist, n=QUALITE_FENETRE):
    """Médiane des sauts entre prédictions brutes successives (les saccades, brèves, sont ignorées)."""
    pts = list(hist)[-n:]
    if len(pts) < n:
        return None
    return float(np.median(np.linalg.norm(np.diff(np.asarray(pts, dtype=float), axis=0), axis=1)))


def diagnostic(visage, lum, angles=None, angles_max=(MAX_YAW_DEG, MAX_PITCH_DEG), instable=None):
    """Problème principal du suivi pour une image (texte court) ou None si tout va bien.
    angles = (yaw, pitch) de la tête ; instable = instabilite() ou None (pas calibré)."""
    if lum < LUMIERE_MIN:
        return QUALITE_SOMBRE
    if lum > LUMIERE_MAX:
        return QUALITE_CLAIRE
    if not visage:
        return QUALITE_VISAGE
    if angles is not None and any(abs(a) > QUALITE_PART_TETE * m for a, m in zip(angles, angles_max)):
        return QUALITE_TETE
    if instable is not None and instable > QUALITE_INSTABLE:
        return QUALITE_INSTABLE_TEXTE
    return None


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


# --- Sauvegarde de la calibration -------------------------------------------------------------
class ErreurCalibration(ValueError):
    """Fichier de calibration inutilisable ; le message (court) est affiché à l'écran."""


def ecrire_calibration(path, version, camera, resolution, iris_ellipse=False, **tableaux):
    """Écrit la calibration dans un .npz, de façon atomique (fichier temporaire puis renommage).
    iris_ellipse : mode du centre d'iris (avance.iris_ellipse) avec lequel le modèle a été appris."""
    path = os.fspath(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        np.savez(f, format=CALIBRATION_FORMAT, version=version, camera=camera,
                 resolution=np.asarray(resolution, dtype=int), iris_ellipse=np.array(bool(iris_ellipse)),
                 **tableaux)
    os.replace(tmp, path)


def lire_calibration(path, version, camera, resolution, iris_ellipse=False):
    """Relit un .npz écrit par ecrire_calibration -> dict de tableaux. Lève ErreurCalibration si le
    fichier est illisible, d'une autre version du tracker, d'une autre caméra / résolution, ou appris
    avec un autre centre d'iris (iris_ellipse : il change les mesures, donc le modèle). Un fichier
    sans la clé `iris_ellipse` date d'avant ce réglage : centre MediaPipe."""
    try:
        with np.load(path, allow_pickle=False) as d:
            d = {k: d[k] for k in d.files}
    except FileNotFoundError:
        raise ErreurCalibration("Pas de calibration sauvegardée")
    except Exception as e:  # zip tronqué, pas un .npz, droits...
        print(f"[CALIBRATION] {path} illisible : {e}")
        raise ErreurCalibration("Calibration illisible : ignorée")
    try:
        ok = int(d["format"]) == CALIBRATION_FORMAT and str(d["version"]) == version
        meme_camera = int(d["camera"]) == camera and tuple(d["resolution"]) == tuple(int(v) for v in resolution)
    except (KeyError, ValueError, TypeError):
        ok = False
    if not ok:
        raise ErreurCalibration("Calibration d'une autre version : ignorée")
    if not meme_camera:
        raise ErreurCalibration("Calibration d'une autre caméra : ignorée")
    if bool(d.get("iris_ellipse", False)) != bool(iris_ellipse):
        raise ErreurCalibration("Calibration faite avec un autre centre d'iris (iris_ellipse) : ignorée")
    return d


def supprimer_calibration(path):
    if path is None:
        return
    try:
        os.remove(path)
        print(f"Calibration sauvegardee effacee ({path})")
    except FileNotFoundError:
        pass
    except OSError as e:
        print(f"[CALIBRATION] impossible d'effacer {path} : {e}")


# --- Caméra / modèle --------------------------------------------------------------------------
def ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    print(f"Téléchargement du modèle vers {MODEL_PATH} ...")
    tmp = MODEL_PATH + ".part"
    urllib.request.urlretrieve(MODEL_URL, tmp)
    os.replace(tmp, MODEL_PATH)
    print("Terminé.")


def fixer_exposition(cap, valeur):
    """Désactive l'auto-exposition de la webcam et fixe la durée d'exposition. L'auto-exposition
    baisse la cadence quand la lumière baisse (20 images/s au lieu de 25-30). L'unité dépend du
    pilote : V4L2 (Linux, Raspberry Pi) en 1/10 000 s (ex. 150 = 15 ms ; rester sous 33 ms pour
    30 images/s), DirectShow / MSMF (Windows) en log2 de secondes (ex. -5 = 1/32 s). Retourne True
    si le pilote a accepté."""
    try:
        backend = cap.getBackendName()
    except (AttributeError, cv2.error):
        backend = ""
    manuel = 0.25 if backend in ("DSHOW", "MSMF") else 1  # valeur « exposition manuelle » de CAP_PROP_AUTO_EXPOSURE
    ok = bool(cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, manuel)) and bool(cap.set(cv2.CAP_PROP_EXPOSURE, valeur))
    if ok:
        print(f"[CAMERA] exposition fixee a {valeur} (auto-exposition desactivee)")
    else:
        print("[CAMERA] exposition manuelle refusee par le pilote : auto-exposition conservee")
    return ok


# picamera2 est installé par le système (apt) sur Raspberry Pi OS, hors du venv.
DOSSIER_PAQUETS_SYSTEME = "/usr/lib/python3/dist-packages"


class CameraPicamera2:
    """Caméra CSI du Raspberry Pi (libcamera) avec l'interface de cv2.VideoCapture utilisée ici :
    read, get, set, isOpened, release, getBackendName. Sur le Pi 5, OpenCV ouvre bien la caméra
    CSI en V4L2 mais n'en reçoit aucune image : il faut passer par picamera2."""

    def __init__(self, picam, resolution):
        self.picam, self.taille = picam, (int(resolution[0]), int(resolution[1]))
        # « RGB888 » de libcamera = octets dans l'ordre B, G, R : directement utilisable par OpenCV
        picam.configure(picam.create_video_configuration(main={"size": self.taille, "format": "RGB888"},
                                                         buffer_count=2))
        picam.start()
        self.ouverte = True

    def isOpened(self):
        return self.ouverte

    def getBackendName(self):
        return "PICAMERA2"

    def read(self):
        if not self.ouverte:
            return False, None
        try:
            return True, self.picam.capture_array("main")
        except Exception as e:  # caméra débranchée, erreur libcamera
            print(f"[CAMERA] picamera2 : {e}")
            return False, None

    def get(self, prop):
        return {cv2.CAP_PROP_FRAME_WIDTH: self.taille[0], cv2.CAP_PROP_FRAME_HEIGHT: self.taille[1],
                cv2.CAP_PROP_FPS: CAM_FPS}.get(prop, 0)

    def set(self, prop, valeur):
        """Seule l'exposition est transmise (même unité qu'en V4L2 : 1/10 000 s). Le reste est
        fixé à l'ouverture ; on l'accepte sans effet."""
        if prop == cv2.CAP_PROP_AUTO_EXPOSURE:
            self.picam.set_controls({"AeEnable": valeur != 1})
        elif prop == cv2.CAP_PROP_EXPOSURE:
            self.picam.set_controls({"AeEnable": False, "ExposureTime": int(valeur * 100)})  # en µs
        return True

    def release(self):
        if self.ouverte:
            self.ouverte = False
            self.picam.close()


def ouvrir_picamera2(cam_index, resolution, exposition=0):
    """Ouvre la caméra CSI n° cam_index avec picamera2. Retourne None si picamera2 est absent ou
    s'il n'y a pas de caméra CSI."""
    try:
        from picamera2 import Picamera2
    except ImportError:
        if DOSSIER_PAQUETS_SYSTEME in sys.path or not os.path.isdir(DOSSIER_PAQUETS_SYSTEME):
            return None
        sys.path.append(DOSSIER_PAQUETS_SYSTEME)  # à la fin : les paquets du venv restent prioritaires
        try:
            from picamera2 import Picamera2
        except Exception:
            return None
    try:
        if cam_index >= len(Picamera2.global_camera_info()):
            return None
        cam = CameraPicamera2(Picamera2(cam_index), resolution)
    except Exception as e:  # caméra occupée par un autre programme, erreur libcamera
        print(f"[CAMERA] picamera2 : {e}")
        return None
    print(f"[CAMERA] caméra CSI ouverte avec picamera2 (index {cam_index})")
    if exposition:
        fixer_exposition(cam, exposition)
    return cam


def resolution_obtenue(cap, demandee):
    """Résolution (largeur, hauteur) réellement fournie par la caméra, relue par CAP_PROP.
    Si le pilote ne la donne pas, on retombe sur la résolution demandée."""
    try:
        l, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    except Exception:
        l = h = 0
    return (l, h) if l > 0 and h > 0 else (int(demandee[0]), int(demandee[1]))


def _reglages_inferieurs(resolution):
    """Résolutions de repli, de la plus grande à la plus petite, strictement sous `resolution`."""
    return [r for r in ((1920, 1080), (1280, 720), (640, 480)) if r[0] < resolution[0]]


# Contrôle V4L2 « exposure_dynamic_framerate » (V4L2_CID_EXPOSURE_AUTO_PRIORITY) et requête
# VIDIOC_S_CTRL = _IOWR('V', 28, struct v4l2_control {__u32 id; __s32 value;}).
V4L2_CID_EXPOSURE_AUTO_PRIORITY = 0x009A0903
VIDIOC_S_CTRL = 0xC008561C


def desactiver_cadence_dynamique(cam_index):
    """Empêche l'auto-exposition de baisser la cadence quand la lumière baisse (Linux, V4L2).

    Beaucoup de webcams UVC ont `exposure_dynamic_framerate` actif : le soir, elles allongent
    l'exposition au-delà de la durée d'une image et passent de 30 à 15, voire 7,5 images/s. Désactivé,
    l'exposition est plafonnée à la durée d'une image (webcam du banc, le soir : 7,5 -> 17 à 21 images/s,
    même luminosité) ; sur une caméra qui ne compense pas, l'image peut être plus sombre (voir
    `gain_camera`). OpenCV n'expose pas ce contrôle :
    on le règle par ioctl sur /dev/videoN, que la capture soit ouverte ou non. Le réglage reste sur
    la caméra jusqu'à son débranchement. Retourne True si le pilote l'a accepté."""
    if not sys.platform.startswith("linux") or not isinstance(cam_index, int):
        return False
    import fcntl
    import struct
    chemin = f"/dev/video{cam_index}"
    try:
        fd = os.open(chemin, os.O_RDWR)
    except OSError:
        return False
    try:
        fcntl.ioctl(fd, VIDIOC_S_CTRL, bytearray(struct.pack("Ii", V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0)))
    except OSError as e:
        print(f"[CAMERA] cadence fixe non disponible sur {chemin} ({e.strerror or e})")
        return False
    finally:
        os.close(fd)
    print("[CAMERA] cadence fixe : l'auto-exposition ne baisse plus les images/s en faible lumière")
    return True


def _nom_fourcc(cap):
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    nom = "".join(chr((code >> 8 * i) & 0xFF) for i in range(4))
    return nom if nom.isprintable() and nom.strip() else "?"


def ouvrir_camera(cam_index, resolution, exposition=0, gain=0, cadence_fixe=True):
    """Ouvre la webcam (trackers v1 et v2).

    - Format : MJPG demandé d'abord. En USB 2.0, le format non compressé (YUYV) est limité par le débit
      (souvent 10 images/s en 1280x720) ; si la caméra ne donne aucune image en MJPG, on revient au
      format d'origine.
    - Résolution : relue et journalisée si elle diffère de la demande ; si la caméra ne donne aucune
      image, on essaie les résolutions inférieures (resolution_obtenue donne celle qui est utilisée).
    - exposition : 0 = automatique (avec cadence_fixe, voir desactiver_cadence_dynamique), sinon
      exposition fixe (fixer_exposition). gain : 0 = celui du pilote, sinon CAP_PROP_GAIN (unité du
      pilote), utile pour éclaircir l'image quand l'exposition est plafonnée.
    Si OpenCV n'ouvre pas la caméra ou n'en reçoit aucune image (caméra CSI du Raspberry Pi 5), on
    essaie picamera2 (format, gain et cadence n'y sont pas réglés)."""
    cap = cv2.VideoCapture(cam_index)
    if cap.isOpened():
        demandee = (int(resolution[0]), int(resolution[1]))
        origine = cap.get(cv2.CAP_PROP_FOURCC)
        for fourcc in [cv2.VideoWriter_fourcc(*"MJPG")] + ([origine] if origine else []):
            cap.set(cv2.CAP_PROP_FOURCC, fourcc)          # avant la résolution : V4L2 les négocie ensemble
            for essai in [demandee] + _reglages_inferieurs(demandee):
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, essai[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, essai[1])
                cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if cap.read()[0]:
                    obtenue = resolution_obtenue(cap, essai)
                    if obtenue != demandee:
                        print(f"[CAMERA] résolution demandée {demandee[0]}x{demandee[1]}, "
                              f"obtenue {obtenue[0]}x{obtenue[1]}")
                    print(f"[CAMERA] {obtenue[0]}x{obtenue[1]} {_nom_fourcc(cap)}, "
                          f"{cap.get(cv2.CAP_PROP_FPS):.0f} images/s annoncées")
                    if exposition:
                        fixer_exposition(cap, exposition)
                    elif cadence_fixe:
                        desactiver_cadence_dynamique(cam_index)
                    if gain:
                        ok = bool(cap.set(cv2.CAP_PROP_GAIN, gain))
                        print(f"[CAMERA] gain fixé à {gain}" if ok else "[CAMERA] gain refusé par le pilote")
                    return cap
        cap.release()
        picam = ouvrir_picamera2(cam_index, resolution, exposition)
        if picam is not None:
            return picam
        raise SystemExit(f"La webcam (index {cam_index}) s'ouvre mais ne donne aucune image. "
                         "Caméra CSI du Raspberry Pi : installer picamera2 (sudo apt install python3-picamera2).")
    picam = ouvrir_picamera2(cam_index, resolution, exposition)
    if picam is not None:
        return picam
    raise SystemExit(f"Impossible d'ouvrir la webcam (index {cam_index}).")


def draw_camera_overlay(image, lm, w, h, lines):
    # Tous les landmarks du visage (478 avec les iris), en petits points discrets.
    for p in lm:
        cv2.circle(image, (int(p.x * w), int(p.y * h)), 1, (200, 200, 200), -1)
    # Points utilisés par le modèle de regard, par-dessus.
    for eye in (EYE_A, EYE_B):
        for i in eye["contour"]:
            cv2.circle(image, (int(lm[i].x * w), int(lm[i].y * h)), 2, (0, 255, 0), -1)
        cv2.circle(image, (int(lm[eye["iris"]].x * w), int(lm[eye["iris"]].y * h)), 3, (0, 0, 255), -1)
        for k in ("outer", "inner"):
            cv2.circle(image, (int(lm[eye[k]].x * w), int(lm[eye[k]].y * h)), 2, (255, 128, 0), -1)
    for n, text in enumerate(lines):
        cv2.putText(image, text, (10, 25 + 22 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


def creer_detecteur():
    """FaceLandmarker MediaPipe (trackers v1 et v2)."""
    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_faces=1,  # le lissage temporel interne de MediaPipe n'est actif qu'avec 1 seul visage
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    return FaceLandmarker.create_from_options(options)


class GazeTracker:
    """Webcam + MediaPipe + modèle de regard.

    Deux façons de l'utiliser :
      * synchrone : appeler step() à chaque tour de boucle ;
      * en tâche de fond (recommandé, ex. Raspberry Pi) : start() lance un thread qui appelle step()
        en continu ; l'interface lit simplement les attributs et peut tourner à sa propre cadence.

    Attributs utiles :
      gaze     : np.array([x, y]) filtré, normalisé [0, 1] (peut sortir légèrement de l'intervalle)
      frame    : image caméra (BGR), annotée si annotate=True
      frame_id : incrémenté à chaque nouvelle image
      now      : instant (time.monotonic) de capture de la dernière image lue
      usable   : True si ce tour a sorti une mesure (en calibration : si l'image était exploitable)
      last_valid : valeur de `now` au dernier tour qui a sorti une mesure (None après une calibration)
      t_capture : instant de capture de l'image dont vient `gaze` (None s'il n'y en a pas encore).
                  Le regard sort avec une image de retard (SortieRegard) : now - t_capture ≈ une
                  période d'image, et (instant d'affichage - t_capture) mesure le retard du pipeline.
      raw_hist : derniers regards bruts sortis (sans le décalage `offset` de recentrage)
      status   : texte d'état (calibré ou non, erreur de validation...)
      cal      : Calibration en cours ou None
      alive    : False si la caméra a cessé de répondre
      qualite  : None si le suivi va bien, sinon un texte court (« Visage perdu », « Lumière faible »...)
      message_calibration : message pour l'utilisateur à la fin de la dernière calibration (ou None) ;
                            calibration_a_refaire : True si ce message conseille de recommencer
                            (calibration échouée ou douteuse)
      erreur_calibration  : erreur validée (x, y) en fraction de fenêtre, distance_calibration en cm
      taille_ecran, largeur_ecran_cm : à renseigner par l'interface (taille de la fenêtre en px, et
                            sa largeur physique en cm) pour exprimer l'erreur en px et en degrés

    calibration_file : si donné, la calibration y est sauvegardée après chaque calibration réussie
    et le fichier est effacé par reset() ; load_calibration(chemin) la relit (au lancement).

    Les commandes (start_calibration, recenter, reset...) sont mises en file et exécutées par le
    thread du tracker au début du step() suivant : on peut les appeler depuis n'importe quel thread.
    """

    def __init__(self, cam_index=0, resolution=(CAM_WIDTH, CAM_HEIGHT), blink_threshold=BLINK_THRESHOLD,
                 min_cutoff=ONE_EURO_MIN_CUTOFF, beta=ONE_EURO_BETA, annotate=False,
                 recal_weight=RECAL_WEIGHT, recal_decay=RECAL_DECAY, recal_max_points=RECAL_MAX_POINTS,
                 recal_window_s=RECAL_WINDOW_S, calibration_file=None, exposure=0, gain=0, cadence_fixe=True, iris_ellipse=False,
                 min_cutoff_y=None,
                 recal_mise_en_place_s=0.0, recal_mise_en_place_facteur=1.0, controle_calibration=True):
        ensure_model()
        self.cap = ouvrir_camera(cam_index, resolution, exposure, gain, cadence_fixe)
        self.landmarker = creer_detecteur()
        self.cam_index = cam_index
        self.resolution_demandee = tuple(int(v) for v in resolution)
        self.resolution = resolution_obtenue(self.cap, self.resolution_demandee)  # celle de la caméra
        self.calibration_file = calibration_file

        self.blink_threshold = blink_threshold
        self.annotate = annotate
        self.iris_ellipse = bool(iris_ellipse)   # centre d'iris au sous-pixel (fixé au lancement : il change le modèle)
        self.iris_details = None                 # dernier détail de l'ajustement (diagnostic)
        self.sortie = SortieRegard(min_cutoff, beta, ONE_EURO_D_CUTOFF, min_cutoff_y=min_cutoff_y)
        self.filters = self.sortie.filters   # réglables à chaud (main.appliquer_au_tracker)
        self.raw_hist = deque(maxlen=20)
        self.offset = np.zeros(2)
        self.gaze = np.array([0.5, 0.5])
        self.model, self.cal = None, None
        # recalibration continue (points ajoutés après la calibration, ex. à chaque clic)
        self.recal_weight, self.recal_decay = recal_weight, recal_decay
        self.recal_window_s = recal_window_s
        # mise en place : un point ajouté moins de recal_mise_en_place_s secondes après la fin de la
        # calibration (ou son rechargement) pèse recal_mise_en_place_facteur fois plus (0 s : inactif)
        self.recal_mise_en_place_s, self.recal_mise_en_place_facteur = recal_mise_en_place_s, recal_mise_en_place_facteur
        self._t_calibre = None                             # instant de fin de la calibration (ou de son rechargement)
        # accepté pour avoir la même interface que la v2 ; le v1 ne contrôle pas la dérive (toujours None)
        self.controle_calibration_actif = controle_calibration
        self.controle_calibration = None
        self.diag = None         # mesures de la dernière image (ap, fl, bv, lum), None sans visage
        self._echantillons = None  # échantillons de la dernière calibration de la session
        self.recal_corr = np.zeros((2, 2))                 # par axe : (offset, gain autour du centre)
        self.recal_points = deque(maxlen=max(1, int(recal_max_points)))  # (prédictions brutes, cible, poids)
        self._recent = deque(maxlen=300)                   # (instant de capture, prédiction brute) des images sorties
        self.status = "NON CALIBRE - appuie sur C"
        self.blink_until, self.last_ts, self.fps, self.last_frame = 0.0, -1, 0.0, None
        self._blink_prec = None  # score de clignement de l'image précédente (None : pas de visage)
        self._clign_prec = False # l'image précédente était un clignement : l'image courante est jetée
        self._tampon_cal = TamponClignement()   # calibration : jette l'image qui précède un clignement
        self.paupieres = None    # (gauche, droite) : fermeture de chaque paupière, voir scores_paupieres
        self.last_valid = None   # instant de la dernière mesure de regard exploitable
        self.regard_brut = None  # (instant de capture, regard brut (x, y)) de la dernière image sortie
        self.t_capture = None    # instant de capture de l'image dont vient self.gaze
        self.message_calibration, self.calibration_a_refaire = None, False
        self.erreur_calibration, self.distance_calibration = None, None
        self.taille_ecran, self.largeur_ecran_cm = None, None
        self.head_pose = None    # (yaw, pitch, roll, distance cm approximative) ou None
        self.qualite, self._qualite = None, Qualite()
        self.frame, self.frame_id, self.now, self.usable = None, 0, time.monotonic(), False
        self.alive = True
        self.start_time = time.monotonic()
        self._cmds = queue.Queue()
        self._thread, self._stop = None, threading.Event()

    # --- cycle de vie ---
    def start(self):
        """Lance la boucle de suivi dans un thread de fond."""
        self._thread = threading.Thread(target=self._run, name="gaze-tracker", daemon=True)
        self._thread.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            if not self.step():
                self.alive = False
                break

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.landmarker.close()
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # --- état ---
    @property
    def calibrating(self):
        return self.cal is not None

    @property
    def calibrated(self):
        return self.model is not None

    def gaze_fresh(self, max_age):
        """True si la dernière mesure de regard date de moins de max_age secondes."""
        last = self.last_valid
        return last is not None and time.monotonic() - last <= max_age

    # --- boucle ---
    def step(self):
        """Lit une image et met à jour le regard. Retourne False si la caméra ne répond plus."""
        while not self._cmds.empty():
            self._cmds.get_nowait()()

        success, image = self.cap.read()
        if not success:
            return False

        image = cv2.flip(image, 1)  # miroir ; les coins sont triés par x donc rien à inverser
        h, w = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        now = time.monotonic()
        ts = int((now - self.start_time) * 1000)
        if ts <= self.last_ts:  # MediaPipe exige des timestamps strictement croissants
            ts = self.last_ts + 1
        self.last_ts = ts
        if self.last_frame is not None:
            self.fps = 0.9 * self.fps + 0.1 / max(now - self.last_frame, 1e-3)
        self.last_frame = now

        result = self.landmarker.detect_for_video(mp_image, ts)
        self.paupieres = scores_paupieres(result)

        feats, blink = None, 0.0
        self.head_pose, self.diag = None, None
        lum = luminosite(image, result.face_landmarks[0] if result.face_landmarks else None)  # avant annotation
        if result.face_landmarks:
            details = {} if self.iris_ellipse else None
            out = extract_features(result, w, h, image, details) if self.iris_ellipse else extract_features(result, w, h)
            self.iris_details = details
            if out is not None:
                feats, blink = out
                self.diag = {"ap": float(feats[4]), "fl": float(feats[2]), "bv": float(feats[3]),
                             "lum": None if lum is None else float(lum)}
                # distance approximative : largeur apparente des yeux (hs, fraction de l'image), focale supposée
                self.head_pose = (float(feats[5]), float(feats[6]), 0.0, distance_cm(feats[9]))
                if self.annotate:
                    lines = [f"FPS {self.fps:.0f} | lum {lum:.0f}", f"blink {blink:.2f} (seuil {self.blink_threshold})",
                             f"yaw {feats[5]:+.0f} pitch {feats[6]:+.0f}",
                             f"fx {feats[0]:+.3f} fy {feats[1]:+.3f} bv {feats[3]:+.2f}"]
                    draw_camera_overlay(image, result.face_landmarks[0], w, h, lines)
        if feats is None and self.annotate:
            cv2.putText(image, "Pas de visage", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        is_blink = feats is not None and debut_clignement(blink, self._blink_prec, self.blink_threshold)
        if feats is not None and blink > self.blink_threshold:
            self.blink_until = now + BLINK_HOLD_S
        self._blink_prec = blink if feats is not None else None
        # l'image qui suit un clignement est jetée aussi (paupière qui se rouvre) ; celle qui le
        # précède l'est par le tampon d'une image (SortieRegard en usage, _tampon_cal en calibration)
        usable = feats is not None and not is_blink and not self._clign_prec and now >= self.blink_until
        self._clign_prec = is_blink
        if usable and (abs(feats[5]) > MAX_YAW_DEG or abs(feats[6]) > MAX_PITCH_DEG):
            usable = False  # visage trop de profil : l'estimation de l'iris n'est plus fiable

        prec = self._tampon_cal.update(now, feats if usable else None, is_blink)
        if self.cal is not None:
            if prec is not None:      # une image de retard : l'image précédente, jetée si elle précède un clignement
                self.cal.update(*prec)
            if self.cal.done:
                self._finish_calibration()
        else:
            brut, donnee = None, None
            if usable:
                if self.model is not None:
                    donnee = self.model.predict(feats)[0]   # avant recalibration (pour _refit_recal)
                    raw = self._apply_recal(donnee)
                else:
                    raw = fallback_gaze(feats)
                brut = raw + self.offset
            # une image de retard : l'image précédente sort maintenant (ou est jetée)
            sortie = self.sortie.update(now, brut, is_blink, donnee)
            usable = sortie is not None
            if usable:
                t_cap, brut, self.gaze, donnee = sortie
                if donnee is not None:
                    self._recent.append((t_cap, donnee))
                self.raw_hist.append(brut - self.offset)
                self.regard_brut = (t_cap, brut)   # avant le One Euro (détection de fixations, main.Visee)
                self.t_capture, self.last_valid = t_cap, now

        mesure = diagnostic(feats is not None, lum, None if feats is None else (feats[5], feats[6]),
                            (MAX_YAW_DEG, MAX_PITCH_DEG), instabilite(self.raw_hist) if self.model is not None else None)
        self.qualite = self._qualite.update(mesure, now)
        self.frame, self.now, self.usable = image, now, usable
        self.frame_id += 1
        return True

    def _finish_calibration(self):
        """Fin de la calibration : le modèle est installé dès que l'ajustement réussit. Une consigne
        non suivie (tête immobile) ou une erreur élevée ne donne qu'un avertissement."""
        fitted = self.cal.fit()
        if fitted is None:
            self.calibration_a_refaire = True
            self.status = "Calibration echouee (trop peu de points) - recommence avec C"
            self.message_calibration = "Calibration échouée (visage perdu, clignements ?).\nRecommence avec C."
            print(self.status)
        else:
            model, train, cv, head = fitted
            dist = self.cal.distance()
            erreur = texte_erreur(cv, self.taille_ecran, self.largeur_ecran_cm, dist)
            self.model = model
            self._clear_recal()
            self._t_calibre = time.monotonic()
            self._echantillons = self._garder_echantillons(self.cal)
            self.offset = np.zeros(2)
            self.raw_hist.clear()
            self.erreur_calibration, self.distance_calibration = cv, dist
            self.status = (f"CALIBRE - erreur validee: {erreur} "
                           f"(train {texte_erreur(train, self.taille_ecran, self.largeur_ecran_cm, dist)}) "
                           f"| lambda {self.model.lam} | tete: yaw {head[0]:.1f} pitch {head[1]:.1f} deg")
            defauts, conseil = [], "Vérifie l'éclairage et ta position, puis recommence (C)."
            if head.min() < CAL_HEAD_MIN_SD:
                # Tête immobile : les coefficients « tête » de la régression sont appris sans données et
                # extrapolent n'importe comment dès que la pose change (banc du 9/12 : 524 px d'erreur,
                # alors que l'erreur validée était l'une des meilleures). On garde la calibration, mais
                # on conseille de recommencer.
                defauts.append("la tête n'a pas assez bougé")
                conseil = "Recommence (C) en faisant de petits cercles avec le nez, les yeux sur le point."
                self.status += (f" | ATTENTION : la tete n'a pas assez bouge (minimum {CAL_HEAD_MIN_SD} deg "
                                f"sur chaque axe) - recommence (C) en bougeant doucement la tete")
            print(self.status + f" | cibles ignorees: {self.cal.skipped}")
            self.message_calibration, self.calibration_a_refaire = message_fin_calibration(
                erreur, cv, defauts, conseil)
            self._save_calibration()
        self._reset_filters()
        self.last_valid = None
        self.regard_brut = None
        self.cal = None

    @staticmethod
    def _garder_echantillons(cal):
        if not getattr(cal, "feats", None):
            return None
        f = np.vstack(cal.feats)
        return {"features": f, "cible": np.vstack(cal.targs), "groupe": np.concatenate(cal.groups),
                "yaw": f[:, 5].copy(), "pitch": f[:, 6].copy(), "ap": f[:, 4].copy()}

    def echantillons_calibration(self):
        """Échantillons de la dernière calibration de la session, pour np.savez_compressed :
        features, cible, groupe, et par échantillon yaw, pitch, ap (1D). None s'il n'y en a pas."""
        e = self._echantillons
        return None if e is None else {k: v.copy() for k, v in e.items()}

    def _reset_filters(self):
        """Repart de zéro : filtre One Euro et image en attente (après calibration, recentrage...)."""
        self.sortie.reset()
        self.t_capture = None

    # --- recalibration continue ---
    def _apply_recal(self, raw):
        b, g = self.recal_corr[:, 0], self.recal_corr[:, 1]
        return raw + b + g * (raw - 0.5)

    def _clear_recal(self):
        self.recal_points.clear()
        self._recent.clear()
        self.recal_corr = np.zeros((2, 2))

    def _refit_recal(self):
        """Corrige la sortie de la régression à partir des points ajoutés (ex. clics).

        Par axe, corrigé = brut + offset + gain × (brut − 0,5) ; moindres carrés pondérés avec un a priori
        gaussien qui ramène offset et gain vers 0. Chaque point pèse poids × recal_weight × recal_decay^âge
        (âge 0 = le plus récent ; poids : voir add_calibration_point), réparti sur ses images ; la
        fenêtre glissante garde recal_max_points points.
        """
        points = list(self.recal_points)
        if not points:
            self.recal_corr = np.zeros((2, 2))
            return
        raws = np.vstack([r for r, _, _ in points])
        targets = np.vstack([np.tile(t, (len(r), 1)) for r, t, _ in points])
        sw = np.concatenate([np.full(len(r), poids * self.recal_weight * self.recal_decay ** (len(points) - 1 - i) / len(r))
                             for i, (r, _, poids) in enumerate(points)]) / RECAL_NOISE ** 2
        prior = np.diag(1.0 / RECAL_SIGMA ** 2)
        for ax in range(2):
            x = np.column_stack([np.ones(len(raws)), raws[:, ax] - 0.5])
            a = x.T @ (x * sw[:, None]) + prior
            self.recal_corr[ax] = np.linalg.solve(a, (x * sw[:, None]).T @ (targets[:, ax] - raws[:, ax]))

    # --- commandes (thread-safe : exécutées par le thread du tracker) ---
    def start_calibration(self):
        def cmd():
            self.cal = Calibration()
            self._tampon_cal.reset()
            self.message_calibration, self.calibration_a_refaire = None, False
            print("Calibration : fixe chaque point des yeux et bouge DOUCEMENT la tete (petits cercles) pendant ce temps.")
        self._cmds.put(cmd)

    def cancel_calibration(self):
        def cmd():
            self.cal = None
            self.status = "Calibration annulee"
            self.message_calibration, self.calibration_a_refaire = "Calibration annulée", False
        self._cmds.put(cmd)

    def recenter(self):
        """Décale le regard pour que la position actuelle corresponde au centre de la fenêtre."""
        def cmd():
            if self.cal is None and self.raw_hist:
                self.offset = 0.5 - np.mean(self.raw_hist, axis=0)
                self._reset_filters()
                print("Recentre sur le milieu de la fenetre.")
        self._cmds.put(cmd)

    def add_calibration_point(self, target, t=None, poids=1.0):
        """Ajoute un point de recalibration : `target` (x, y normalisé, dans la fenêtre) est ce que
        l'utilisateur regardait pendant les recal_window_s secondes avant l'instant t (défaut :
        maintenant). `poids` (0 à 1) multiplie le poids du point : réduit quand le regard était loin
        du centre de la case (main.poids_recalibration) ; 0 = point ignoré. Exécuté par le thread
        du tracker."""
        t = time.monotonic() if t is None else t
        target = np.asarray(target, dtype=float)
        if poids <= 0:
            return

        def cmd():
            if self.model is None or self.cal is not None:
                return
            recent = [r for ts, r in self._recent if t - self.recal_window_s <= ts <= t]
            if len(recent) < 3:
                return
            p = float(poids)
            if (self._t_calibre is not None and self.recal_mise_en_place_s > 0
                    and t - self._t_calibre < self.recal_mise_en_place_s):
                p *= self.recal_mise_en_place_facteur   # phase de mise en place : le clic pèse plus
            # le regard affiché inclut le décalage de recentrage : on le retire de la cible
            self.recal_points.append((np.array(recent), target - self.offset, p))
            self._refit_recal()
        self._cmds.put(cmd)

    def reset(self):
        """Oublie la calibration, y compris le fichier sauvegardé (sinon elle reviendrait au lancement)."""
        def cmd():
            self._clear_recal()
            self.model, self.cal, self.offset = None, None, np.zeros(2)
            self._t_calibre, self._echantillons = None, None
            self.raw_hist.clear()
            self.status = "NON CALIBRE - appuie sur C"
            self._reset_filters()
            supprimer_calibration(self.calibration_file)
        self._cmds.put(cmd)

    # --- sauvegarde de la calibration ---
    def _save_calibration(self):
        """Appelé par le thread du tracker après une calibration réussie (si calibration_file)."""
        if self.calibration_file is None or self.model is None:
            return
        try:
            ecrire_calibration(self.calibration_file, "v1", self.cam_index, self.resolution,
                               iris_ellipse=self.iris_ellipse, **self.model.parametres())
            print(f"Calibration sauvegardee dans {self.calibration_file}")
        except OSError as e:
            print(f"[CALIBRATION] sauvegarde impossible : {e}")

    def save_calibration(self, path):
        """Écrit la calibration courante dans `path` (.npz). Exécuté par le thread du tracker."""
        def cmd():
            if self.model is None:
                print("Rien a sauvegarder : pas de calibration.")
                return
            try:
                ecrire_calibration(path, "v1", self.cam_index, self.resolution, iris_ellipse=self.iris_ellipse,
                                   **self.model.parametres())
                print(f"Calibration sauvegardee dans {path}")
            except OSError as e:
                print(f"[CALIBRATION] sauvegarde impossible : {e}")
        self._cmds.put(cmd)

    def load_calibration(self, path):
        """Relit une calibration sauvegardée. Le fichier est lu et vérifié tout de suite (lève
        ErreurCalibration s'il est inutilisable) ; le modèle est installé par le thread du tracker
        (immédiatement si le thread n'est pas encore lancé)."""
        model = GazeModel.depuis_parametres(lire_calibration(path, "v1", self.cam_index, self.resolution,
                                                                      self.iris_ellipse))

        def cmd():
            self.model, self.cal = model, None
            self._t_calibre = time.monotonic()
            self._clear_recal()
            self.offset = np.zeros(2)
            self.raw_hist.clear()
            self._reset_filters()
            self.status = "CALIBRE (rechargee)"
            print(f"Calibration chargee depuis {path}")
        if self._thread is None:
            cmd()
        else:
            self._cmds.put(cmd)

    def calibration_state(self):
        """(cible (x, y) normalisée, progression 0..1, en collecte ?, index, total, consigne) ou None."""
        cal = self.cal
        if cal is None:
            return None
        t = cal.phase_time(time.monotonic())
        settle = cal.settle
        frac = min(t / (settle + CAL_COLLECT_S), 1.0)
        collecte = t >= settle
        if cal.lead and t < cal.lead:
            info = ("Fixe chaque point des yeux, sans les quitter.",
                    "Pendant ce temps, bouge doucement la tête (petits cercles de quelques cm).")
        elif collecte:
            info = ("Garde les yeux sur le point",
                    "et continue de bouger doucement la tête.")
        else:
            info = ("", "")
        return cal.target, frac, collecte, min(cal.idx + 1, len(cal.targets)), len(cal.targets), info
