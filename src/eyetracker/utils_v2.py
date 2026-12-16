"""Eye tracker v2 : modèle géométrique 3D tête + yeux, robuste aux mouvements de tête.

Même API que utils.GazeTracker (remplacer `from utils import GazeTracker` par
`from utils_v2 import GazeTracker`), avec en plus :
  * calibration_hint       : consigne à afficher pendant la calibration (ou None) ;
  * head_pose              : (yaw, pitch, roll en degrés, distance en cm) ou None ;
  * save_calibration(p) / load_calibration(p) : garder la calibration entre deux lancements
    (sauvegarde automatique avec calibration_file, comme la v1) ;
  * add_calibration_point(cible) : recalibration continue (ex. à chaque clic), fenêtre glissante
    de points dont le poids décroît exponentiellement avec les points suivants.

Pourquoi la v1 perd la calibration quand la tête bouge
-------------------------------------------------------
La v1 régresse le point regardé sur la position 2D de l'iris dans l'œil + quelques features de
tête. Pendant la calibration la tête ne bouge presque pas : la régression n'apprend pas comment la
pose de la tête doit corriger le point, et le ridge écrase justement ces coefficients.

Ce que fait la v2
-----------------
1. Modèle 3D de la tête propre à l'utilisateur, construit à partir des points 3D MediaPipe
   (x, y, z) de toutes les images de la calibration (Procrustes généralisé sur ~60 points rigides :
   front, nez, pommettes, coins des yeux ; ni bouche ni sourcils). Échelle métrique via la
   distance inter-pupillaire moyenne (6.3 cm).
2. À chaque image : rétroprojection perspective exacte des landmarks (MediaPipe donne u, v et
   une profondeur relative z), puis pose de la tête (rotation R + position en cm) par Procrustes
   pondéré robuste.
3. Chaque globe oculaire est une sphère fixe dans le repère de la tête. Le rayon caméra qui passe
   par le pixel de l'iris est intersecté avec cette sphère -> position 3D de l'iris -> axe optique
   de l'œil, exprimé DANS LE REPÈRE DE LA TÊTE (angles θ, φ œil/tête, indépendants de la pose).
4. Regard = rayon 3D partant du milieu des deux yeux, de direction R · g(θ', φ') où θ', φ' sont
   les angles corrigés (offset kappa, gain, termes quadratiques, paupière). Il est intersecté
   avec le plan de l'écran (placé près de la caméra, inclinaison ajustée) puis passé dans une
   transformation affine plan -> fenêtre.
   Tourner ou déplacer la tête modifie R et l'origine du rayon : la géométrie le compense, il
   n'y a rien à « apprendre ».
5. Calibration : la grille de 16 points (tête immobile) + quelques points où l'on garde les yeux sur
   la cible en bougeant la tête. Ces échantillons fixent les paramètres que la tête immobile ne peut
   pas déterminer (gain réel des angles d'œil, distance). Ajustement par moindres carrés non
   linéaires robustes (Levenberg-Marquardt, perte soft-L1), avec des a priori physiques faibles.
"""
import math
import queue
import random
import threading
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np

from .utils import (BLINK_HOLD_S, BLINK_THRESHOLD, CAM_HEIGHT, CAM_WIDTH, CAL_COLLECT_S,
                   CAL_COLS, CAL_MARGIN, CAL_MIN_POINTS, CAL_MIN_SAMPLES, CAL_ROWS, CAL_SETTLE_S,
                   EYE_A, EYE_B, ONE_EURO_BETA, ONE_EURO_D_CUTOFF, ONE_EURO_MIN_CUTOFF,
                   ErreurCalibration, Qualite, SortieRegard, creer_detecteur, debut_clignement, diagnostic,
                   draw_camera_overlay, ecrire_calibration, ensure_model, extract_features, fallback_gaze,
                   scores_paupieres,
                   instabilite, lire_calibration, luminosite, message_fin_calibration, ouvrir_camera, resolution_obtenue,
                   supprimer_calibration, texte_erreur)

# --- Réglages géométriques ----------------------------------------------------------------------
CAM_HFOV_DEG = 60.0     # champ horizontal supposé de la webcam (ajusté en partie par la calibration)
IPD_CM = 6.3            # distance moyenne entre les centres des deux globes oculaires
EYE_RADIUS_CM = 1.15    # distance centre du globe -> centre de l'iris (pupille apparente)
EYE_DEPTH_CM = 1.0      # centre du globe derrière le milieu des coins de l'œil
MAX_HEAD_ANGLE_DEG = 50  # au-delà, la mesure est jugée inexploitable

# Phase « tête en mouvement » : on garde les yeux sur le point et on bouge doucement la tête.
CAL_HEAD_TARGETS = [(0.5, 0.5), (0.25, 0.3), (0.75, 0.7)]
CAL_HEAD_SETTLE_S = 1.0
CAL_HEAD_COLLECT_S = 4.5
CAL_HEAD_MIN_SAMPLES = 30
HEAD_GROUP_WEIGHT = 3.0  # poids d'une cible « tête en mouvement » relativement à une cible fixe
# Respect de la consigne (écarts-types intra-cible moyens). Tête immobile : 0,1 à 0,7° et 0,1 à 0,3 cm ;
# petits cercles avec le nez : ~2,7° (banc du 9/12/2026).
CAL_FIX_MAX_SD = 1.5     # degrés (yaw ou pitch) : au-delà, la tête a bougé pendant les cibles fixes
CAL_HEAD_MIN_SD_DEG = 2.0  # degrés : mouvement minimal en yaw et en pitch pendant la phase « tête »
CAL_HEAD_MIN_SD_CM = 0.5   # cm : variation de distance minimale pendant la phase « tête »

# Recalibration continue (points ajoutés après la calibration, voir add_calibration_point)
RECAL_WEIGHT = 1.0       # poids du point le plus récent (face à l'a priori qui ancre sur la calibration)
RECAL_DECAY = 0.8        # à chaque nouveau point, le poids des précédents est multiplié par ce facteur
RECAL_MAX_POINTS = 20    # taille de la fenêtre glissante
RECAL_WINDOW_S = 0.5     # images prises avant l'instant du point
# Paramètres recalibrés au clic : RECAL_PARAMS (offset θ, offset φ, gain θ, gain φ), défini avec P_TH / P_PH
RECAL_SIGMA = np.array([0.15, 0.15, 0.2, 0.2])  # a priori : rad pour les offsets, sans unité pour les gains

# Consigne « plisse légèrement les yeux » : fait varier l'ouverture `ap` pendant la calibration pour que
# le modèle apprenne l'effet des paupières sur φ.
CAL_PLISSER = 3          # nombre de cibles fixes où l'on plisse les yeux (0 = pas de consigne)
CAL_AP_MIN_CV = 0.04     # variation relative minimale de l'ouverture (écart-type / moyenne) sur la calibration
AP_ECHELLE = 0.1         # `ap` centré est divisé par cette échelle : le coefficient est en rad par 0,1 d'ouverture

FIT_SIGMA = 0.03        # bruit typique par échantillon (fraction de fenêtre), échelle de la perte robuste
MODEL_MAX_FRAMES = 150  # images utilisées pour construire le modèle de tête

# Points du maillage MediaPipe à peu près rigides (pas de bouche, mâchoire, sourcils ni paupières).
RIGID_IDX = sorted({
    1, 4, 5, 6, 168, 197, 195, 45, 275, 48, 278, 98, 327, 220, 440,           # nez
    10, 151, 9, 8, 109, 338, 67, 297, 103, 332, 54, 284, 108, 337,            # front
    33, 133, 263, 362, 130, 359, 243, 463, 226, 446, 244, 464,                # coins / orbites
    116, 345, 117, 346, 118, 347, 123, 352, 50, 280, 101, 330, 36, 266,       # pommettes
    127, 356, 234, 454, 93, 323, 21, 251, 162, 389, 139, 368, 71, 301,        # tempes / côtés
})
_RI = {lm: i for i, lm in enumerate(RIGID_IDX)}
IRIS_A, IRIS_B = EYE_A["iris"], EYE_B["iris"]


# --- Géométrie de base ----------------------------------------------------------------------------
def landmarks_array(lm, w, h):
    """Landmarks MediaPipe -> tableau (N, 3) en pixels (z à la même échelle que x)."""
    return np.array([(p.x, p.y, p.z) for p in lm], dtype=float) * np.array([w, h, w])


def umeyama(x, y, wts=None):
    """Similarité qui minimise sum w |y - (s R x + t)|². Retourne (s, R, t)."""
    wts = np.ones(len(x)) if wts is None else wts
    ws = wts / wts.sum()
    mx, my = ws @ x, ws @ y
    xc, yc = x - mx, y - my
    u, d, vt = np.linalg.svd((yc * ws[:, None]).T @ xc)
    sign = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2] = -1.0
    rot = (u * sign) @ vt
    s = float((d * sign).sum() / (ws @ (xc ** 2).sum(axis=1)))
    return s, rot, my - s * rot @ mx


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def euler_deg(rot):
    """(yaw, pitch, roll) de la tête en degrés : yaw > 0 = visage tourné vers la droite de l'image,
    pitch > 0 = tête baissée."""
    fwd = -rot[:, 2]  # direction du visage (l'axe z de la tête pointe vers l'arrière)
    yaw = math.degrees(math.atan2(fwd[0], -fwd[2]))
    pitch = math.degrees(math.atan2(fwd[1], math.hypot(fwd[0], fwd[2])))
    roll = math.degrees(math.atan2(rot[1, 0], rot[0, 0]))
    return yaw, pitch, roll


class Camera:
    """Caméra sténopé, centre optique au milieu de l'image."""

    def __init__(self, w, h, f=None):
        self.w, self.h = w, h
        self.f = f if f is not None else (w / 2) / math.tan(math.radians(CAM_HFOV_DEG) / 2)
        self.c = np.array([w / 2, h / 2])

    def ray(self, px):
        return np.array([(px[0] - self.c[0]) / self.f, (px[1] - self.c[1]) / self.f, 1.0])

    def backproject(self, lmk):
        """Points rigides en 3D, à un facteur d'échelle Z0 près (profondeur inconnue).

        MediaPipe donne (u, v) = projection perspective exacte et z = écart de profondeur exprimé en
        pixels (dz * f / Z0). Un point est donc à la profondeur Z = Z0 (1 + z / f) et vaut
        Z0 (1 + z / f) K^-1 [u, v, 1] : tout est proportionnel à Z0, que la similarité de Procrustes
        retrouve comme facteur d'échelle. Pas d'approximation orthographique, la perspective (tête
        décalée sur le côté, proche de la caméra) est prise en compte exactement.
        """
        q = lmk[RIGID_IDX]
        rays = np.column_stack([(q[:, :2] - self.c) / self.f, np.ones(len(q))])
        return rays * (1.0 + q[:, 2:3] / self.f)


# --- Modèle de la tête ----------------------------------------------------------------------------
class HeadModel:
    """Forme 3D rigide de la tête (cm, repère tête : x droite, y bas, z vers l'arrière) + yeux."""

    def __init__(self, pts, eyes, cam):
        self.pts = pts      # (K, 3) points RIGID_IDX, centrés
        self.eyes = eyes    # (2, 3) centres des globes (A puis B)
        self.cam = cam

    @classmethod
    def build(cls, lmks, cam):
        """Procrustes généralisé sur une liste de tableaux de landmarks (N, 3) en pixels."""
        if len(lmks) > MODEL_MAX_FRAMES:
            lmks = [lmks[i] for i in np.linspace(0, len(lmks) - 1, MODEL_MAX_FRAMES).astype(int)]
        clouds = [cam.backproject(l) for l in lmks]
        ref = clouds[0] - clouds[0].mean(axis=0)
        ref /= np.sqrt((ref ** 2).sum(axis=1).mean())
        for _ in range(4):
            aligned = []
            for q in clouds:
                s, r, t = umeyama(q, ref)
                aligned.append(s * q @ r.T + t)
            # moyenne robuste : médiane par point (rejette les images aberrantes)
            ref = np.median(np.array(aligned), axis=0)
            ref -= ref.mean(axis=0)
            ref /= np.sqrt((ref ** 2).sum(axis=1).mean())

        mid_a = (ref[_RI[EYE_A["outer"]]] + ref[_RI[EYE_A["inner"]]]) / 2
        mid_b = (ref[_RI[EYE_B["outer"]]] + ref[_RI[EYE_B["inner"]]]) / 2
        k = IPD_CM / np.linalg.norm(mid_b - mid_a)
        pts, mid_a, mid_b = ref * k, mid_a * k, mid_b * k

        # repère du visage : z = normale (direction de moindre variance), orientée vers l'arrière
        _, _, vt = np.linalg.svd(pts - pts.mean(axis=0))
        z = vt[2] if vt[2][2] > 0 else -vt[2]
        x = mid_b - mid_a
        x = x - (x @ z) * z
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        basis = np.stack([x, y, z], axis=1)
        pts, mid_a, mid_b = pts @ basis, mid_a @ basis, mid_b @ basis
        back = np.array([0.0, 0.0, EYE_DEPTH_CM])
        return cls(pts, np.stack([mid_a + back, mid_b + back]), cam)

    def pose(self, lmk):
        """(R tête->caméra, position caméra de l'origine du modèle en cm, 1/Z0)."""
        q = self.cam.backproject(lmk)
        s, r, t = umeyama(self.pts, q)
        for _ in range(2):  # repondération robuste (landmark mal placé, occlusion partielle)
            res = np.linalg.norm(q - (s * self.pts @ r.T + t), axis=1)
            sig = 1.4826 * np.median(res) + 1e-9
            s, r, t = umeyama(self.pts, q, 1.0 / (1.0 + (res / (2.5 * sig)) ** 2))
        return r, t / s, s

    def observe(self, lmk):
        """Mesure géométrique d'une image : dict (O, R, ang, ...) ou None."""
        r, center, s = self.pose(lmk)
        if s <= 0 or not np.all(np.isfinite(r)):
            return None
        eyes = center + self.eyes @ r.T                        # centres des globes, repère caméra
        cam = self.cam
        proj = eyes[:, :2] / eyes[:, 2:] * cam.f + cam.c
        irises = [lmk[IRIS_A, :2], lmk[IRIS_B, :2]]
        if np.linalg.norm(irises[0] - proj[0]) > np.linalg.norm(irises[0] - proj[1]):
            irises.reverse()  # sécurité : chaque iris va avec l'œil le plus proche
        dirs = []
        for e, px in zip(eyes, irises):
            ray = cam.ray(px)
            a, b, c = ray @ ray, ray @ e, e @ e - EYE_RADIUS_CM ** 2
            disc = b * b - a * c
            lam = (b - math.sqrt(disc)) / a if disc > 0 else b / a  # face avant de la sphère
            v = lam * ray - e
            dirs.append(r.T @ (v / np.linalg.norm(v)))          # axe optique dans le repère tête
        v = dirs[0] + dirs[1]
        v /= np.linalg.norm(v)
        theta = math.atan2(v[0], -v[2])
        phi = math.atan2(v[1], math.hypot(v[0], v[2]))
        return {"O": eyes.mean(axis=0), "R": r, "ang": np.array([theta, phi]), "dirs": dirs}


# --- Modèle de regard géométrique -----------------------------------------------------------------
def _basis(ang, bv, ap=None):
    """Base de la correction des angles. `ap` : ouverture des yeux centrée et mise à l'échelle
    (voir GeoGazeModel.ap_centre) ; None = terme nul."""
    th, ph = ang[:, 0], ang[:, 1]
    ap = np.zeros_like(th) if ap is None else ap
    return np.stack([np.ones_like(th), th, ph, th * th, ph * ph, th * ph, bv, ap], axis=1)


N_BASIS = 8
# Paramètres : 0-5 affine plan->fenêtre | 6-13 correction θ | 14-21 correction φ |
#              22-23 inclinaison de l'écran (autour de x, y) | 24 log(facteur de focale)
# Dernier terme de chaque base : ouverture des yeux (paupières). Il n'agit que sur φ : l'a priori de θ
# est quasi nul, ce qui le désactive.
P_SCREEN, P_TH, P_PH, P_TILT, P_KF, N_PARAMS = 0, 6, 14, 22, 24, 25
P_AP = N_BASIS - 1       # position du terme d'ouverture dans un bloc de correction
PRIOR_SIGMA = np.full(N_PARAMS, np.inf)
PRIOR_SIGMA[P_TH:P_TH + N_BASIS] = [0.15, 0.5, 0.2, 1.0, 1.0, 1.0, 0.2, 1e-3]
PRIOR_SIGMA[P_PH:P_PH + N_BASIS] = [0.15, 0.2, 0.6, 1.0, 1.0, 1.0, 0.4, 0.15]
PRIOR_SIGMA[P_TILT:P_TILT + 2] = 0.35
PRIOR_SIGMA[P_KF] = 0.3
RECAL_PARAMS = np.array([P_TH, P_PH, P_TH + 1, P_PH + 2])   # offset θ, offset φ, gain θ, gain φ


def levenberg_marquardt(fun, p, iters=60, tol=1e-8):
    r = fun(p)
    cost, mu = r @ r, 1e-3
    for _ in range(iters):
        jac = np.empty((len(r), len(p)))
        for j in range(len(p)):
            hstep = 1e-6 * max(1.0, abs(p[j]))
            pj = p.copy()
            pj[j] += hstep
            jac[:, j] = (fun(pj) - r) / hstep
        a, g = jac.T @ jac, jac.T @ r
        dg = np.diag(a) + 1e-9
        while True:
            pn = p + np.linalg.solve(a + mu * np.diag(dg), -g)
            rn = fun(pn)
            cn = rn @ rn
            if np.isfinite(cn) and cn < cost:
                break
            mu *= 4.0
            if mu > 1e10:
                return p
        done = cost - cn < tol * cost
        p, r, cost, mu = pn, rn, cn, max(mu / 3.0, 1e-9)
        if done:
            break
    return p


class GeoGazeModel:
    """Rayon de regard 3D (origine entre les yeux, direction R·g(θ',φ')) ∩ plan de l'écran."""

    def __init__(self, params=None, ap_ref=0.0):
        self.p = params
        self.ap_ref = float(ap_ref)   # ouverture moyenne de la calibration : le terme d'ouverture est centré dessus

    @staticmethod
    def ap_centre(obs, ap_ref):
        """Ouverture des yeux centrée sur celle de la calibration, à l'échelle AP_ECHELLE (0 si absente)."""
        if "ap" not in obs:
            return None
        return (np.asarray(obs["ap"], dtype=float) - ap_ref) / AP_ECHELLE

    @staticmethod
    def predict_with(p, obs, ap_ref=0.0):
        f = _basis(obs["ang"], obs["bv"], GeoGazeModel.ap_centre(obs, ap_ref))
        th = obs["ang"][:, 0] + f @ p[P_TH:P_TH + N_BASIS]
        ph = obs["ang"][:, 1] + f @ p[P_PH:P_PH + N_BASIS]
        gh = np.stack([np.cos(ph) * np.sin(th), np.sin(ph), -np.cos(ph) * np.cos(th)], axis=1)
        g = np.einsum("nij,nj->ni", obs["R"], gh)
        o = obs["O"] * np.array([1.0, 1.0, math.exp(p[P_KF])])
        rs = rot_x(p[P_TILT]) @ rot_y(p[P_TILT + 1])
        n = rs[:, 2]
        den = g @ n
        den = np.where(den > -1e-2, -1e-2, den)  # regard qui s'éloigne de l'écran : on borne
        pt = o + (-(o @ n) / den)[:, None] * g
        a, b = pt @ rs[:, 0], pt @ rs[:, 1]
        s = p[P_SCREEN:P_SCREEN + 6]
        return np.stack([s[0] * a + s[1] * b + s[2], s[3] * a + s[4] * b + s[5]], axis=1)

    def predict(self, obs):
        return self.predict_with(self.p, obs, self.ap_ref)

    def fit(self, obs, targets, weights, p0=None, iters=60, ap_ref=None):
        """`ap_ref` : ouverture de référence (défaut : moyenne pondérée des observations, soit celle de la
        calibration). Un terme d'ouverture centré ne décale pas le modèle à l'ouverture moyenne."""
        if ap_ref is None:
            ap_ref = float(np.average(obs["ap"], weights=weights)) if "ap" in obs and weights.sum() > 0 else 0.0
        self.ap_ref = float(ap_ref)
        ref = self.ap_ref
        if p0 is None:
            p0 = np.zeros(N_PARAMS)
            p0[[0, 4]] = 1.0  # identité pour l'affine, puis vrai départ par moindres carrés linéaires
            ab = self.predict_with(p0, obs, ref)
            design = np.column_stack([ab, np.ones(len(ab))])
            sw = np.sqrt(weights)[:, None]
            coef = np.linalg.lstsq(design * sw, targets * sw, rcond=None)[0]
            p0[0:3], p0[3:6] = coef[:, 0], coef[:, 1]
        sw = np.sqrt(weights)
        finite = np.isfinite(PRIOR_SIGMA)

        def residuals(p):
            r = ((self.predict_with(p, obs, ref) - targets) / FIT_SIGMA).ravel()
            r = np.sign(r) * np.sqrt(2.0 * (np.sqrt(1.0 + r * r) - 1.0))  # perte soft-L1 (robuste)
            return np.concatenate([r * np.repeat(sw, 2), p[finite] / PRIOR_SIGMA[finite]])

        self.p = levenberg_marquardt(residuals, p0, iters=iters)
        return self


def stack_obs(obs_list, bvs, aps=None):
    """Empile des observations. `aps` : ouverture des yeux de chaque image (défaut : la clé « ap » de
    chaque observation, 0 si elle manque)."""
    if aps is None:
        aps = [o.get("ap", 0.0) for o in obs_list]
    return {"O": np.array([o["O"] for o in obs_list]), "R": np.array([o["R"] for o in obs_list]),
            "ang": np.array([o["ang"] for o in obs_list]), "bv": np.asarray(bvs, dtype=float),
            "ap": np.asarray(aps, dtype=float)}


def subset(obs, mask):
    return {k: v[mask] for k, v in obs.items()}


def defauts_mouvement(fix, head):
    """Consigne de calibration non respectée : liste de textes courts (vide si tout va bien).

    fix, head : écarts-types intra-cible moyens (yaw °, pitch °, distance cm) pendant les cibles
    fixes et pendant la phase « tête en mouvement » (None si absente). Sans mouvement pendant la
    phase 2, le gain des angles de l'œil et l'échelle de distance ne se distinguent pas : le modèle
    amplifie alors les mouvements de tête (banc du 9/12 : 215 px/°)."""
    defauts = []
    if fix is not None and max(fix[0], fix[1]) > CAL_FIX_MAX_SD:
        defauts.append("la tête a bougé pendant les points fixes")
    if head is not None:
        manque = [nom for nom, v, mini in (("gauche-droite", head[0], CAL_HEAD_MIN_SD_DEG),
                                          ("haut-bas", head[1], CAL_HEAD_MIN_SD_DEG),
                                          ("avant-arrière", head[2], CAL_HEAD_MIN_SD_CM)) if v < mini]
        if manque:
            defauts.append("la tête n'a pas assez bougé sur les derniers points (" + ", ".join(manque) + ")")
    return defauts


def defauts_ouverture(cv):
    """Variation d'ouverture des yeux insuffisante : liste de textes courts (vide si tout va bien ou si la
    consigne « plisse les yeux » n'était pas demandée, cv = None).

    cv : écart-type / moyenne de l'ouverture `ap` sur les cibles fixes. Sans variation, le terme
    d'ouverture n'est pas appris : il reste à 0 (a priori) et ne corrige rien."""
    if cv is not None and cv < CAL_AP_MIN_CV:
        return ["l'ouverture des yeux a trop peu varié (plisse légèrement les yeux quand la consigne le demande)"]
    return []


def group_weights(groups, kinds):
    w = np.zeros(len(groups))
    for g in np.unique(groups):
        m = groups == g
        w[m] = (HEAD_GROUP_WEIGHT if kinds[m][0] == "head" else 1.0) / m.sum()
    return w / w.mean()


# --- Calibration ----------------------------------------------------------------------------------
class Calibration3D:
    """Grille de cibles fixes (tête immobile) puis cibles « tête en mouvement ».

    Les images brutes (landmarks) sont gardées : le modèle de tête est construit à la fin à partir de
    toutes les images, puis les mesures géométriques sont recalculées avec ce modèle.
    """

    def __init__(self, head_phase=True, plisser=0):
        """plisser : nombre de cibles fixes où l'on demande de plisser légèrement les yeux (réparties
        régulièrement, jamais la première), ou liste des rangs de cibles fixes à plisser."""
        grid = [(CAL_MARGIN + (1 - 2 * CAL_MARGIN) * c / (CAL_COLS - 1),
                 CAL_MARGIN + (1 - 2 * CAL_MARGIN) * r / (CAL_ROWS - 1))
                for r in range(CAL_ROWS) for c in range(CAL_COLS)]
        random.shuffle(grid)
        self.steps = [(t, "fix") for t in grid]
        if head_phase:
            self.steps += [(t, "head") for t in CAL_HEAD_TARGETS]
        n_fix = len(grid)
        if isinstance(plisser, (int, np.integer)):
            n = max(0, min(int(plisser), n_fix - 1))
            self.plisse = {int(round(i)) for i in np.linspace(0, n_fix, n + 2)[1:-1]} if n else set()
        else:
            self.plisse = {int(i) for i in plisser if 0 <= int(i) < n_fix}
        self.idx, self.t0, self.retries, self.skipped = 0, None, 0, 0
        self.cur = []
        self.samples = []  # (landmarks, bv, cible, groupe, type, ap)

    @property
    def done(self):
        return self.idx >= len(self.steps)

    @property
    def target(self):
        return self.steps[min(self.idx, len(self.steps) - 1)][0]

    @property
    def kind(self):
        return self.steps[min(self.idx, len(self.steps) - 1)][1]

    @property
    def plisser_actuel(self):
        """La cible courante demande de plisser légèrement les yeux."""
        return not self.done and self.idx in self.plisse

    def durations(self):
        return (CAL_HEAD_SETTLE_S, CAL_HEAD_COLLECT_S) if self.kind == "head" else (CAL_SETTLE_S, CAL_COLLECT_S)

    def phase_time(self, now):
        return 0.0 if self.t0 is None else now - self.t0

    def update(self, now, sample):
        """sample = (landmarks (N, 3), bv, ap) si exploitable (ap facultatif : 0), sinon None."""
        if self.t0 is None:
            self.t0 = now
            self._announce()
        settle, collect = self.durations()
        t = now - self.t0
        if settle <= t < settle + collect:
            if sample is not None:
                self.cur.append(sample)
        elif t >= settle + collect:
            self._finish_point(now)

    def _announce(self):
        if self.plisser_actuel:
            print("Calibration : plisse légèrement les yeux sur cette cible.")
        if self.kind == "head" and (self.idx == 0 or self.steps[self.idx - 1][1] != "head"):
            print("Calibration : garde les yeux sur le point et bouge doucement la tête "
                  "(gauche-droite, haut-bas, avant-arrière).")

    def _finish_point(self, now):
        cur, self.cur = self.cur, []
        need = CAL_HEAD_MIN_SAMPLES if self.kind == "head" else CAL_MIN_SAMPLES
        if len(cur) >= need:
            for lmk, bv, *reste in cur:
                self.samples.append((lmk, bv, self.target, self.idx, self.kind, reste[0] if reste else 0.0))
            self.idx += 1
            self.retries = 0
        elif self.retries < 2:
            self.retries += 1
        else:
            self.skipped += 1
            self.idx += 1
            self.retries = 0
        self.t0 = now
        if not self.done:
            self._announce()

    def fit(self, cam):
        """(HeadModel, GeoGazeModel, erreur train, erreur LOPO, erreur tête en mouvement, mouvement) ou None.

        mouvement : {"fix": ..., "head": ..., "distance": cm} ; fix / head = écarts-types intra-cible
        moyens (yaw °, pitch °, distance cm) des deux phases (None si la phase est absente)."""
        fix_groups = {s[3] for s in self.samples if s[4] == "fix"}
        if len(fix_groups) < CAL_MIN_POINTS:
            return None
        head = HeadModel.build([s[0] for s in self.samples], cam)

        obs_list, keep = [], []
        for i, s in enumerate(self.samples):
            o = head.observe(s[0])
            if o is not None:
                obs_list.append(o)
                keep.append(i)
        smp = [self.samples[i] for i in keep]
        obs = stack_obs(obs_list, [s[1] for s in smp], [s[5] for s in smp])
        targets = np.array([s[2] for s in smp], dtype=float)
        groups = np.array([s[3] for s in smp])
        kinds = np.array([s[4] for s in smp])

        # aberrants (clignement partiel, saccade) : seulement pour les cibles fixes, sur les angles œil/tête
        mask = np.ones(len(smp), dtype=bool)
        for g in np.unique(groups[kinds == "fix"]):
            m = groups == g
            a = obs["ang"][m]
            med = np.median(a, axis=0)
            mad = np.maximum(np.median(np.abs(a - med), axis=0) * 1.4826, 0.003)
            mask[np.where(m)[0][~np.all(np.abs(a - med) <= 3.5 * mad, axis=1)]] = False
        obs, targets, groups, kinds = subset(obs, mask), targets[mask], groups[mask], kinds[mask]

        weights = group_weights(groups, kinds)
        model = GeoGazeModel().fit(obs, targets, weights)
        err = np.abs(model.predict(obs) - targets)
        fix = kinds == "fix"

        # mouvement de la tête à l'intérieur de chaque cible : la consigne a-t-elle été suivie ?
        poses = np.array([(*euler_deg(r)[:2], o[2]) for r, o in zip(obs["R"], obs["O"])])

        def mouvement(sel):
            sds = [poses[groups == g].std(axis=0) for g in np.unique(groups[sel]) if (groups == g).sum() > 3]
            return np.mean(sds, axis=0) if sds else None
        ap_fix = obs["ap"][fix]
        ap_moy = float(ap_fix.mean())
        bouge = {"fix": mouvement(fix), "head": mouvement(~fix), "distance": float(np.median(poses[:, 2])),
                 # ouverture des yeux sur les cibles fixes : (moyenne, écart-type relatif)
                 "ouverture": (ap_moy, float(ap_fix.std() / ap_moy) if ap_moy > 0 else 0.0)}
        train = err[fix].mean(axis=0)
        head_err = err[~fix].mean(axis=0) if (~fix).any() else None

        cv = []
        for g in np.unique(groups[fix]):
            w = weights.copy()
            w[groups == g] = 0.0
            m = GeoGazeModel().fit(obs, targets, w, p0=model.p.copy(), iters=3, ap_ref=model.ap_ref)
            te = groups == g
            cv.append(np.abs(m.predict(subset(obs, te)) - targets[te]))
        cv = np.vstack(cv).mean(axis=0)
        return head, model, train, cv, head_err, bouge


# --- Tracker --------------------------------------------------------------------------------------
class GazeTracker:
    """Webcam + MediaPipe + modèle géométrique 3D. Même interface que utils.GazeTracker.

    Attributs : gaze, frame, frame_id, now, usable, last_valid, t_capture, raw_hist, status, cal,
    alive, qualite, calibration_file, message_calibration, calibration_a_refaire, erreur_calibration,
    distance_calibration, taille_ecran, largeur_ecran_cm (voir utils.GazeTracker), plus head_pose
    (yaw, pitch, roll, distance cm) et calibration_hint.
    """

    def __init__(self, cam_index=0, resolution=(CAM_WIDTH, CAM_HEIGHT), blink_threshold=BLINK_THRESHOLD,
                 min_cutoff=ONE_EURO_MIN_CUTOFF, beta=ONE_EURO_BETA, annotate=False, head_phase=True,
                 recal_weight=RECAL_WEIGHT, recal_decay=RECAL_DECAY, recal_max_points=RECAL_MAX_POINTS,
                 recal_window_s=RECAL_WINDOW_S, calibration_file=None, exposure=0,
                 plisser=CAL_PLISSER, iris_ellipse=False):
        ensure_model()
        self.cap = ouvrir_camera(cam_index, resolution, exposure)
        self.landmarker = creer_detecteur()
        self.cam_index = cam_index
        self.resolution_demandee = tuple(int(v) for v in resolution)
        self.resolution = resolution_obtenue(self.cap, self.resolution_demandee)  # celle de la caméra
        self.calibration_file = calibration_file

        self.blink_threshold = blink_threshold
        self.annotate = annotate
        self.head_phase = head_phase
        self.plisser = int(plisser)    # cibles de calibration où l'on plisse les yeux (0 = aucune)
        self.iris_ellipse = bool(iris_ellipse)   # centre d'iris au sous-pixel (réglable à chaud)
        self.iris_details = None                 # dernier détail de l'ajustement (diagnostic)
        self.sortie = SortieRegard(min_cutoff, beta, ONE_EURO_D_CUTOFF)  # tampon d'une image, rejets, One Euro
        self.filters = self.sortie.filters   # réglables à chaud (main.appliquer_au_tracker)
        self.raw_hist = deque(maxlen=20)
        self.offset = np.zeros(2)
        self.gaze = np.array([0.5, 0.5])
        self.cam = None
        self.head, self.model, self.cal = None, None, None
        self.head_pose = None
        self.qualite, self._qualite = None, Qualite()
        self.status = "NON CALIBRE - appuie sur C"
        self.blink_until, self.last_ts, self.fps, self.last_frame = 0.0, -1, 0.0, None
        self._blink_prec = None
        self.paupieres = None    # (gauche, droite) : fermeture de chaque paupière, voir scores_paupieres
        self.last_valid = None
        self.t_capture = None
        self.message_calibration, self.calibration_a_refaire = None, False
        self.erreur_calibration, self.distance_calibration = None, None
        self.taille_ecran, self.largeur_ecran_cm = None, None
        self.frame, self.frame_id, self.now, self.usable = None, 0, time.monotonic(), False
        self.alive = True
        self.start_time = time.monotonic()
        self._cmds = queue.Queue()
        self._thread, self._stop = None, threading.Event()

        # recalibration continue (points ajoutés après la calibration, ex. à chaque clic)
        self.recal_weight, self.recal_decay = recal_weight, recal_decay
        self.recal_window_s = recal_window_s
        self.base_model = None                             # modèle issu de la calibration (C)
        self.recal_delta = np.zeros(len(RECAL_PARAMS))     # correction apprise sur les points ajoutés
        self.recal_points = deque(maxlen=max(1, int(recal_max_points)))  # (mesures, cible brute, poids)
        self._recent = deque(maxlen=300)                   # (instant de capture, mesure, bv) des images sorties

    # --- cycle de vie ---
    def start(self):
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
        last = self.last_valid
        return last is not None and time.monotonic() - last <= max_age

    @property
    def calibration_hint(self):
        cal = self.cal
        if cal is None:
            return None
        if cal.kind == "head":
            return "Garde les yeux sur le point et bouge doucement la tête"
        if cal.plisser_actuel:
            return "Fixe le point, tête immobile, et plisse légèrement les yeux"
        return "Fixe le point, tête immobile"

    # --- boucle ---
    def step(self):
        while not self._cmds.empty():
            self._cmds.get_nowait()()

        success, image = self.cap.read()
        if not success:
            return False

        image = cv2.flip(image, 1)
        h, w = image.shape[:2]
        if self.cam is None or (self.cam.w, self.cam.h) != (w, h):
            self.cam = Camera(w, h, self.cam.f * w / self.cam.w if self.cam is not None else None)
            if self.head is not None:
                self.head.cam = self.cam
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        now = time.monotonic()
        ts = int((now - self.start_time) * 1000)
        if ts <= self.last_ts:
            ts = self.last_ts + 1
        self.last_ts = ts
        if self.last_frame is not None:
            self.fps = 0.9 * self.fps + 0.1 / max(now - self.last_frame, 1e-3)
        self.last_frame = now

        result = self.landmarker.detect_for_video(mp_image, ts)
        self.paupieres = scores_paupieres(result)

        feats, blink, lmk, obs = None, 0.0, None, None
        lum = luminosite(image, result.face_landmarks[0] if result.face_landmarks else None)  # avant annotation
        if result.face_landmarks:
            details = {} if self.iris_ellipse else None
            out = extract_features(result, w, h, image, details) if self.iris_ellipse else extract_features(result, w, h)
            self.iris_details = details
            if out is not None:
                feats, blink = out
                lmk = landmarks_array(result.face_landmarks[0], w, h)
                if details:   # centres d'iris affinés : ils remplacent ceux de MediaPipe dans le modèle 3D
                    for idx, c in zip((IRIS_A, IRIS_B), details["iris"]):
                        if c is not None:
                            lmk[idx, :2] = c
                if self.head is not None:
                    try:
                        obs = self.head.observe(lmk)
                    except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
                        obs = None
                if obs is not None:
                    obs["ap"] = float(feats[4])   # ouverture des yeux, covariable de φ
        self.head_pose = None
        if obs is not None:
            yaw, pitch, roll = euler_deg(obs["R"])
            self.head_pose = (yaw, pitch, roll, float(obs["O"][2]))
            if max(abs(yaw), abs(pitch)) > MAX_HEAD_ANGLE_DEG:
                obs = None

        if self.annotate:
            if feats is not None:
                lines = [f"FPS {self.fps:.0f} | lum {lum:.0f}", f"blink {blink:.2f} (seuil {self.blink_threshold})"]
                if self.head_pose is not None:
                    yaw, pitch, roll, dist = self.head_pose
                    lines.append(f"tete yaw {yaw:+.0f} pitch {pitch:+.0f} roll {roll:+.0f} {dist:.0f}cm")
                if obs is not None:
                    th, ph = np.degrees(obs["ang"])
                    lines.append(f"oeil/tete theta {th:+.1f} phi {ph:+.1f}")
                else:
                    lines.append(f"fx {feats[0]:+.3f} fy {feats[1]:+.3f} bv {feats[2]:+.2f}")
                draw_camera_overlay(image, result.face_landmarks[0], w, h, lines)
            else:
                cv2.putText(image, "Pas de visage", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        is_blink = feats is not None and debut_clignement(blink, self._blink_prec, self.blink_threshold)
        if feats is not None and blink > self.blink_threshold:
            self.blink_until = now + BLINK_HOLD_S
        self._blink_prec = blink if feats is not None else None
        usable = feats is not None and not is_blink and now >= self.blink_until

        if self.cal is not None:
            self.cal.update(now, (lmk, float(feats[2]), float(feats[4])) if usable else None)
            if self.cal.done:
                self._finish_calibration()
        else:
            brut, donnee = None, None
            if usable and (self.model is None or obs is not None):
                if self.model is not None:
                    raw = self.model.predict(stack_obs([obs], [feats[2]]))[0]
                    donnee = (obs, float(feats[2]))   # pour la recalibration au clic
                else:
                    raw = fallback_gaze(feats)
                brut = raw + self.offset
            # une image de retard : l'image précédente sort maintenant (ou est jetée)
            sortie = self.sortie.update(now, brut, is_blink, donnee)
            usable = sortie is not None
            if usable:
                t_cap, brut, self.gaze, donnee = sortie
                if donnee is not None:
                    self._recent.append((t_cap, *donnee))
                self.raw_hist.append(brut - self.offset)
                self.t_capture, self.last_valid = t_cap, now

        angles = self.head_pose[:2] if self.head_pose is not None else (
            None if feats is None else (feats[5], feats[6]))  # avant calibration : pose donnée par MediaPipe
        mesure = diagnostic(feats is not None, lum, angles, (MAX_HEAD_ANGLE_DEG, MAX_HEAD_ANGLE_DEG),
                            instabilite(self.raw_hist) if self.model is not None else None)
        self.qualite = self._qualite.update(mesure, now)
        self.frame, self.now, self.usable = image, now, usable
        self.frame_id += 1
        return True

    def _finish_calibration(self):
        t0 = time.monotonic()
        try:
            fitted = self.cal.fit(self.cam)
        except (np.linalg.LinAlgError, ValueError) as e:
            print(f"Calibration : erreur d'ajustement ({e})")
            fitted = None
        self.calibration_a_refaire = True
        if fitted is None:
            self.status = "Calibration echouee (trop peu de points) - recommence avec C"
            self.message_calibration = "Calibration échouée (visage perdu, clignements ?).\nRecommence avec C."
            print(self.status)
        else:
            self.head, self.model, train, cv, head_err, bouge = fitted
            self.base_model = self.model
            self._clear_recal()
            self.offset = np.zeros(2)
            self.raw_hist.clear()
            dist = bouge["distance"]
            self.erreur_calibration, self.distance_calibration = cv, dist

            def txt(e):
                return texte_erreur(e, self.taille_ecran, self.largeur_ecran_cm, dist)
            erreur = txt(cv)
            self.status = f"CALIBRE 3D - erreur validee: {erreur} (train {txt(train)})"
            if head_err is not None:
                self.status += f" | tete en mouvement: {txt(head_err)}"
            defauts = defauts_mouvement(bouge["fix"], bouge["head"])
            if getattr(self.cal, "plisse", None) and "ouverture" in bouge:
                defauts += defauts_ouverture(bouge["ouverture"][1])
            for nom, sd in (("fixe", bouge["fix"]), ("en mouvement", bouge["head"])):
                if sd is not None:
                    self.status += f" | tete {nom}: yaw {sd[0]:.1f} pitch {sd[1]:.1f} deg dist {sd[2]:.1f} cm"
            if defauts:
                self.status += " | ATTENTION : " + " ; ".join(defauts) + " - recommence (C)"
            p = self.model.p
            print(self.status + f" | cibles ignorees: {self.cal.skipped} | ajustement "
                  f"{time.monotonic() - t0:.1f}s | gain oeil x {1 + p[P_TH + 1]:.2f} y {1 + p[P_PH + 2]:.2f} "
                  f"| focale x{math.exp(p[P_KF]):.2f} | inclinaison ecran {math.degrees(p[P_TILT]):+.0f} deg")
            self.message_calibration, self.calibration_a_refaire = message_fin_calibration(
                erreur, cv, defauts, "Recommence (C) : tête immobile sur les premiers points, "
                                     "puis bouge-la doucement sur les derniers. Plisse les yeux quand la consigne le demande.")
            if self.calibration_file is not None:
                self._save_now(self.calibration_file)
        self._reset_filters()
        self.last_valid = None
        self.cal = None

    def _reset_filters(self):
        """Repart de zéro : filtre One Euro et image en attente (après calibration, recentrage...)."""
        self.sortie.reset()
        self.t_capture = None

    def _clear_recal(self):
        self.recal_points.clear()
        self._recent.clear()
        self.recal_delta = np.zeros(len(RECAL_PARAMS))
        if self.base_model is not None:
            self.model = self.base_model

    # --- recalibration continue ---
    def _refit_recal(self):
        """Corrige le modèle de calibration à partir des points ajoutés (ex. clics).

        La calibration (C) reste l'ancre : seuls 4 paramètres bougent (offset et gain des angles
        œil/tête, donc une correction qui reste valable quand la tête bouge), avec un a priori qui
        les ramène vers 0. Chaque point pèse poids × recal_weight × recal_decay^âge (âge 0 = le plus
        récent : moyenne exponentielle sur les clics ; poids : voir add_calibration_point), et la
        fenêtre glissante garde recal_max_points points.
        """
        if self.base_model is None or not self.recal_points:
            return
        points = list(self.recal_points)
        obs = {k: np.concatenate([o[k] for o, _, _ in points]) for k in points[0][0]}
        targets = np.vstack([np.tile(t, (len(o["ang"]), 1)) for o, t, _ in points])
        sw = np.sqrt(np.concatenate([
            np.full(len(o["ang"]), poids * self.recal_weight * self.recal_decay ** (len(points) - 1 - i) / len(o["ang"]))
            for i, (o, _, poids) in enumerate(points)]))
        p_base, p_ref = self.base_model.p, self.base_model.ap_ref

        def residuals(d):
            p = p_base.copy()
            p[RECAL_PARAMS] += d
            r = ((GeoGazeModel.predict_with(p, obs, p_ref) - targets) / FIT_SIGMA).ravel()
            r = np.sign(r) * np.sqrt(2.0 * (np.sqrt(1.0 + r * r) - 1.0))
            return np.concatenate([r * np.repeat(sw, 2), d / RECAL_SIGMA])

        try:
            self.recal_delta = levenberg_marquardt(residuals, self.recal_delta.copy(), iters=15)
        except (np.linalg.LinAlgError, ValueError) as e:
            print(f"Recalibration : erreur d'ajustement ({e})")
            return
        p = p_base.copy()
        p[RECAL_PARAMS] += self.recal_delta
        self.model = GeoGazeModel(p, p_ref)

    # --- commandes (thread-safe : exécutées par le thread du tracker) ---
    def start_calibration(self):
        def cmd():
            self.cal = Calibration3D(head_phase=self.head_phase, plisser=self.plisser)
            self.message_calibration, self.calibration_a_refaire = None, False
            print("Calibration : suis chaque point des yeux, tête naturelle et immobile.")
        self._cmds.put(cmd)

    def cancel_calibration(self):
        def cmd():
            self.cal = None
            self.status = "Calibration annulee"
            self.message_calibration, self.calibration_a_refaire = "Calibration annulée", False
        self._cmds.put(cmd)

    def recenter(self):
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
        du tracker (quelques ms)."""
        t = time.monotonic() if t is None else t
        target = np.asarray(target, dtype=float)
        if poids <= 0:
            return

        def cmd():
            if self.base_model is None or self.cal is not None:
                return
            recent = [(o, bv) for ts, o, bv in self._recent if t - self.recal_window_s <= ts <= t]
            if len(recent) < 3:
                return
            obs = stack_obs([o for o, _ in recent], [bv for _, bv in recent])
            # le modèle prédit le regard avant le décalage de recentrage : on retire ce décalage
            self.recal_points.append((obs, target - self.offset, float(poids)))
            self._refit_recal()
        self._cmds.put(cmd)

    def reset(self):
        """Oublie la calibration, y compris le fichier sauvegardé (sinon elle reviendrait au lancement)."""
        def cmd():
            self.base_model = None
            self._clear_recal()
            self.head, self.model, self.cal, self.offset = None, None, None, np.zeros(2)
            self.raw_hist.clear()
            self.status = "NON CALIBRE - appuie sur C"
            self._reset_filters()
            supprimer_calibration(self.calibration_file)
        self._cmds.put(cmd)

    def _save_now(self, path):
        try:
            ecrire_calibration(path, "v2", self.cam_index, self.resolution, pts=self.head.pts,
                               eyes=self.head.eyes, f_ratio=self.cam.f / self.cam.w, params=self.base_model.p, ap_ref=self.base_model.ap_ref)
            print(f"Calibration sauvegardee dans {path}")
        except OSError as e:
            print(f"[CALIBRATION] sauvegarde impossible : {e}")

    def save_calibration(self, path):
        """Sauvegarde le modèle de tête + regard (fichier .npz). Utile entre deux lancements."""
        def cmd():
            if self.model is None:
                print("Rien a sauvegarder : pas de calibration.")
                return
            self._save_now(path)
        self._cmds.put(cmd)

    def load_calibration(self, path):
        """Relit une calibration sauvegardée. Le fichier est lu et vérifié tout de suite (lève
        ErreurCalibration s'il est inutilisable) ; le modèle est installé par le thread du tracker
        (immédiatement si le thread n'est pas encore lancé)."""
        d = lire_calibration(path, "v2", self.cam_index, self.resolution)
        if any(k not in d for k in ("pts", "eyes", "params", "f_ratio")):
            raise ErreurCalibration("Calibration incomplète : ignorée")
        if "ap_ref" not in d or d["ap_ref"].shape != ():   # calibration d'avant l'ouverture des yeux
            raise ErreurCalibration("Calibration d'une autre version : ignorée")
        if (d["pts"].shape != (len(RIGID_IDX), 3) or d["eyes"].shape != (2, 3)
                or d["params"].shape != (N_PARAMS,) or d["f_ratio"].shape != ()):
            raise ErreurCalibration("Calibration d'une autre version : ignorée")

        def cmd():
            if self.cam is None:  # pas encore d'image : résolution demandée
                self.cam = Camera(int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                  int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            self.cam.f = float(d["f_ratio"]) * self.cam.w
            self.head = HeadModel(d["pts"], d["eyes"], self.cam)
            self.model = self.base_model = GeoGazeModel(d["params"], float(d["ap_ref"]))
            self.cal = None
            self._clear_recal()
            self.offset = np.zeros(2)
            self.raw_hist.clear()
            self._reset_filters()
            self.status = "CALIBRE 3D (chargee)"
            print(f"Calibration chargee depuis {path}")
        if self._thread is None:
            cmd()
        else:
            self._cmds.put(cmd)

    def calibration_state(self):
        """(cible (x, y) normalisée, progression 0..1, en collecte ?, index, total) ou None."""
        cal = self.cal
        if cal is None:
            return None
        t = cal.phase_time(time.monotonic())
        settle, collect = cal.durations()
        frac = min(t / (settle + collect), 1.0)
        return cal.target, frac, t >= settle, min(cal.idx + 1, len(cal.steps)), len(cal.steps)
