"""Vignettes des yeux : petites images normalisées de chaque œil, pour une source de regard fondée sur
l'apparence (branche v2.c, CNN ou régression sur les pixels).

Chaque œil est ramené par une similitude (rotation, échelle, translation) dans un cadre fixe : ses
deux coins sur une même ligne horizontale, à COINS_X de la largeur, la paupière en haut. L'œil B est
retourné en miroir pour ressembler à l'œil A : un seul modèle sert pour les deux. Le roulis de la
tête et la distance sont donc compensés ; le lacet et le tangage restent visibles.

Coût : deux warpAffine vers 36 × 60 px, quelques dizaines de microsecondes par image."""
import cv2
import numpy as np

from .utils import EYE_A, EYE_B

TAILLE = (36, 60)        # (hauteur, largeur) d'une vignette, comme MPIIGaze / UnityEyes
COINS_X = (0.2, 0.8)     # abscisses des coins externe et interne, en fraction de la largeur
CENTRE_Y = 0.5           # ordonnée du milieu des coins, en fraction de la hauteur


def transformation(lmk, eye, taille=TAILLE):
    """Matrice 2 × 3 (image -> vignette) d'un œil, ou None si les coins sont confondus."""
    h, w = taille
    a, b = np.asarray(lmk[eye["outer"], :2], dtype=float), np.asarray(lmk[eye["inner"], :2], dtype=float)
    d = b - a
    largeur = float(np.hypot(*d))
    if largeur < 1e-6:
        return None
    u = d / largeur                       # coin externe -> coin interne
    v = np.array([-u[1], u[0]])
    if v[1] < 0:                          # v vers le bas de l'image : la paupière reste en haut
        v = -v
    s = (COINS_X[1] - COINS_X[0]) * w / largeur
    c = (a + b) / 2
    x0 = (COINS_X[0] + COINS_X[1]) / 2 * w
    y0 = CENTRE_Y * h
    return np.array([[s * u[0], s * u[1], x0 - s * (c @ u)],
                     [s * v[0], s * v[1], y0 - s * (c @ v)]])


def vignette(image, lmk, eye, taille=TAILLE):
    """Vignette d'un œil en niveaux de gris (uint8, taille), ou None."""
    m = transformation(lmk, eye, taille)
    if m is None:
        return None
    out = cv2.warpAffine(image, m, (taille[1], taille[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if out.ndim == 3:
        out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    return out


def vignettes_yeux(image, lmk, taille=TAILLE):
    """(2, h, w) uint8 : œil A puis œil B (en miroir, même orientation que A), ou None.

    image : BGR ou gris, celle d'où viennent les landmarks ; lmk : (478, 3) en pixels."""
    va, vb = vignette(image, lmk, EYE_A, taille), vignette(image, lmk, EYE_B, taille)
    if va is None or vb is None:
        return None
    return np.stack([va, vb])
