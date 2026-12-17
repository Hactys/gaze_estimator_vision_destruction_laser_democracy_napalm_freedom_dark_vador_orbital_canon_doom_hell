"""Vignettes d'yeux synthétiques, au format de vignettes.py, pour tester hors ligne les sources
d'apparence (banc/yeux.py, apparence.py) sans caméra.

Modèle volontairement simple : globe vu de face, iris et pupille sombres déplacés par les angles
œil/tête (θ, φ), sclère claire, paupières paraboliques passant par les coins. La paupière supérieure
suit en partie le regard vertical (comme chez l'humain) et peut aussi s'abaisser indépendamment du
regard (`relachement`) : c'est le défaut soupçonné de fausser `ap` et `fl`. Un reflet fixe de la
source lumineuse, du flou et du bruit complètent l'image. Rien n'est réaliste au sens d'UnityEyes :
il s'agit de vérifier que la chaîne apprend ce qui est appris, pas de mesurer une précision réelle."""
import cv2
import numpy as np

from ..vignettes import CENTRE_Y, COINS_X, TAILLE

RAYON_GLOBE = 0.38     # rayon du globe projeté, en largeurs d'œil (1,15 cm pour ~3 cm entre les coins)
RAYON_IRIS = 0.2       # en largeurs d'œil
OUVERTURE_HAUT = 0.30  # hauteur de la paupière supérieure au-dessus des coins, regard droit devant
OUVERTURE_BAS = 0.16
SUIVI_PAUPIERE = 0.25  # la paupière supérieure descend de SUIVI_PAUPIERE · φ (largeurs d'œil par rad)


def rendre(theta, phi, relachement=0.0, lum=1.0, bruit=4.0, rng=None, taille=TAILLE):
    """Une vignette (h, w) uint8 d'un œil regardant (θ, φ) radians (φ > 0 : vers le bas)."""
    rng = np.random.default_rng() if rng is None else rng
    h, w = taille
    largeur = (COINS_X[1] - COINS_X[0]) * w
    xc, yc = (COINS_X[0] + COINS_X[1]) / 2 * w, CENTRE_Y * h
    yy, xx = np.mgrid[0:h, 0:w].astype(float) + 0.5
    u = (xx - xc) / (largeur / 2)                                  # -1 et 1 aux coins
    forme = np.clip(1 - u * u, 0, None)
    haut = yc - largeur * (OUVERTURE_HAUT - SUIVI_PAUPIERE * phi - relachement) * forme
    bas = yc + largeur * (OUVERTURE_BAS + 0.05 * phi) * forme
    dans_oeil = (yy > haut) & (yy < bas) & (np.abs(u) < 1)

    img = np.full((h, w), 165.0)
    img[dans_oeil] = 225.0
    ix = xc + RAYON_GLOBE * largeur * np.sin(theta) * np.cos(phi)
    iy = yc + RAYON_GLOBE * largeur * np.sin(phi)
    r = np.hypot(xx - ix, yy - iy)
    ri = RAYON_IRIS * largeur
    iris = dans_oeil & (r < ri)
    img[iris] = 95.0 - 15.0 * (r[iris] / ri)
    img[dans_oeil & (r < 0.4 * ri)] = 30.0
    reflet = dans_oeil & (np.hypot(xx - (xc + 0.05 * largeur), yy - (yc - 0.06 * largeur)) < 1.2)
    img[reflet] = 255.0
    # ombre douce de la paupière supérieure
    img -= 25.0 * np.exp(-np.clip(yy - haut, 0, None) / 2.0) * dans_oeil
    img = cv2.GaussianBlur(img, (3, 3), 0.8)
    img = img * lum + rng.normal(0, bruit, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def rendre_yeux(theta, phi, relachement=0.0, lum=1.0, bruit=4.0, rng=None, taille=TAILLE):
    """(2, h, w) : les deux yeux. Le second est en miroir, comme dans vignettes_yeux : son iris se
    déplace horizontalement en sens inverse."""
    rng = np.random.default_rng() if rng is None else rng
    return np.stack([rendre(theta, phi, relachement, lum, bruit, rng, taille),
                     rendre(-theta, phi, relachement, lum, bruit, rng, taille)])
