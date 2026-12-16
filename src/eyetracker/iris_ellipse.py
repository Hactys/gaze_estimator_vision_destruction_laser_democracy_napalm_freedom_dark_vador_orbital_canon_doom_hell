"""Centre de l'iris au sous-pixel par ajustement d'une ellipse sur le limbe (bord iris / sclère).

MediaPipe sert seulement à localiser l'œil. Ce module reprend ensuite l'image en pleine résolution :

1. `recadrer_oeil` découpe un petit carré autour de l'iris et le rééchantillonne (cubique) ;
2. `points_limbe` lance des rayons depuis le centre approximatif et garde, sur chacun, la position du
   plus fort gradient « sombre vers clair » (le limbe). Seuls les secteurs LATÉRAUX sont utilisés :
   les paupières cachent le haut et le bas de l'iris, et leur bord (sombre aussi) ferait dépendre la
   mesure verticale de l'ouverture de l'œil. Les secteurs situés à moins de `secteur_vertical_deg`
   de l'axe vertical sont donc masqués ;
3. `ajuster_cercle_ransac` ajuste un cercle par RANSAC (graine fixe, vectorisé) ; une ellipse n'est
   gardée que si elle améliore nettement l'écart sur les mêmes inliers (`ajuster_ellipse`, RANSAC
   d'ellipses, reste disponible hors temps réel) ;
4. `normale_iris` déduit de l'ellipse la normale 3D du disque de l'iris.

Tout est en numpy / cv2, sans MediaPipe ni caméra : `affiner_iris` enchaîne les étapes sur une image
et renvoie `None` quand la confiance est trop faible (l'appelant garde alors le landmark MediaPipe).

Conventions : coordonnées image en pixels, centre d'un pixel = coordonnée entière (comme cv2), x vers
la droite, y vers le bas ; angles en radians, `angle` = orientation du grand axe dans le repère image.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

GRAINE = 12345                 # graine par défaut du RANSAC (résultats reproductibles)
TAILLE_PATCH = 96              # côté (px) du recadrage rééchantillonné
FACTEUR_RECADRAGE = 2.2        # demi-côté du recadrage, en rayons d'iris estimés
SECTEUR_VERTICAL_DEG = 55.0    # demi-angle masqué autour de l'axe vertical (haut et bas)
N_RAYONS = 36                  # rayons par côté (gauche, droite)
RAYON_MIN, RAYON_MAX = 0.6, 1.5  # fenêtre de recherche du limbe, en rayons estimés
GRADIENT_MIN = 0.04            # contraste minimal du limbe (fraction de la dynamique de l'image)
RATIO_MIN = 0.55               # b / a minimal d'une ellipse plausible (iris incliné d'au plus ~57°)
ECHELLE_MIN, ECHELLE_MAX = 0.55, 1.6   # axes plausibles, relativement au rayon estimé
SEUIL_INLIER = 0.06            # distance max d'un inlier, en fractions du rayon estimé
ITERATIONS = 120               # RANSAC d'ellipses (ajuster_ellipse, hors temps réel)
ITERATIONS_CERCLE = 200        # RANSAC de cercles (ajuster_cercle_ransac, vectorisé)
CONFIANCE_MIN = 0.5


@dataclass
class Ellipse:
    """Ellipse ajustée sur le limbe (coordonnées de l'image d'origine)."""
    centre: tuple      # (x, y) sous-pixel
    axes: tuple        # (a, b) demi-axes en pixels, a >= b
    angle: float       # orientation du grand axe (rad)
    n_inliers: int
    n_points: int
    confiance: float   # 0 à 1
    rms: float         # écart quadratique moyen des inliers (px)


# --- (a) recadrage -----------------------------------------------------------------------------
def rayon_iris(contour, centre):
    """Rayon estimé de l'iris (px) : distance moyenne du centre aux points de contour (N, 2)."""
    c = np.asarray(contour, dtype=float).reshape(-1, 2)
    return float(np.mean(np.linalg.norm(c - np.asarray(centre, dtype=float), axis=1)))


def recadrer_oeil(image, centre, rayon, taille=TAILLE_PATCH, facteur=FACTEUR_RECADRAGE):
    """Découpe un carré centré sur `centre` (x, y), de demi-côté `facteur * rayon`, rééchantillonné
    à `taille` x `taille` pixels. L'image peut être en couleur (convertie en gris).

    Retourne (patch float32 de 0 à 1, échelle s) : un point de l'image (x, y) se trouve dans le patch
    en ((x, y) - centre) * s + taille / 2, et inversement."""
    img = np.asarray(image)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img.astype(np.float32) / (255.0 if img.dtype == np.uint8 else 1.0)
    demi = max(float(facteur) * float(rayon), 4.0)
    s = taille / (2.0 * demi)
    cx, cy = float(centre[0]), float(centre[1])
    mat = np.array([[s, 0.0, taille / 2.0 - s * cx], [0.0, s, taille / 2.0 - s * cy]])
    patch = cv2.warpAffine(img, mat, (taille, taille), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return patch, s


def patch_vers_image(pt, centre, s, taille=TAILLE_PATCH):
    """Convertit un (ou des) point(s) du patch vers l'image d'origine."""
    return (np.asarray(pt, dtype=float) - taille / 2.0) / s + np.asarray(centre, dtype=float)


# --- (b) points du limbe -----------------------------------------------------------------------
def angles_lateraux(n=N_RAYONS, secteur_vertical_deg=SECTEUR_VERTICAL_DEG):
    """Angles (rad, mesurés depuis l'axe x, y vers le bas) des rayons à droite puis à gauche.
    Les secteurs à moins de `secteur_vertical_deg` de la verticale sont exclus."""
    demi = math.radians(90.0 - float(secteur_vertical_deg))   # ouverture de chaque secteur latéral
    if demi <= 0:
        return np.empty(0)
    droite = np.linspace(-demi, demi, n)
    return np.concatenate([droite, droite + math.pi])


def points_limbe(patch, centre=None, rayon=None, secteur_vertical_deg=SECTEUR_VERTICAL_DEG,
                 n_rayons=N_RAYONS, gradient_min=GRADIENT_MIN):
    """Points du limbe dans le patch, par gradient radial sur les secteurs latéraux.

    `centre` (px du patch, défaut : milieu) et `rayon` (px du patch) : estimation de départ.
    Retourne (points (N, 2), angles (N,), forces (N,)) ; N peut être nul."""
    t = patch.shape[0]
    c = np.array([t / 2.0, t / 2.0] if centre is None else centre, dtype=float)
    r0 = (t / (2.0 * FACTEUR_RECADRAGE)) if rayon is None else float(rayon)
    angles = angles_lateraux(n_rayons, secteur_vertical_deg)
    if len(angles) == 0:
        return np.empty((0, 2)), np.empty(0), np.empty(0)
    rs = np.arange(RAYON_MIN * r0, RAYON_MAX * r0, 0.25)
    if len(rs) < 5:
        return np.empty((0, 2)), np.empty(0), np.empty(0)
    cs, sn = np.cos(angles), np.sin(angles)
    xs = (c[0] + rs[None, :] * cs[:, None]).astype(np.float32)
    ys = (c[1] + rs[None, :] * sn[:, None]).astype(np.float32)
    prof = cv2.remap(patch.astype(np.float32), xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    prof = cv2.GaussianBlur(prof, (0, 0), sigmaX=0.07 * r0 / 0.25, sigmaY=0.01)   # lissage le long du rayon (~0,5 px de l image)
    prof = prof.astype(float)
    dyn = max(float(np.ptp(patch)), 1e-6)
    grad = np.gradient(prof, rs, axis=1) * r0 / dyn                       # par rayon d'iris, relatif
    pts, ang, force = [], [], []
    for i in range(len(angles)):
        k = int(np.argmax(grad[i]))
        g = grad[i, k]
        if g < gradient_min * 8.0 or k == 0 or k == len(rs) - 1:          # pas de limbe net (ou au bord)
            continue
        y0, y1, y2 = grad[i, k - 1], grad[i, k], grad[i, k + 1]
        den = y0 - 2 * y1 + y2
        delta = 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0       # sommet de la parabole
        r = rs[k] + float(np.clip(delta, -1, 1)) * 0.25
        pts.append((c[0] + r * cs[i], c[1] + r * sn[i]))
        ang.append(angles[i])
        force.append(g)
    if not pts:
        return np.empty((0, 2)), np.empty(0), np.empty(0)
    return np.array(pts), np.array(ang), np.array(force)


# --- (c) ellipse robuste -----------------------------------------------------------------------
def _conique_vers_ellipse(p):
    """Paramètres de conique (A, B, C, D, E, F) -> (cx, cy, a, b, angle) ou None si ce n'est pas une ellipse."""
    a, b, c, d, e, f = (float(v) for v in p)
    if b * b - 4 * a * c >= -1e-18:
        return None
    q = np.array([[a, b / 2], [b / 2, c]])
    try:
        centre = np.linalg.solve(2 * q, -np.array([d, e]))
    except np.linalg.LinAlgError:
        return None
    f0 = f + 0.5 * (d * centre[0] + e * centre[1])        # valeur de la conique au centre
    val, vec = np.linalg.eigh(q)
    if abs(f0) < 1e-18 or np.any(-f0 / val <= 0):
        return None
    r = np.sqrt(-f0 / val)                                 # demi-axes selon les vecteurs propres
    k = int(np.argmax(r))
    angle = math.atan2(vec[1, k], vec[0, k])
    angle = (angle + math.pi / 2) % math.pi - math.pi / 2
    return float(centre[0]), float(centre[1]), float(r[k]), float(r[1 - k]), angle


def ajuster_conique(pts):
    """Moindres carrés directs (Fitzgibbon / Halir-Flusser) : (cx, cy, a, b, angle) ou None. Au moins 5 points."""
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 5:
        return None
    m = pts.mean(axis=0)
    s = max(float(np.std(pts - m)), 1e-9)
    x, y = (pts[:, 0] - m[0]) / s, (pts[:, 1] - m[1]) / s
    d1 = np.column_stack([x * x, x * y, y * y])
    d2 = np.column_stack([x, y, np.ones_like(x)])
    s1, s2, s3 = d1.T @ d1, d1.T @ d2, d2.T @ d2
    try:
        t = -np.linalg.solve(s3, s2.T)
        mm = s1 + s2 @ t
        mm = np.vstack([mm[2] / 2, -mm[1], mm[0] / 2])         # inverse de la contrainte 4AC - B² = 1
        val, vec = np.linalg.eig(mm)
        vec = np.real(vec)
        cond = 4 * vec[0] * vec[2] - vec[1] ** 2
        ok = np.where(cond > 0)[0]
        if len(ok) == 0:
            return None
        a1 = vec[:, ok[0]]
        a2 = t @ a1
    except np.linalg.LinAlgError:
        return None
    r = _conique_vers_ellipse(np.concatenate([a1, a2]))
    if r is None or not np.all(np.isfinite(r)):
        return None
    cx, cy, a, b, ang = r
    return cx * s + m[0], cy * s + m[1], a * s, b * s, ang


def distance_ellipse(pts, ell):
    """Distance approchée (px) des points à l'ellipse (cx, cy, a, b, angle)."""
    cx, cy, a, b, ang = ell
    d = np.asarray(pts, dtype=float) - [cx, cy]
    c, s = math.cos(ang), math.sin(ang)
    u = d[:, 0] * c + d[:, 1] * s
    v = -d[:, 0] * s + d[:, 1] * c
    rho = np.sqrt((u / a) ** 2 + (v / b) ** 2)
    return np.abs(np.hypot(u, v) * (1.0 - 1.0 / np.maximum(rho, 1e-9)))


def _plausible(ell, r0):
    cx, cy, a, b, _ = ell
    return (ECHELLE_MIN * r0 <= b and a <= ECHELLE_MAX * r0 and b / a >= RATIO_MIN)


def ajuster_cercle(pts):
    """Cercle par moindres carrés algébriques (Kåsa) : (cx, cy, r) ou None."""
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 3:
        return None
    m = pts.mean(axis=0)
    x, y = pts[:, 0] - m[0], pts[:, 1] - m[1]
    mat = np.column_stack([2 * x, 2 * y, np.ones_like(x)])
    sol, *_ = np.linalg.lstsq(mat, x * x + y * y, rcond=None)
    r2 = sol[2] + sol[0] ** 2 + sol[1] ** 2
    if r2 <= 0 or not np.all(np.isfinite(sol)):
        return None
    return float(sol[0] + m[0]), float(sol[1] + m[1]), math.sqrt(r2)


def ajuster_cercle_ransac(pts, rayon, seuil=None, iterations=ITERATIONS_CERCLE, graine=GRAINE, centre_max=None):
    """Cercle robuste par RANSAC sur des triplets de points, vectorisé (toutes les hypothèses d'un coup).

    Les arcs latéraux seuls fixent bien un cercle (3 paramètres) mais mal une ellipse (5) : c'est donc
    l'ajustement principal. `rayon` borne le rayon (ECHELLE_MIN à ECHELLE_MAX fois), `seuil` est la
    distance d'un inlier (défaut SEUIL_INLIER * rayon), `centre_max` = (centre, distance max) rejette
    un cercle trop loin du départ. Score MSAC, puis deux réajustements (Kåsa) sur les inliers.
    Retourne (cx, cy, r, masque des inliers) ou None."""
    pts = np.asarray(pts, dtype=float)
    n = len(pts)
    if n < 3:
        return None
    seuil = SEUIL_INLIER * rayon if seuil is None else float(seuil)
    rng = np.random.default_rng(graine)
    idx = np.argsort(rng.random((int(iterations), n)), axis=1)[:, :3]   # triplets sans répétition
    a, b, c = pts[idx[:, 0]], pts[idx[:, 1]], pts[idx[:, 2]]
    d = 2 * (a[:, 0] * (b[:, 1] - c[:, 1]) + b[:, 0] * (c[:, 1] - a[:, 1]) + c[:, 0] * (a[:, 1] - b[:, 1]))
    ok = np.abs(d) > 1e-9
    d = np.where(ok, d, 1.0)
    na, nb, nc = (a ** 2).sum(1), (b ** 2).sum(1), (c ** 2).sum(1)
    ux = (na * (b[:, 1] - c[:, 1]) + nb * (c[:, 1] - a[:, 1]) + nc * (a[:, 1] - b[:, 1])) / d
    uy = (na * (c[:, 0] - b[:, 0]) + nb * (a[:, 0] - c[:, 0]) + nc * (b[:, 0] - a[:, 0])) / d
    r = np.hypot(a[:, 0] - ux, a[:, 1] - uy)
    ok &= (r >= ECHELLE_MIN * rayon) & (r <= ECHELLE_MAX * rayon)
    if centre_max is not None:
        ok &= np.hypot(ux - centre_max[0][0], uy - centre_max[0][1]) <= centre_max[1]
    if not ok.any():
        return None
    dist = np.abs(np.hypot(pts[None, :, 0] - ux[:, None], pts[None, :, 1] - uy[:, None]) - r[:, None])
    score = np.where(dist < seuil, 1.0 - (dist / seuil) ** 2, 0.0).sum(axis=1)
    score[~ok] = -1.0
    k = int(np.argmax(score))
    cer = (ux[k], uy[k], r[k])
    for _ in range(2):                    # affinage : on réajuste puis on recompte les inliers
        inl = np.abs(np.hypot(pts[:, 0] - cer[0], pts[:, 1] - cer[1]) - cer[2]) < seuil
        if inl.sum() < 3:
            return None
        cer = ajuster_cercle(pts[inl])
        if cer is None or not (ECHELLE_MIN * rayon <= cer[2] <= ECHELLE_MAX * rayon):
            return None
    inl = np.abs(np.hypot(pts[:, 0] - cer[0], pts[:, 1] - cer[1]) - cer[2]) < seuil
    return float(cer[0]), float(cer[1]), float(cer[2]), inl


def ajuster_ellipse(pts, rayon, seuil=None, iterations=ITERATIONS, graine=GRAINE, centre_max=None):
    """Ajustement d'ellipse par RANSAC. `rayon` : rayon d'iris attendu (px), qui borne les axes.

    `seuil` : distance d'un inlier (px), défaut `SEUIL_INLIER * rayon`. `centre_max` : si donné,
    (centre approximatif, distance max) pour rejeter une ellipse trop loin du départ.
    Retourne (cx, cy, a, b, angle, masque des inliers) ou None."""
    pts = np.asarray(pts, dtype=float)
    n = len(pts)
    if n < 6:
        return None
    seuil = SEUIL_INLIER * rayon if seuil is None else float(seuil)
    rng = np.random.default_rng(graine)
    meilleur, score = None, 0.0
    for _ in range(int(iterations)):
        idx = rng.choice(n, size=6 if n >= 6 else 5, replace=False)
        ell = ajuster_conique(pts[idx])
        if ell is None or not _plausible(ell, rayon):
            continue
        if centre_max is not None and np.hypot(ell[0] - centre_max[0][0], ell[1] - centre_max[0][1]) > centre_max[1]:
            continue
        dist = distance_ellipse(pts, ell)
        inl = dist < seuil
        sc = float(np.sum(1.0 - (dist[inl] / seuil) ** 2))                  # score MSAC
        if sc > score:
            meilleur, score = inl, sc
    if meilleur is None or meilleur.sum() < 6:
        return None
    ell = ajuster_conique(pts[meilleur])
    for _ in range(2):                    # affinage : on réajuste puis on recompte les inliers
        if ell is None or not _plausible(ell, rayon):
            return None
        meilleur = distance_ellipse(pts, ell) < seuil
        if meilleur.sum() < 6:
            return None
        ell = ajuster_conique(pts[meilleur])
    if ell is None or not _plausible(ell, rayon):
        return None
    meilleur = distance_ellipse(pts, ell) < seuil
    return (*ell, meilleur)


def _couverture(angles):
    """Fraction (0 à 1) du secteur latéral couverte par les angles, côté droit et côté gauche : on
    retient le plus faible des deux (un seul bord ne fixe pas bien le centre)."""
    if len(angles) == 0:
        return 0.0
    a = np.asarray(angles, dtype=float)
    droite = a[np.cos(a) > 0]
    gauche = a[np.cos(a) <= 0]
    def etendue(v, off):
        if len(v) < 3:
            return 0.0
        v = np.sort(((v - off + math.pi) % (2 * math.pi)) - math.pi)
        return float(v[-1] - v[0])
    return min(etendue(droite, 0.0), etendue(gauche, math.pi))


def affiner_iris(image, centre, rayon, graine=GRAINE, secteur_vertical_deg=SECTEUR_VERTICAL_DEG,
                 confiance_min=CONFIANCE_MIN, decalage_max=0.6, passes=2):
    """Ellipse du limbe de l'iris dans `image`, à partir d'une estimation (centre, rayon) en pixels.

    Une seconde passe recentre les rayons sur le centre trouvé (les secteurs latéraux sont alors
    symétriques autour du vrai centre). Retourne une `Ellipse` (coordonnées de l'image) ou None si la
    confiance est inférieure à `confiance_min` ou si le centre trouvé s'éloigne de plus de
    `decalage_max` rayons du départ."""
    depart = (float(centre[0]), float(centre[1]))
    ell = None
    for _ in range(max(1, int(passes))):
        # pas de seuil de confiance aux passes intermédiaires : partie d'un centre décalé, une passe a
        # des rayons dissymétriques (donc moins d'inliers), mais elle suffit à recentrer la suivante
        nouvelle = _passe(image, centre if ell is None else ell.centre, rayon if ell is None else float(ell.axes[0]),
                          graine, secteur_vertical_deg, 0.0, decalage_max)
        if nouvelle is None:
            break
        if math.hypot(nouvelle.centre[0] - depart[0], nouvelle.centre[1] - depart[1]) > decalage_max * rayon:
            return None
        ell = nouvelle
    return ell if ell is not None and ell.confiance >= confiance_min else None


def _passe(image, centre, rayon, graine, secteur_vertical_deg, confiance_min, decalage_max):
    """Une passe d'ajustement autour de `centre`."""
    if rayon is None or not np.isfinite(rayon) or rayon < 2.0:
        return None
    h, w = np.asarray(image).shape[:2]
    if not (0 <= centre[0] < w and 0 <= centre[1] < h):
        return None
    patch, s = recadrer_oeil(image, centre, rayon)
    pts, ang, force = points_limbe(patch, rayon=rayon * s, secteur_vertical_deg=secteur_vertical_deg)
    if len(pts) < 8:
        return None
    res = ajuster_cercle_ransac(pts, rayon * s, graine=graine,
                                centre_max=(np.array([TAILLE_PATCH / 2.0] * 2), decalage_max * rayon * s))
    if res is None:
        return None
    cx, cy, a, inl = res
    b, theta = a, 0.0
    n_in = int(inl.sum())
    rms = float(np.sqrt(np.mean(distance_ellipse(pts[inl], (cx, cy, a, a, 0.0)) ** 2)))
    # Ellipse (5 paramètres) ajustée sur les mêmes inliers, gardée seulement si elle améliore nettement
    # l'écart : les arcs latéraux contraignent mal le rapport des axes, couplé au centre vertical.
    ell = ajuster_conique(pts[inl]) if n_in >= 6 else None
    if ell is not None and _plausible(ell, rayon * s):
        rms_e = float(np.sqrt(np.mean(distance_ellipse(pts[inl], ell) ** 2)))
        if rms > 2.5 * rms_e + 0.02 * rayon * s:
            cx, cy, a, b, theta = ell
            rms = rms_e
    couv = _couverture(ang[inl]) / math.radians(2 * (90.0 - secteur_vertical_deg))
    confiance = float(np.clip((n_in / len(pts)) * min(1.0, couv) * math.exp(-rms / (0.1 * rayon * s)) *
                              min(1.0, n_in / 20.0), 0.0, 1.0))
    if confiance < confiance_min:
        return None
    centre_img = patch_vers_image((cx, cy), centre, s)
    return Ellipse(centre=(float(centre_img[0]), float(centre_img[1])), axes=(a / s, b / s), angle=float(theta),
                   n_inliers=n_in, n_points=len(pts), confiance=confiance, rms=rms / s)


# --- depuis les landmarks MediaPipe --------------------------------------------------------------
def affiner_oeil(image, lm, eye, w, h, graine=GRAINE, **kw):
    """Affine l'iris d'un œil à partir des landmarks MediaPipe.

    `lm` : landmarks du visage (attributs x, y normalisés), `eye` : dict avec les clés "iris" (indice
    du centre) et "contour" (4 indices du bord), comme utils.EYE_A / EYE_B ; `w`, `h` : taille de
    l'image. Retourne une `Ellipse` dont le centre est exprimé comme les landmarks (x * w, y * h :
    le pixel i couvre [i, i + 1], son centre est donc en i + 0,5) ou None (repli sur MediaPipe)."""
    c = np.array([lm[eye["iris"]].x * w, lm[eye["iris"]].y * h]) - 0.5      # convention cv2 : centre = entier
    contour = np.array([[lm[i].x * w, lm[i].y * h] for i in eye["contour"]]) - 0.5
    r = rayon_iris(contour, c)
    ell = affiner_iris(image, c, r, graine=graine, **kw)
    if ell is None:
        return None
    ell.centre = (ell.centre[0] + 0.5, ell.centre[1] + 0.5)
    return ell


# --- (d) normale 3D ----------------------------------------------------------------------------
def normale_iris(ell, reference=None):
    """Normale unitaire (nx, ny, nz) du disque de l'iris, repère caméra (x droite, y bas, z vers la
    caméra). Le rapport b / a donne l'inclinaison τ = acos(b / a), le petit axe donne son azimut.

    Le signe (l'iris regarde-t-il à droite ou à gauche ?) est ambigu avec une seule ellipse : on le
    choisit pour que la composante (nx, ny) ait le même sens que `reference` (vecteur image, par
    exemple le décalage de l'iris par rapport au centre de l'œil). Sans `reference`, nx >= 0."""
    a, b = ell.axes
    tau = math.acos(float(np.clip(b / a, 0.0, 1.0)))
    u = np.array([-math.sin(ell.angle), math.cos(ell.angle)])        # direction du petit axe
    if reference is not None:
        signe = 1.0 if float(np.dot(u, reference)) >= 0 else -1.0
    else:
        signe = 1.0 if u[0] >= 0 else -1.0
    return np.array([signe * math.sin(tau) * u[0], signe * math.sin(tau) * u[1], math.cos(tau)])
