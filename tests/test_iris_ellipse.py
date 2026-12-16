"""Tests de iris_ellipse sur des images synthétiques : disque sombre elliptique sur sclère claire."""
import math

import numpy as np
import pytest

from eyetracker import iris_ellipse as ie

LARGEUR, HAUTEUR = 160, 120


def oeil_synthetique(cx, cy, a=7.0, b=7.0, angle=0.0, lid_haut=None, lid_bas=None, bruit=0.0, graine=0,
                     iris=50, sclere=200, peau=120, flou=0.8):
    """Image grise uint8. Centre (cx, cy) en coordonnées pixel (centre de pixel = entier). Les paupières
    sont des demi-plans de peau (plus sombres que la sclère) au-dessus de `lid_haut` et sous `lid_bas`."""
    ss = 4                                                       # sur-échantillonnage pour l'anticrénelage
    ys, xs = np.mgrid[0:HAUTEUR * ss, 0:LARGEUR * ss]
    x, y = (xs + 0.5) / ss - 0.5, (ys + 0.5) / ss - 0.5          # coordonnées dans la convention cv2
    c, s = math.cos(angle), math.sin(angle)
    u, v = (x - cx) * c + (y - cy) * s, -(x - cx) * s + (y - cy) * c
    img = np.full(x.shape, float(sclere))
    img[(u / a) ** 2 + (v / b) ** 2 <= 1.0] = iris
    if lid_haut is not None:
        img[y < lid_haut] = peau
    if lid_bas is not None:
        img[y > lid_bas] = peau
    img = img.reshape(HAUTEUR, ss, LARGEUR, ss).mean(axis=(1, 3))
    import cv2
    img = cv2.GaussianBlur(img, (0, 0), flou)
    if bruit:
        img = img + np.random.default_rng(graine).normal(0, bruit, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_centre_sous_pixel_sans_bruit():
    img = oeil_synthetique(80.3, 60.7)
    e = ie.affiner_iris(img, (79.0, 62.0), 7.0)
    assert e is not None
    assert abs(e.centre[0] - 80.3) < 0.15 and abs(e.centre[1] - 60.7) < 0.15
    assert e.confiance > 0.7


@pytest.mark.parametrize("graine", range(5))
def test_centre_avec_bruit_et_depart_decale(graine):
    rng = np.random.default_rng(100 + graine)
    cx, cy = 80 + rng.uniform(-1, 1), 60 + rng.uniform(-1, 1)
    img = oeil_synthetique(cx, cy, bruit=4.0, graine=graine)
    e = ie.affiner_iris(img, (cx + 1.5, cy - 1.0), 6.5)
    assert e is not None
    assert math.hypot(e.centre[0] - cx, e.centre[1] - cy) < 0.4


def test_ellipse_inclinee():
    img = oeil_synthetique(82.4, 58.1, a=7.5, b=6.2, angle=math.radians(90), bruit=2.0, graine=1)
    e = ie.affiner_iris(img, (81.0, 59.0), 7.0)
    assert e is not None
    assert abs(e.centre[0] - 82.4) < 0.3 and abs(e.centre[1] - 58.1) < 0.5


def test_paupieres_qui_cachent_haut_et_bas():
    # les paupières coupent l'iris à ±3,5 px de son centre (l'iris a 7 px de rayon)
    cx, cy = 80.6, 60.2
    img = oeil_synthetique(cx, cy, lid_haut=cy - 3.5, lid_bas=cy + 3.5, bruit=3.0, graine=2)
    e = ie.affiner_iris(img, (79.5, 61.0), 7.0)
    assert e is not None
    assert abs(e.centre[0] - cx) < 0.4 and abs(e.centre[1] - cy) < 0.6


def test_la_mesure_verticale_ne_depend_pas_de_la_paupiere():
    cx, cy = 80.0, 60.0
    ouvert = oeil_synthetique(cx, cy, lid_haut=cy - 6, lid_bas=cy + 6, bruit=1.0, graine=3)
    mi_clos = oeil_synthetique(cx, cy, lid_haut=cy - 3, lid_bas=cy + 5, bruit=1.0, graine=3)
    e1 = ie.affiner_iris(ouvert, (80, 60), 7.0)
    e2 = ie.affiner_iris(mi_clos, (80, 60), 7.0)
    assert e1 is not None and e2 is not None
    assert abs(e1.centre[1] - e2.centre[1]) < 0.5


def test_secteurs_verticaux_masques():
    angles = ie.angles_lateraux(20, 55.0)
    assert len(angles) == 40
    assert np.all(np.abs(np.sin(angles)) <= math.cos(math.radians(55.0)) + 1e-9)
    # sans secteur latéral du tout
    assert len(ie.angles_lateraux(20, 95.0)) == 0
    patch = np.zeros((96, 96), np.float32)
    pts, ang, _ = ie.points_limbe(patch, secteur_vertical_deg=95.0)
    assert len(pts) == 0


def test_points_limbe_sont_sur_les_cotes():
    img = oeil_synthetique(80, 60)
    patch, s = ie.recadrer_oeil(img, (80, 60), 7.0)
    pts, ang, _ = ie.points_limbe(patch, rayon=7.0 * s)
    assert len(pts) > 40
    assert np.all(np.abs(np.sin(ang)) < 0.6)
    r = np.linalg.norm(pts - 48.0, axis=1) / s
    assert abs(np.median(r) - 7.0) < 0.2


def test_robuste_aux_outliers():
    rng = np.random.default_rng(5)
    t = rng.uniform(0, 2 * math.pi, 60)
    pts = np.column_stack([48 + 20 * np.cos(t), 48 + 20 * np.sin(t)]) + rng.normal(0, 0.15, (60, 2))
    pts[:15] = rng.uniform(20, 76, (15, 2))                       # 25 % d'aberrants
    res = ie.ajuster_ellipse(pts, 20.0)
    assert res is not None
    cx, cy, a, b, _, inl = res
    assert math.hypot(cx - 48, cy - 48) < 0.3
    assert 19 < b <= a < 21
    assert inl[15:].sum() > 40 and inl[:15].sum() < 6


def test_cercle_ransac_robuste_aux_outliers():
    """RANSAC de cercles à 3 points (vectorisé) : 25 % d'aberrants, arcs latéraux seulement."""
    rng = np.random.default_rng(6)
    t = np.concatenate([rng.uniform(-0.6, 0.6, 30), rng.uniform(math.pi - 0.6, math.pi + 0.6, 30)])
    pts = np.column_stack([48.3 + 20 * np.cos(t), 47.6 + 20 * np.sin(t)]) + rng.normal(0, 0.15, (60, 2))
    pts[:15] = rng.uniform(20, 76, (15, 2))
    res = ie.ajuster_cercle_ransac(pts, 20.0)
    assert res is not None
    cx, cy, r, inl = res
    assert math.hypot(cx - 48.3, cy - 47.6) < 0.3 and abs(r - 20) < 0.3
    assert inl[15:].sum() > 40 and inl[:15].sum() < 6
    assert ie.ajuster_cercle_ransac(pts[:2], 20.0) is None
    assert ie.ajuster_cercle_ransac(pts, 20.0, centre_max=(np.array([0.0, 0.0]), 5.0)) is None


def test_affiner_iris_assez_rapide_pour_le_temps_reel():
    """Deux yeux par image à 30 images/s : l'ajustement doit rester très en dessous de 33 ms."""
    import time
    img = oeil_synthetique(80.4, 60.2, bruit=4.0, graine=3, lid_haut=56.5, lid_bas=63.5)
    ie.affiner_iris(img, (81, 59.5), 7.0)
    t0 = time.perf_counter()
    for _ in range(10):
        e = ie.affiner_iris(img, (81, 59.5), 7.0)
    assert e is not None and (time.perf_counter() - t0) / 10 < 0.008     # par œil (large marge en CI)


def test_graine_fixe_donne_le_meme_resultat():
    img = oeil_synthetique(80.5, 60.5, bruit=5.0, graine=7)
    e1 = ie.affiner_iris(img, (80, 60), 7.0, graine=3)
    e2 = ie.affiner_iris(img, (80, 60), 7.0, graine=3)
    assert e1 is not None and e1 == e2


def test_repli_none_sans_iris():
    img = np.full((HAUTEUR, LARGEUR), 200, np.uint8)
    assert ie.affiner_iris(img, (80, 60), 7.0) is None
    bruit = np.random.default_rng(0).normal(128, 40, (HAUTEUR, LARGEUR)).clip(0, 255).astype(np.uint8)
    assert ie.affiner_iris(bruit, (80, 60), 7.0) is None


def test_repli_none_si_les_donnees_sont_invalides():
    img = oeil_synthetique(80, 60)
    assert ie.affiner_iris(img, (80, 60), 0.5) is None
    assert ie.affiner_iris(img, (80, 60), float("nan")) is None
    assert ie.affiner_iris(img, (-5, 60), 7.0) is None


def test_repli_none_si_le_centre_est_trop_loin():
    img = oeil_synthetique(80, 60)
    assert ie.affiner_iris(img, (80, 60), 7.0, confiance_min=0.999) is None


def test_image_couleur_acceptee():
    import cv2
    img = cv2.cvtColor(oeil_synthetique(80.2, 60.4), cv2.COLOR_GRAY2BGR)
    e = ie.affiner_iris(img, (79, 61), 7.0)
    assert e is not None and abs(e.centre[0] - 80.2) < 0.3


def test_normale_iris_de_face_et_inclinee():
    face = ie.Ellipse((0, 0), (7.0, 7.0), 0.0, 20, 20, 1.0, 0.0)
    assert np.allclose(ie.normale_iris(face), [0, 0, 1], atol=1e-9)
    # grand axe vertical, b/a = cos 40° : le petit axe est horizontal, la normale penche en x
    incl = ie.Ellipse((0, 0), (7.0, 7.0 * math.cos(math.radians(40))), math.pi / 2, 20, 20, 1.0, 0.0)
    n = ie.normale_iris(incl)
    assert np.isclose(np.linalg.norm(n), 1.0)
    assert np.allclose(n, [math.sin(math.radians(40)), 0, math.cos(math.radians(40))], atol=1e-9)
    # le signe suit la référence (iris décalé vers la gauche de l'œil)
    n2 = ie.normale_iris(incl, reference=np.array([-1.0, 0.0]))
    assert n2[0] < 0 and np.isclose(n2[2], n[2])


def test_normale_depuis_une_image_inclinee():
    img = oeil_synthetique(80, 60, a=7.0, b=7.0 * math.cos(math.radians(30)), angle=math.pi / 2, bruit=1.0)
    e = ie.affiner_iris(img, (80, 60), 7.0)
    assert e is not None
    n = ie.normale_iris(e)
    assert n[2] > 0.8 and abs(n[1]) < 0.3       # grosso modo de face, légèrement tournée


def test_affiner_oeil_depuis_les_landmarks():
    from types import SimpleNamespace
    eye = {"iris": 0, "contour": [1, 2, 3, 4]}
    # convention MediaPipe : x * w est en coordonnées de bord de pixel, donc cv2 + 0,5
    cx, cy = 80.3, 60.7
    img = oeil_synthetique(cx, cy)
    def pt(x, y):
        return SimpleNamespace(x=(x + 0.5) / LARGEUR, y=(y + 0.5) / HAUTEUR)
    lm = [pt(cx + 1.2, cy - 0.9), pt(cx + 8, cy), pt(cx - 6, cy), pt(cx, cy - 7), pt(cx, cy + 7)]
    e = ie.affiner_oeil(img, lm, eye, LARGEUR, HAUTEUR)
    assert e is not None
    assert abs(e.centre[0] - (cx + 0.5)) < 0.2 and abs(e.centre[1] - (cy + 0.5)) < 0.2
    # sans iris dans l'image : repli
    assert ie.affiner_oeil(np.full((HAUTEUR, LARGEUR), 200, np.uint8), lm, eye, LARGEUR, HAUTEUR) is None


# --- intégration dans extract_features et les trackers ---------------------------------------------
def _visage(cx_a, cy_a, cx_b, cy_b):
    """478 landmarks factices : coins, paupières et iris des deux yeux, exprimés comme MediaPipe."""
    from types import SimpleNamespace
    lm = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]

    def mettre(i, x, y):
        lm[i] = SimpleNamespace(x=(x + 0.5) / LARGEUR, y=(y + 0.5) / HAUTEUR, z=0.0)
    for (e, cx, cy, ext, inte) in ((ie_A, cx_a, cy_a, 33, 133), (ie_B, cx_b, cy_b, 263, 362)):
        mettre(ext, cx - 14, cy)
        mettre(inte, cx + 14, cy)
        mettre(e["top"], cx, cy - 6)
        mettre(e["bottom"], cx, cy + 3)
        mettre(e["iris"], cx + 0.8, cy - 0.6)                       # landmark MediaPipe : décalé
        for i, (dx, dy) in zip(e["contour"], ((7, 0), (-7, 0), (0, -7), (0, 7))):
            mettre(i, cx + 0.8 + dx, cy - 0.6 + dy)
    mettre(1, 80, 60)
    return SimpleNamespace(face_landmarks=[lm], face_blendshapes=[], facial_transformation_matrixes=[])


from eyetracker.utils import EYE_A as ie_A, EYE_B as ie_B  # noqa: E402


def test_extract_features_avec_ellipse():
    from eyetracker import utils
    import cv2
    # un seul œil dessiné (l'autre : fond uni, donc repli sur MediaPipe)
    cx, cy = 50.3, 60.2
    img = oeil_synthetique(cx, cy, lid_haut=cy - 5, lid_bas=cy + 5)
    res = _visage(cx, cy, 120.0, 60.0)
    details = {}
    feats, _ = utils.extract_features(res, LARGEUR, HAUTEUR, cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), details)
    assert details["ellipses"][0] is not None and details["ellipses"][1] is None
    assert details["normales"][1] is None and details["normales"][0] is not None
    assert abs(details["iris"][0][0] - (cx + 0.5)) < 0.3
    assert details["iris"][1] is None
    # fl n'utilise plus les paupières : il est égal à fy
    assert feats[2] == pytest.approx(feats[1])
    # sans image : comportement d'origine (fl différent de fy ici)
    feats0, _ = utils.extract_features(res, LARGEUR, HAUTEUR)
    assert feats0[2] != pytest.approx(feats0[1])


def test_tracker_iris_ellipse_option(faux_tracker):
    for version in ("v1", "v2"):
        t = faux_tracker(version, iris_ellipse=True)
        assert t.iris_ellipse is True
        assert t.step()                       # sans visage : repli, aucune erreur
        t.close()
        assert faux_tracker(version).iris_ellipse is False
