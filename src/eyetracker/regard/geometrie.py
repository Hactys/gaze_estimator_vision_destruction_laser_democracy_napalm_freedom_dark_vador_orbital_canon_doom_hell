"""Géométrie commune aux modèles de regard : conventions d'angles, normalisation du visage.

Repère caméra : x vers la droite de l'image, y vers le bas, z devant la caméra (celui de
`utils_v2.Camera`). Un regard est un vecteur unitaire qui part du visage ; vers la caméra, z < 0.

Convention (pitch, yaw) d'ETH-XGaze, de MPIIFaceGaze et de ptgaze :
    g = -(cos(pitch) sin(yaw), sin(pitch), cos(pitch) cos(yaw))
pitch > 0 : regard vers le haut ; yaw > 0 : regard vers la gauche de l'image.

Normalisation (Zhang, Sugano et Bulling, « Revisiting data normalization for appearance-based gaze
estimation », ETRA 2018) : une caméra virtuelle, de focale et de distance fixes, regarde le centre du
visage, sans roulis de la tête. L'image du visage est rééchantillonnée pour cette caméra (une
homographie), le réseau prédit le regard dans ce repère, puis on le ramène dans le repère caméra.
"""
import math

import cv2
import numpy as np

# Landmarks MediaPipe des centres de visage (mêmes définitions que les jeux d'entraînement)
COINS_YEUX = (33, 133, 362, 263)
NARINES = (240, 460)          # ETH-XGaze : coins des yeux + nez
COINS_BOUCHE = (78, 308)      # MPIIFaceGaze : coins des yeux + bouche


def vecteur(pitch, yaw):
    """(pitch, yaw) en radians -> vecteur unitaire (convention ETH-XGaze). Accepte des tableaux."""
    pitch, yaw = np.asarray(pitch, float), np.asarray(yaw, float)
    return -np.stack([np.cos(pitch) * np.sin(yaw), np.sin(pitch), np.cos(pitch) * np.cos(yaw)], axis=-1)


def angles(v):
    """Vecteur(s) de regard -> (pitch, yaw) en radians (convention ETH-XGaze), tableau (..., 2)."""
    v = np.asarray(v, float)
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    return np.stack([np.arcsin(np.clip(-v[..., 1], -1, 1)), np.arctan2(-v[..., 0], -v[..., 2])], axis=-1)


def ecart_angulaire(a, b):
    """Angle (degrés) entre deux vecteurs (ou lots de vecteurs)."""
    a = np.asarray(a, float) / np.linalg.norm(a, axis=-1, keepdims=True)
    b = np.asarray(b, float) / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip((a * b).sum(axis=-1), -1.0, 1.0)))


def ecarts_h_v(a, b):
    """Écarts (degrés) horizontal (yaw) et vertical (pitch) entre deux vecteurs, signés : a - b."""
    pa, pb = angles(a), angles(b)
    d = np.degrees(pa - pb)
    d[..., 1] = (d[..., 1] + 180.0) % 360.0 - 180.0
    return d[..., 1], d[..., 0]


def matrice_camera(w, h, f):
    return np.array([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]])


def points_3d(lmk, indices, camera, echelle):
    """Landmarks MediaPipe (pixels, z relatif) -> points 3D (repère caméra, unité de la tête).

    `camera` : utils_v2.Camera ; `echelle` : facteur s de HeadModel.pose (le nuage rétroprojeté vaut
    s × points en cm). Même rétroprojection que Camera.backproject, pour n'importe quels indices."""
    q = np.asarray(lmk, float)[list(indices)]
    rays = np.column_stack([(q[:, :2] - camera.c) / camera.f, np.ones(len(q))])
    return rays * (1.0 + q[:, 2:3] / camera.f) / echelle


def rotation_normalisation(centre, axe_x):
    """Rotation (lignes x, y, z) de la caméra virtuelle : z vers le centre du visage, x aligné sur
    l'axe x de la tête (vers la droite de l'image), donc sans roulis."""
    z = np.asarray(centre, float) / np.linalg.norm(centre)
    hx = np.asarray(axe_x, float)
    if hx[0] < 0:        # la tête n'est jamais à l'envers : x vers la droite de l'image
        hx = -hx
    y = np.cross(z, hx)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    x /= np.linalg.norm(x)
    return np.vstack([x, y, z])


def normaliser(image, camera_k, centre, axe_x, focale, distance, taille):
    """Image normalisée (taille × taille) et rotation de normalisation.

    centre : centre du visage dans le repère caméra (même unité que `distance`) ; focale : focale de
    la caméra virtuelle en px ; distance : distance virtuelle du visage."""
    rot = rotation_normalisation(centre, axe_x)
    echelle = np.diag([1.0, 1.0, distance / np.linalg.norm(centre)])
    k_norm = matrice_camera(taille, taille, focale)
    w = k_norm @ echelle @ rot @ np.linalg.inv(camera_k)
    return cv2.warpPerspective(image, w, (taille, taille)), rot


def boite_visage(lmk, marge=0.1):
    """Boîte (x0, y0, x1, y1) des landmarks, élargie de `marge` de chaque côté."""
    q = np.asarray(lmk, float)
    x0, y0 = q[:, 0].min(), q[:, 1].min()
    x1, y1 = q[:, 0].max(), q[:, 1].max()
    mx, my = marge * (x1 - x0), marge * (y1 - y0)
    return x0 - mx, y0 - my, x1 + mx, y1 + my


def recadrer(image, boite, taille):
    """Recadrage de la boîte (complété par du noir hors de l'image) redimensionné en taille × taille."""
    x0, y0, x1, y1 = boite
    src = np.float32([[x0, y0], [x1, y0], [x0, y1]])
    dst = np.float32([[0, 0], [taille, 0], [0, taille]])
    return cv2.warpAffine(image, cv2.getAffineTransform(src, dst), (taille, taille))


def angles_tete(g_cam, rot_tete):
    """Regard (repère caméra) -> angles (θ, φ) œil/tête de la v2 (`HeadModel.observe`) : θ > 0 vers
    l'axe x de la tête, φ > 0 vers le bas de la tête."""
    v = np.asarray(rot_tete).T @ np.asarray(g_cam, float)
    v = v / np.linalg.norm(v)
    return np.array([math.atan2(v[0], -v[2]), math.atan2(v[1], math.hypot(v[0], v[2]))])
