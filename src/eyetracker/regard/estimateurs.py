"""Estimateurs de regard « appearance-based » : interface commune, adaptateurs ONNX, registre.

Un estimateur reçoit un `Visage` (image BGR, landmarks MediaPipe, caméra, pose de la tête donnée par
le modèle de tête de la v2) et renvoie la direction du regard, vecteur unitaire dans le repère caméra
(voir `geometrie`). Chaque modèle a son prétraitement, décrit par une `Spec` :

- entrée « normalise » : visage normalisé (ETH-XGaze, MPIIFaceGaze, GazeTR) ;
- entrée « recadre » : boîte du visage redimensionnée (L2CS-Net et dérivés, entraînés sur Gaze360).

Les poids sont des fichiers ONNX préparés par `eyetracker-regard preparer NOM` (voir `preparer.py`)
dans models/regard/, hors git. Seul onnxruntime est nécessaire à l'exécution (pas de torch). Un modèle
absent ou une dépendance manquante lève `ErreurModele`, avec un message qui dit quoi faire.
"""
from dataclasses import dataclass, field

import numpy as np

from ..chemins import DOSSIER_MODELES
from . import geometrie as geo

DOSSIER_REGARD = DOSSIER_MODELES / "regard"
FILS_PAR_DEFAUT = 2       # fils de calcul d'onnxruntime (le thread tracker partage la machine)

IMAGENET_RGB = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


class ErreurModele(RuntimeError):
    """Modèle de regard inutilisable (nom inconnu, poids absents, dépendance manquante)."""


@dataclass(frozen=True)
class Spec:
    """Description d'un modèle : prétraitement, sortie, provenance et licences."""
    nom: str
    titre: str
    entree: str                      # "normalise" ou "recadre"
    taille: int                      # côté de l'image d'entrée (px)
    couleurs: str = "rgb"            # ordre des canaux attendu : "rgb" ou "bgr"
    moyenne_ecart: tuple | None = IMAGENET_RGB   # dans l'ordre des canaux d'entrée ; None : x / 255
    focale: float = 960.0            # caméra virtuelle de la normalisation (px)
    distance_cm: float = 60.0        # distance virtuelle du visage
    centre: tuple = geo.COINS_YEUX + geo.NARINES   # landmarks dont la moyenne est le centre du visage
    sortie: str = "angles"           # "angles" : (pitch, yaw) en radians ; "bins" : deux sorties de logits
    bins: tuple = (90, 4.0, 180.0)   # nombre, largeur (°), décalage (°) des classes de L2CS (Gaze360)
    ordre_bins: tuple = ("yaw", "pitch")   # ce que contient chaque sortie de logits
    ordre_angles: tuple = ("pitch", "yaw")   # sortie « angles » : ce que contient chaque valeur
    signes: tuple = (1.0, 1.0)       # (pitch, yaw) multipliés par ces signes avant geo.vecteur
    source: str = ""                 # URL des poids d'origine
    fichier_source: str = ""         # nom du fichier téléchargé (dans telechargements/<nom>/)
    architecture: str = ""           # pour preparer.py : "onnx" (déjà converti) ou nom d'architecture
    licence_code: str = ""
    licence_poids: str = ""
    donnees: str = ""                # jeu d'entraînement et sa licence
    gflops: float = 0.0              # opérations par image (multiplications-additions × 2), indicatif

    @property
    def fichier(self):
        return DOSSIER_REGARD / f"{self.nom}.onnx"


_NC_ETH = "ETH-XGaze (CC BY-NC-SA 4.0 : non commercial)"
_NC_GAZE360 = "Gaze360 (recherche, non commercial : les modèles entraînés sont exclus des usages commerciaux)"
_NC_MPII = "MPIIFaceGaze (CC BY-NC-SA 4.0 : non commercial)"

MODELES = {s.nom: s for s in [
    Spec("eth-xgaze-r18", "ETH-XGaze ResNet-18 (ptgaze)", "normalise", 224,
         source="https://huggingface.co/hysts/ptgaze-eth-xgaze-resnet18", fichier_source="model.safetensors",
         architecture="resnet18_timm", licence_code="MIT", licence_poids="MIT (annoncée par l'auteur)",
         donnees=_NC_ETH, gflops=3.6),
    Spec("gazetr", "GazeTR-Hybrid (ResNet-18 + transformeur), ETH-XGaze", "normalise", 224, couleurs="bgr",
         moyenne_ecart=None, ordre_angles=("yaw", "pitch"),   # vérifié sur MPIIFaceGaze (corrélations)
         source="https://github.com/yihuacheng/GazeTR (Google Drive)",
         fichier_source="GazeTR-H-ETH.pt", architecture="gazetr", licence_code="aucune licence publiée",
         licence_poids="aucune licence publiée", donnees=_NC_ETH, gflops=3.7),
    Spec("mpiifacegaze-r14", "MPIIFaceGaze ResNet « simple » (ptgaze)", "normalise", 224, couleurs="bgr",
         moyenne_ecart=((0.406, 0.456, 0.485), (0.225, 0.224, 0.229)), focale=1600.0, distance_cm=100.0,
         centre=geo.COINS_YEUX + geo.COINS_BOUCHE,
         source="https://huggingface.co/hysts/ptgaze-mpiifacegaze-resnet-simple",
         fichier_source="model.safetensors", architecture="resnet_simple", licence_code="MIT",
         licence_poids="MIT (annoncée par l'auteur)", donnees=_NC_MPII, gflops=2.8),
    Spec("l2cs-r50", "L2CS-Net ResNet-50, Gaze360 (officiel)", "recadre", 448, sortie="bins",
         source="https://huggingface.co/py-feat/l2cs", fichier_source="l2cs_gaze360_resnet50.safetensors",
         architecture="l2cs_resnet50", licence_code="MIT", licence_poids="MIT + conditions Gaze360",
         donnees=_NC_GAZE360, gflops=32.9),
    Spec("mobilegaze-r18", "MobileGaze ResNet-18 (L2CS), Gaze360", "recadre", 448, sortie="bins",
         source="https://github.com/yakhyo/gaze-estimation/releases/download/weights/resnet18_gaze.onnx",
         fichier_source="resnet18_gaze.onnx", architecture="onnx", licence_code="MIT",
         licence_poids="MIT + conditions Gaze360", donnees=_NC_GAZE360, gflops=14.6),
    Spec("mobilegaze-r50", "MobileGaze ResNet-50 (L2CS), Gaze360", "recadre", 448, sortie="bins",
         source="https://github.com/yakhyo/gaze-estimation/releases/download/weights/resnet50_gaze.onnx",
         fichier_source="resnet50_gaze.onnx", architecture="onnx", licence_code="MIT",
         licence_poids="MIT + conditions Gaze360", donnees=_NC_GAZE360, gflops=32.9),
    Spec("mobilegaze-mnv2", "MobileGaze MobileNet-V2 (L2CS), Gaze360", "recadre", 448, sortie="bins",
         source="https://github.com/yakhyo/gaze-estimation/releases/download/weights/mobilenetv2_gaze.onnx",
         fichier_source="mobilenetv2_gaze.onnx", architecture="onnx", licence_code="MIT",
         licence_poids="MIT + conditions Gaze360", donnees=_NC_GAZE360, gflops=2.4),
    Spec("mobilegaze-mobileone", "MobileGaze MobileOne-S0 (L2CS), Gaze360", "recadre", 448, sortie="bins",
         source="https://github.com/yakhyo/gaze-estimation/releases/download/weights/mobileone_s0_gaze.onnx",
         fichier_source="mobileone_s0_gaze.onnx", architecture="onnx", licence_code="MIT",
         licence_poids="MIT + conditions Gaze360", donnees=_NC_GAZE360, gflops=2.2),
]}


@dataclass
class Visage:
    """Ce que l'estimateur reçoit pour une image.

    image : BGR ; lmk : landmarks MediaPipe (N, 3) en pixels ; camera : utils_v2.Camera ; pose :
    (R tête -> caméra, centre du modèle de tête en cm, échelle s) de HeadModel.pose, ou None (seuls les
    modèles « recadre » s'en passent, avec un regard approché)."""
    image: np.ndarray
    lmk: np.ndarray
    camera: object
    pose: tuple | None = None
    cache: dict = field(default_factory=dict)

    def centre(self, indices):
        """Centre 3D (cm, repère caméra) de ces landmarks, ou None sans pose."""
        if self.pose is None:
            return None
        return geo.points_3d(self.lmk, indices, self.camera, self.pose[2]).mean(axis=0)

    def matrice_k(self):
        c = self.camera
        return np.array([[c.f, 0.0, c.c[0]], [0.0, c.f, c.c[1]], [0.0, 0.0, 1.0]])


class Estimateur:
    """Interface : `estimer(visage)` -> vecteur unitaire (3,) dans le repère caméra, ou None."""
    nom = "?"
    spec = None

    def estimer(self, visage):
        raise NotImplementedError

    def fermer(self):
        pass


class EstimateurFactice(Estimateur):
    """Pour les tests : `fonction(visage)` renvoie le regard (vecteur 3D ou None)."""

    def __init__(self, fonction, nom="factice"):
        self.fonction, self.nom = fonction, nom
        self.appels = 0

    def estimer(self, visage):
        self.appels += 1
        g = self.fonction(visage)
        return None if g is None else np.asarray(g, float) / np.linalg.norm(g)


def pretraiter(spec, visage):
    """Image d'entrée du réseau (1, 3, taille, taille) float32 et rotation de normalisation (ou None)."""
    centre = visage.centre(spec.centre)
    if spec.entree == "normalise":
        if centre is None:
            return None, None
        patch, rot = geo.normaliser(visage.image, visage.matrice_k(), centre, visage.pose[0][:, 0],
                                    spec.focale, spec.distance_cm, spec.taille)
    else:
        patch = geo.recadrer(visage.image, geo.boite_visage(visage.lmk), spec.taille)
        # recadrage : la caméra « regarde » le visage sans le faire tourner ; on corrige au moins la
        # direction du visage vue depuis la caméra (sans roulis)
        rot = None if centre is None else geo.rotation_normalisation(centre, np.array([1.0, 0.0, 0.0]))
    x = patch.astype(np.float32)
    if spec.couleurs == "rgb":
        x = x[:, :, ::-1]
    x = x / 255.0
    if spec.moyenne_ecart is not None:
        moy, ec = spec.moyenne_ecart
        x = (x - np.array(moy, np.float32)) / np.array(ec, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32), rot


def decoder(spec, sorties):
    """Sorties du réseau -> (pitch, yaw) en radians, signes de la spec appliqués."""
    if spec.sortie == "bins":
        n, largeur, decalage = spec.bins
        val = {}
        for nom, logits in zip(spec.ordre_bins, sorties[:2]):
            z = np.asarray(logits, float).reshape(-1)[:n]
            p = np.exp(z - z.max())
            p /= p.sum()
            val[nom] = np.radians(float(p @ np.arange(n)) * largeur - decalage)
        pitch, yaw = val["pitch"], val["yaw"]
    else:
        val = dict(zip(spec.ordre_angles, np.asarray(sorties[0], float).reshape(-1)[:2]))
        pitch, yaw = val["pitch"], val["yaw"]
    return spec.signes[0] * pitch, spec.signes[1] * yaw


class EstimateurOnnx(Estimateur):
    """Modèle ONNX exécuté par onnxruntime sur CPU."""

    def __init__(self, spec, fichier=None, fils=FILS_PAR_DEFAUT):
        try:
            import onnxruntime as ort
        except ImportError:
            raise ErreurModele("onnxruntime n'est pas installé : pip install -e \".[regard]\"") from None
        fichier = spec.fichier if fichier is None else fichier
        if not fichier.exists():
            raise ErreurModele(f"Poids du modèle « {spec.nom} » absents ({fichier}). Les préparer avec :\n"
                               f"  eyetracker-regard preparer {spec.nom}\n(voir docs/modeles_regard.md)")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(fils)
        opts.inter_op_num_threads = 1
        try:
            self.session = ort.InferenceSession(str(fichier), opts, providers=["CPUExecutionProvider"])
        except Exception as e:  # noqa: BLE001 : fichier corrompu ou d'une autre version
            raise ErreurModele(f"Modèle « {spec.nom} » illisible ({fichier}) : {e}") from None
        self.spec, self.nom = spec, spec.nom
        self.entree = self.session.get_inputs()[0].name

    def inferer(self, x):
        return self.session.run(None, {self.entree: x})

    def estimer(self, visage):
        x, rot = pretraiter(self.spec, visage)
        if x is None:
            return None
        pitch, yaw = decoder(self.spec, self.inferer(x))
        g = geo.vecteur(pitch, yaw)
        return g if rot is None else rot.T @ g


def creer_estimateur(nom, fichier=None, fils=FILS_PAR_DEFAUT):
    """Estimateur du modèle `nom` (voir MODELES). Lève ErreurModele avec un message clair."""
    if nom not in MODELES:
        raise ErreurModele(f"Modèle de regard inconnu : « {nom} ». Modèles connus : {', '.join(MODELES)}")
    return EstimateurOnnx(MODELES[nom], fichier, fils)
