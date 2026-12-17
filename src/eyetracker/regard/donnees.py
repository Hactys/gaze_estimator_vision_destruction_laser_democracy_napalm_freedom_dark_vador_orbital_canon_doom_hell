"""Jeux de données du banc d'arbitrage : MPIIFaceGaze (sous-ensemble) et sources génériques.

Une *source* fournit des échantillons `Echantillon` : image BGR, cible regardée (px de l'écran),
groupe (session : même personne, même jour) et la géométrie connue (caméra, écran, vérité 3D du
regard si elle existe). Le banc d'arbitrage (`arbitrage.py`) ne connaît que cette interface : une
vidéo enregistrée pendant le banc pourra devenir une source (voir `SourceVideo`).

MPIIFaceGaze (Zhang et al., 2017, licence CC BY-NC-SA 4.0) est une archive de 942 Mo. On n'en lit
qu'un sous-ensemble, par requêtes HTTP « Range » sur le fichier zip distant : seul le répertoire
central et les fichiers demandés sont téléchargés. Les fichiers extraits sont des données non
fiables : images décodées par OpenCV, fichiers .mat lus par scipy.io.loadmat (pas de pickle), texte
analysé à la main. Rien n'est exécuté.
"""
import io
import random
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

URL_MPIIFACEGAZE = "https://datasets.d2.mpi-inf.mpg.de/MPIIGaze/MPIIFaceGaze.zip"
TAILLE_MAX_FICHIER = 20_000_000   # un fichier de l'archive plus gros est refusé (données non fiables)


class FichierHttp(io.RawIOBase):
    """Fichier distant en lecture seule, accès aléatoire par requêtes HTTP Range (pour zipfile)."""

    def __init__(self, url, taille=None, bloc=1 << 16):
        self.url, self.pos, self.bloc = url, 0, bloc
        if taille is None:
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=30) as r:
                if r.headers.get("Accept-Ranges") != "bytes":
                    raise OSError("le serveur ne permet pas les lectures partielles")
                taille = int(r.headers["Content-Length"])
        self.taille = taille
        self.lus = 0          # octets réellement téléchargés
        self._cache = (0, b"")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, pos, whence=0):
        self.pos = {0: pos, 1: self.pos + pos, 2: self.taille + pos}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.taille - self.pos
        n = max(0, min(n, self.taille - self.pos))
        if n == 0:
            return b""
        debut, donnees = self._cache
        if debut <= self.pos and self.pos + n <= debut + len(donnees):
            out = donnees[self.pos - debut:self.pos - debut + n]
        else:
            m = max(n, self.bloc)
            fin = min(self.pos + m, self.taille) - 1
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{fin}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                donnees = r.read()
            self.lus += len(donnees)
            self._cache = (self.pos, donnees)
            out = donnees[:n]
        self.pos += len(out)
        return out

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def extraire_mpiifacegaze(dest, personnes=range(15), par_jour=40, jours_max=4, graine=0, url=URL_MPIIFACEGAZE):
    """Extrait un sous-ensemble de MPIIFaceGaze dans `dest` (dossier dédié, hors git).

    Pour chaque personne : les fichiers de calibration (Camera.mat, monitorPose.mat, screenSize.mat),
    l'annotation pXX.txt, et au plus `par_jour` images tirées au hasard dans `jours_max` jours.
    Les fichiers déjà présents ne sont pas retéléchargés. Retourne le nombre d'octets téléchargés."""
    dest = Path(dest)
    f = FichierHttp(url)
    zf = zipfile.ZipFile(f)
    noms = {i.filename: i for i in zf.infolist()}
    rng = random.Random(graine)

    def extraire(nom):
        cible = dest / nom
        if cible.exists():
            return
        info = noms[nom]
        if info.file_size > TAILLE_MAX_FICHIER or ".." in Path(nom).parts or nom.startswith("/"):
            raise ValueError(f"fichier refusé dans l'archive : {nom}")
        cible.parent.mkdir(parents=True, exist_ok=True)
        tmp = cible.with_suffix(cible.suffix + ".part")
        tmp.write_bytes(zf.read(nom))
        tmp.replace(cible)

    for p in personnes:
        pid = f"p{int(p):02d}"
        racine = f"MPIIFaceGaze/{pid}/"
        for nom in ("Calibration/Camera.mat", "Calibration/monitorPose.mat", "Calibration/screenSize.mat",
                    f"{pid}.txt"):
            extraire(racine + nom)
        lignes = (dest / racine / f"{pid}.txt").read_text().split("\n")
        par_jours = {}
        for ligne in lignes:
            if ligne.strip():
                image = ligne.split()[0]
                par_jours.setdefault(image.split("/")[0], []).append(image)
        jours = sorted(par_jours, key=lambda j: -len(par_jours[j]))[:jours_max]
        for j in jours:
            images = par_jours[j]
            for image in sorted(rng.sample(images, min(par_jour, len(images)))):
                extraire(racine + image)
        print(f"{pid} : {len(jours)} jours, {f.lus / 1e6:.0f} Mo téléchargés au total")
    return f.lus


# --- Échantillons ---------------------------------------------------------------------------------
@dataclass
class Echantillon:
    """Une image et ce qu'on sait de ce qui était regardé.

    image : BGR ; cible_px : point regardé sur l'écran (px) ; groupe : session (personne + jour) ;
    camera : matrice K 3×3 (None : inconnue) ; ecran : dict (taille_px, taille_mm, R, t : pose de
    l'écran dans le repère caméra, mm) ou None ; regard_3d : (centre du visage, cible 3D) en mm dans le
    repère caméra, ou None."""
    image: np.ndarray
    cible_px: np.ndarray
    groupe: str
    camera: np.ndarray | None = None
    ecran: dict | None = None
    regard_3d: tuple | None = None
    nom: str = ""
    meta: dict = field(default_factory=dict)


def lire_mat(chemin):
    """Fichier MATLAB v5 (scipy.io.loadmat : pas de pickle, pas de code exécuté)."""
    from scipy.io import loadmat
    return loadmat(str(chemin))


def ecran_vers_camera(ecran, px):
    """Point de l'écran (px, (N, 2)) -> point 3D dans le repère caméra (mm)."""
    px = np.atleast_2d(np.asarray(px, dtype=float))
    mm = px * (np.asarray(ecran["taille_mm"], float) / np.asarray(ecran["taille_px"], float))
    pts = np.column_stack([mm, np.zeros(len(mm))])
    return pts @ np.asarray(ecran["R"]).T + np.asarray(ecran["t"]).ravel()


class SourceMpiiFaceGaze:
    """Sous-ensemble extrait de MPIIFaceGaze (voir extraire_mpiifacegaze).

    Annotation pXX.txt : image, cible écran (px), 6 landmarks, pose de la tête (rvec, tvec), centre du
    visage (mm, repère caméra), cible 3D (mm, repère caméra), œil."""

    nom = "MPIIFaceGaze"

    def __init__(self, dossier, personnes=None):
        self.dossier = Path(dossier) / "MPIIFaceGaze"
        if not self.dossier.is_dir():
            raise FileNotFoundError(f"{self.dossier} introuvable : lancer d'abord l'extraction "
                                    "(eyetracker-regard extraire-mpii)")
        dispo = sorted(p.name for p in self.dossier.iterdir() if p.is_dir())
        self.personnes = [p for p in dispo if personnes is None or p in personnes]

    def geometrie(self, pid):
        cal = self.dossier / pid / "Calibration"
        cam = lire_mat(cal / "Camera.mat")["cameraMatrix"].astype(float)
        mon = lire_mat(cal / "monitorPose.mat")
        scr = lire_mat(cal / "screenSize.mat")
        import cv2
        rot = cv2.Rodrigues(np.asarray(mon["rvects"], float).reshape(3))[0]
        ecran = {"taille_px": (float(scr["width_pixel"].item()), float(scr["height_pixel"].item())),
                 "taille_mm": (float(scr["width_mm"].item()), float(scr["height_mm"].item())),
                 "R": rot, "t": np.asarray(mon["tvecs"], float).reshape(3)}
        return cam, ecran

    def __iter__(self):
        import cv2
        for pid in self.personnes:
            cam, ecran = self.geometrie(pid)
            for ligne in (self.dossier / pid / f"{pid}.txt").read_text().split("\n"):
                champs = ligne.split()
                if len(champs) < 27:
                    continue
                chemin = self.dossier / pid / champs[0]
                if not chemin.exists():
                    continue
                image = cv2.imdecode(np.fromfile(chemin, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                v = np.array(champs[1:27], dtype=float)
                yield Echantillon(image=image, cible_px=v[0:2], groupe=f"{pid}/{champs[0].split('/')[0]}",
                                  camera=cam, ecran=ecran, regard_3d=(v[20:23], v[23:26]),
                                  nom=f"{pid}/{champs[0]}", meta={"personne": pid})


class SourceVideo:
    """Vidéo + cibles : pour rejouer plus tard une vidéo enregistrée pendant le banc.

    `cibles` : liste de (instant en s depuis le début de la vidéo, x px, y px, groupe) triée ; chaque
    image prend la dernière cible dont l'instant est passé (None avant la première : image ignorée).
    `pas` : une image sur `pas`. Pas de vérité 3D : seules les erreurs en px sont calculées, et les
    erreurs angulaires si `px_par_degre` est donné."""

    nom = "vidéo"

    def __init__(self, video, cibles, camera=None, pas=1, px_par_degre=None):
        self.video, self.cibles, self.camera, self.pas = str(video), list(cibles), camera, max(1, int(pas))
        self.px_par_degre = px_par_degre

    def __iter__(self):
        import cv2
        cap = cv2.VideoCapture(self.video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        k = 0
        try:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                t = k / fps
                k += 1
                if (k - 1) % self.pas:
                    continue
                actives = [c for c in self.cibles if c[0] <= t]
                if not actives:
                    continue
                _, x, y, groupe = actives[-1]
                yield Echantillon(image=image, cible_px=np.array([x, y], float), groupe=str(groupe),
                                  camera=self.camera, nom=f"{Path(self.video).name}#{k - 1}",
                                  meta={"t": t, "px_par_degre": self.px_par_degre})
        finally:
            cap.release()
