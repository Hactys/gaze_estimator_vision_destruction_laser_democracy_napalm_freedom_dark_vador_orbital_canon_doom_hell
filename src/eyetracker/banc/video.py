"""Enregistrement de la vidéo brute de la caméra pendant une passation du banc, et relecture.

Avec la vidéo, on peut rejouer n'importe quelle version du tracker sur exactement les mêmes images :
les écarts entre deux passations ne noient plus l'effet d'une modification.

Enregistrement (`demarrer`) : la caméra du tracker (`tracker.cap`, cv2.VideoCapture ou CameraPicamera2)
est enveloppée par `CameraEnregistree`. Chaque image lue est datée (time.monotonic, la même horloge que
`mesures.csv`) et déposée sans attendre dans une file bornée. Un thread d'écriture l'encode et la
range dans le dossier de la passation. Si la file est pleine, l'image est comptée perdue : le tracker
n'attend jamais l'écriture. Les images sont celles que reçoit le tracker, avant le miroir.

    camera.avi        vidéo (MJPG qualité 95 par défaut, ou HuffYUV sans perte)
    camera_temps.csv  une ligne par image écrite : image (rang dans la vidéo), lecture (rang de
                      lecture par le tracker, des trous = images perdues), t (time.monotonic juste
                      après la lecture ; le `t` de mesures.csv le suit de quelques ms)

Relecture (`CameraVideo`) : une « caméra » qui lit la vidéo et ses horodatages, avec l'interface de
cv2.VideoCapture qu'utilise le tracker (read, get, set, isOpened, release, getBackendName).
"""
import csv
import queue
import shutil
import threading
import time
from pathlib import Path

import cv2

FICHIER_VIDEO = "camera.avi"
FICHIER_TEMPS = "camera_temps.csv"

# Formats d'enregistrement. octets_par_pixel : taille mesurée (images de visage synthétiques avec bruit
# de capteur σ = 2 à 4 niveaux, 640x480), pour estimer la place nécessaire. Voir docs/FONCTIONNEMENT.md.
FORMATS = {
    "mjpg": dict(fourcc="MJPG", api=cv2.CAP_OPENCV_MJPEG, qualite=95, octets_par_pixel=0.42,
                 codec="Motion JPEG qualité 95 (encodeur interne d'OpenCV)"),
    "sans-perte": dict(fourcc="HFYU", api=cv2.CAP_FFMPEG, qualite=None, octets_par_pixel=2.3,
                       codec="HuffYUV, sans perte (FFmpeg)"),
}
FORMAT_DEFAUT = "mjpg"
FORMAT_SECOURS = "mjpg"          # l'encodeur MJPG interne d'OpenCV existe toujours
MEMOIRE_FILE = 150e6             # octets d'images en attente au plus (≈ 2 s en 640x480)
ESPACE_MINI = 500 * 2**20        # sous ce reste de disque, l'écriture s'arrête (protège les résultats)
VERIF_ESPACE_S = 2.0             # période de vérification de l'espace libre pendant l'écriture
# lecteur de fichiers vidéo, pris à l'import : les tests remplacent cv2.VideoCapture par une caméra factice
LECTEUR_VIDEO = cv2.VideoCapture
MARGE_ESPACE = 1.5               # place demandée avant la passation : débit estimé x durée x marge


def octets_par_minute(largeur, hauteur, fps, format=FORMAT_DEFAUT):
    """Taille estimée de la vidéo, en octets par minute."""
    return FORMATS[format]["octets_par_pixel"] * largeur * hauteur * fps * 60


def espace_libre(dossier):
    """Octets libres sur le disque du dossier (ou de son premier parent existant)."""
    d = Path(dossier).resolve()
    while not d.exists() and d != d.parent:
        d = d.parent
    return shutil.disk_usage(d).free


def avertissement_espace(dossier, octets_necessaires):
    """Message si la place libre ne suffit pas pour la vidéo estimée, sinon None."""
    libre = espace_libre(dossier) - ESPACE_MINI
    if libre >= octets_necessaires:
        return None
    return (f"Espace disque faible : {max(libre, 0) / 2**20:.0f} Mo disponibles pour la vidéo, "
            f"≈ {octets_necessaires / 2**20:.0f} Mo nécessaires (elle s'arrêtera avant de remplir le disque).")


class Enregistreur:
    """Écrit les images reçues par `ajouter` dans un thread séparé (file bornée, jamais bloquante)."""

    def __init__(self, dossier, format=FORMAT_DEFAUT, fps=30.0, taille_file=32, camera=None):
        if format not in FORMATS:
            raise ValueError(f"format vidéo inconnu : {format} (possibles : {', '.join(FORMATS)})")
        self.dossier = Path(dossier)
        self.dossier.mkdir(parents=True, exist_ok=True)
        self.format, self.fps, self.camera = format, float(fps), camera or {}
        self._file = queue.Queue(maxsize=max(1, int(taille_file)))
        # compteurs séparés par thread (pas de += concurrent) : perdues = file pleine + écriture impossible
        self.lues, self.perdues_file = 0, 0          # thread du tracker
        self.ecrites, self.perdues_ecriture = 0, 0   # thread d'écriture
        self.t_premiere, self.t_derniere = None, None
        self.resolution, self.erreur, self.arret_disque = None, None, False
        self._ouvert = True
        self._thread = threading.Thread(target=self._ecrire, name="banc-video", daemon=True)
        self._thread.start()

    # --- côté tracker : appelé à chaque image lue, ne bloque jamais ---
    def ajouter(self, t, image):
        lecture = self.lues
        self.lues += 1
        if self.t_premiere is None:
            self.t_premiere = t
        self.t_derniere = t
        if not self._ouvert:
            self.perdues_file += 1
            return False
        try:
            self._file.put_nowait((lecture, t, image))
            return True
        except queue.Full:
            self.perdues_file += 1
            return False

    @property
    def perdues(self):
        return self.perdues_file + self.perdues_ecriture

    # --- thread d'écriture ---
    def _ouvrir(self, image):
        h, w = image.shape[:2]
        self.resolution = (w, h)
        for fmt in dict.fromkeys((self.format, FORMAT_SECOURS)):
            f = FORMATS[fmt]
            params = [] if f["qualite"] is None else [cv2.VIDEOWRITER_PROP_QUALITY, f["qualite"]]
            ecrivain = cv2.VideoWriter(str(self.dossier / FICHIER_VIDEO), f["api"], cv2.VideoWriter_fourcc(*f["fourcc"]),
                                       self.fps, (w, h), params)
            if ecrivain.isOpened():
                if f["qualite"] is not None:   # l'encodeur MJPG d'OpenCV ne lit la qualité qu'ici
                    ecrivain.set(cv2.VIDEOWRITER_PROP_QUALITY, f["qualite"])
                if fmt != self.format:
                    print(f"[VIDEO] format {self.format} indisponible : enregistrement en {fmt}")
                    self.format = fmt
                return ecrivain
        self.erreur = "aucun encodeur vidéo disponible"
        return None

    def _ecrire(self):
        ecrivain, temps, prochaine_verif = None, None, 0.0
        try:
            temps = open(self.dossier / FICHIER_TEMPS, "w", newline="")
            sortie = csv.writer(temps)
            sortie.writerow(["image", "lecture", "t"])
            while True:
                element = self._file.get()
                if element is None:
                    break
                lecture, t, image = element
                if not self._ouvert:
                    self.perdues_ecriture += 1
                    continue
                if ecrivain is None:
                    ecrivain = self._ouvrir(image)
                    if ecrivain is None:
                        self._fermer_entree()
                        self.perdues_ecriture += 1
                        continue
                if image.shape[1::-1] != self.resolution:   # la caméra a changé de taille : image ignorée
                    self.perdues_ecriture += 1
                    continue
                if time.monotonic() >= prochaine_verif:
                    prochaine_verif = time.monotonic() + VERIF_ESPACE_S
                    if espace_libre(self.dossier) < ESPACE_MINI:
                        self.arret_disque = True
                        self.erreur = "espace disque insuffisant : enregistrement arrêté"
                        print(f"[VIDEO] {self.erreur}")
                        self._fermer_entree()
                        self.perdues_ecriture += 1
                        continue
                ecrivain.write(image)
                sortie.writerow([self.ecrites, lecture, f"{t:.6f}"])
                self.ecrites += 1
        except Exception as e:   # disque plein, erreur d'encodage : la passation continue sans vidéo
            self.erreur = f"{type(e).__name__} : {e}"
            print(f"[VIDEO] enregistrement interrompu : {self.erreur}")
            self._fermer_entree()
            while True:          # vider la file pour que arreter() ne reste pas bloqué
                try:
                    if self._file.get_nowait() is None:
                        break
                    self.perdues_ecriture += 1
                except queue.Empty:
                    break
        finally:
            if ecrivain is not None:
                ecrivain.release()
            if temps is not None:
                temps.close()

    def _fermer_entree(self):
        self._ouvert = False

    # --- fin ---
    def arreter(self, delai=30.0):
        """Termine l'écriture (les images en attente sont écrites) et retourne les métadonnées."""
        if self._thread.is_alive():
            self._file.put(None)
            self._thread.join(timeout=delai)
        self._ouvert = False
        return self.metadonnees()

    def metadonnees(self):
        f = FORMATS[self.format]
        video = self.dossier / FICHIER_VIDEO
        duree = (self.t_derniere - self.t_premiere) if self.lues > 1 else None
        return dict(fichier=FICHIER_VIDEO, horodatages=FICHIER_TEMPS, format=self.format, fourcc=f["fourcc"],
                    codec=f["codec"], qualite=f["qualite"], camera=self.camera,
                    resolution=list(self.resolution) if self.resolution else None,
                    cadence_nominale=self.fps, cadence_mesuree=(self.lues - 1) / duree if duree else None,
                    images=self.ecrites, perdues=self.perdues, perdues_file_pleine=self.perdues_file, lues=self.lues,
                    octets=video.stat().st_size if video.exists() else 0,
                    arret_espace_disque=self.arret_disque, erreur=self.erreur)


class CameraEnregistree:
    """Enveloppe une caméra (interface cv2.VideoCapture) : chaque image lue part aussi à l'enregistreur.
    Le reste (get, set, release...) est transmis tel quel à la caméra."""

    def __init__(self, cap, enregistreur):
        self._cap, self.enregistreur = cap, enregistreur

    def read(self):
        ok, image = self._cap.read()
        if ok and image is not None:
            # le tracker ne modifie pas l'image lue (cv2.flip en fait une copie) : pas besoin de la copier
            self.enregistreur.ajouter(time.monotonic(), image)
        return ok, image

    def __getattr__(self, nom):
        return getattr(self._cap, nom)


def demarrer(tracker, dossier, format=FORMAT_DEFAUT, duree_s=None):
    """Branche l'enregistrement sur la caméra du tracker, avant le premier step(). Retourne
    (enregistreur, avertissement) ; enregistreur est None si le tracker n'a pas de caméra (simulation,
    souris). avertissement : message à montrer si la place disque semble insuffisante, sinon None."""
    cap = getattr(tracker, "cap", None)
    if cap is None:
        return None, None
    w, h = (int(cap.get(p) or 0) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    res = getattr(tracker, "resolution", None) or (640, 480)
    w, h = w or int(res[0]), h or int(res[1])
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0) or 30.0
    try:
        backend = cap.getBackendName()
    except Exception:
        backend = None
    camera = dict(index=getattr(tracker, "cam_index", None), backend=backend)
    taille_file = max(4, min(60, int(MEMOIRE_FILE // max(1, w * h * 3))))
    enregistreur = Enregistreur(dossier, format, fps=fps, taille_file=taille_file, camera=camera)
    avertissement = None
    if duree_s:
        avertissement = avertissement_espace(dossier, octets_par_minute(w, h, fps, format) * duree_s / 60 * MARGE_ESPACE)
        if avertissement:
            print(f"[VIDEO] {avertissement}")
    tracker.cap = CameraEnregistree(cap, enregistreur)
    print(f"[VIDEO] enregistrement de la caméra ({format}, {w}x{h}) dans {Path(dossier) / FICHIER_VIDEO}")
    return enregistreur, avertissement


# --- Relecture ----------------------------------------------------------------------------------
def lire_temps(chemin):
    """Horodatages d'une vidéo enregistrée : liste de (image, lecture, t)."""
    with open(chemin, newline="") as f:
        return [(int(li["image"]), int(li["lecture"]), float(li["t"])) for li in csv.DictReader(f)]


class CameraVideo:
    """Lit une vidéo enregistrée comme une caméra (interface de cv2.VideoCapture utilisée par les
    trackers). `t_image` et `lecture` donnent l'horodatage et le rang de lecture d'origine de la
    dernière image lue (None sans fichier d'horodatages). temps_reel=True respecte l'écart entre les
    horodatages (sinon les images sont rendues aussi vite que demandé). En fin de vidéo, read() retourne
    (False, None) : le tracker s'arrête comme sur une caméra débranchée."""

    def __init__(self, chemin, horodatages="auto", temps_reel=False):
        chemin = Path(chemin)
        if not chemin.exists():
            raise FileNotFoundError(f"vidéo introuvable : {chemin}")
        self.cap = LECTEUR_VIDEO(str(chemin))
        if not self.cap.isOpened():
            raise ValueError(f"vidéo illisible : {chemin}")
        if horodatages == "auto":
            auto = chemin.with_name(FICHIER_TEMPS) if chemin.name == FICHIER_VIDEO else chemin.with_suffix(".csv")
            horodatages = auto if auto.exists() else None
        self.temps = lire_temps(horodatages) if horodatages else None
        self.temps_reel = temps_reel
        self.index, self.t_image, self.lecture = -1, None, None
        self._depart = None
        self.ouverte = True

    def isOpened(self):
        return self.ouverte

    def getBackendName(self):
        return "VIDEO"

    def read(self):
        if not self.ouverte:
            return False, None
        ok, image = self.cap.read()
        if not ok:
            return False, None
        self.index += 1
        if self.temps is not None and self.index < len(self.temps):
            _, self.lecture, self.t_image = self.temps[self.index]
        else:
            self.lecture, self.t_image = None, None
        if self.temps_reel and self.t_image is not None:
            if self._depart is None:
                self._depart = (time.monotonic(), self.t_image)
            attente = self._depart[0] + (self.t_image - self._depart[1]) - time.monotonic()
            if attente > 0:
                time.sleep(attente)
        return True, image

    def get(self, prop):
        return self.cap.get(prop)

    def set(self, prop, valeur):
        """Rien à régler sur une vidéo (exposition, taille...) : refusé."""
        return False

    def release(self):
        if self.ouverte:
            self.ouverte = False
            self.cap.release()


def brancher(tracker, camera):
    """Remplace la caméra d'un tracker (avant son premier step) : ex. brancher(tracker, CameraVideo(...))."""
    ancienne = getattr(tracker, "cap", None)
    if ancienne is not None:
        ancienne.release()
    tracker.cap = camera
    return tracker
