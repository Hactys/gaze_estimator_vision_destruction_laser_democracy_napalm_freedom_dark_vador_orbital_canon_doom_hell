"""Chronologie d'une passation du banc, pour la rejouer sur la vidéo de la caméra (voir rejeu.py).

La vidéo seule ne suffit pas pour rejouer un tracker : il faut aussi savoir à quel instant le tracker
a traité chaque image, ce que montrait l'écran de calibration et quelles commandes il a reçues.
`Journal` l'enregistre pendant la passation, sans modifier le tracker ni la passation. Il remplace
sur l'instance du tracker la méthode `step` et les commandes (`start_calibration`, `recenter`…) par
des enveloppes qui notent puis appellent la vraie méthode.

    chronologie.csv  une ligne par step() réussi :
        pas            rang du step (0, 1, 2…)
        lecture        rang de lecture de l'image par le tracker (colonne `lecture` de camera_temps.csv)
        t              tracker.now après le step, en pleine précision (horloge du rejeu)
        calibration    numéro de la calibration en cours (1, 2… ; 0 hors calibration)
        cal_x, cal_y   cible de calibration affichée (calibration_state()), vide hors calibration
        cal_idx, cal_t0, cal_retries   état de la machine de calibration (attributs idx, t0, retries
                       du tracker.cal, s'ils existent) : le rejeu s'y resynchronise
        cal_type       type de la cible (attribut `kind` : « fix », « head »), vide s'il n'existe pas
                       (utils.Calibration) ; absente des chronologies plus anciennes. Sert au rejeu par
                       un tracker dont le protocole de calibration diffère (rejeu.imposer_cibles)
    commandes.json   liste des commandes : {pas, t, nom, args, kw}. `pas` est le rang du step au début
                     duquel la commande s'exécute (les commandes sont mises en file, voir utils.py :
                     une commande reçue pendant un step vaut pour le suivant), `t` l'instant de l'appel.
"""
import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from ..chemins import RACINE

FICHIER_CHRONOLOGIE = "chronologie.csv"
FICHIER_COMMANDES = "commandes.json"
# commandes des trackers (voir utils.GazeTracker) enregistrées pour être rejouées au même instant
COMMANDES = ("start_calibration", "cancel_calibration", "recenter", "reset", "add_calibration_point",
             "load_calibration", "save_calibration")
# attributs de la machine de calibration (utils.Calibration, utils_v2.Calibration3D) enregistrés à chaque image
ETAT_CALIBRATION = ("idx", "t0", "retries")
COLONNES = (["pas", "lecture", "t", "calibration", "cal_x", "cal_y"] + [f"cal_{a}" for a in ETAT_CALIBRATION]
            + ["cal_type"])


def en_json(v):
    """Valeur enregistrable en JSON (tableaux numpy, tuples, chemins)."""
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (list, tuple)):
        return [en_json(x) for x in v]
    if isinstance(v, dict):
        return {str(k): en_json(x) for k, x in v.items()}
    if isinstance(v, Path):
        return str(v)
    return v


def _nombre(v):
    """Nombre en pleine précision pour le CSV (entier tel quel, repr d'un float), vide si None."""
    if v is None:
        return ""
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return str(int(v))
    return repr(float(v))


def version_code(racine=RACINE):
    """Version du code qui tourne : commit, branche, fichiers modifiés non commités. Valeurs None hors git."""
    def git(*args):
        try:
            r = subprocess.run(["git", "-C", str(racine), *args], capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout.strip() if r.returncode == 0 else None
    etat = git("status", "--porcelain", "--untracked-files=no")
    return dict(commit=git("rev-parse", "--short=10", "HEAD"), branche=git("rev-parse", "--abbrev-ref", "HEAD"),
                modifie=None if etat is None else bool(etat))


class Journal:
    """Enregistre la chronologie d'une passation (voir l'en-tête du module). `enregistreur` : celui de
    video.demarrer, qui donne le rang de lecture de chaque image (None : rang = rang du step)."""

    def __init__(self, tracker, dossier, enregistreur=None):
        self.tracker, self.enregistreur = tracker, enregistreur
        self.dossier = Path(dossier)
        self.dossier.mkdir(parents=True, exist_ok=True)
        self._fichier = open(self.dossier / FICHIER_CHRONOLOGIE, "w", newline="")
        self._csv = csv.writer(self._fichier)
        self._csv.writerow(COLONNES)
        self.pas, self.commandes, self.calibrations = 0, [], 0
        self.erreur = None
        self._cal, self._dans_step = None, False
        self.start_time = getattr(tracker, "start_time", None)
        self._step = tracker.step
        tracker.step = self._step_note
        for nom in COMMANDES:
            methode = getattr(tracker, nom, None)
            if callable(methode):
                setattr(tracker, nom, self._enveloppe(nom, methode))

    def _enveloppe(self, nom, methode):
        def appel(*args, **kw):
            # appelée pendant un step (autre thread, caméra…) : elle ne s'exécute qu'au début du suivant
            self.commandes.append(dict(pas=self.pas + self._dans_step, t=time.monotonic(), nom=nom,
                                       args=en_json(list(args)), kw=en_json(kw)))
            return methode(*args, **kw)
        appel.__name__ = nom
        return appel

    def _step_note(self):
        self._dans_step = True
        try:
            ok = self._step()
        finally:
            self._dans_step = False
        if ok and not self._fichier.closed:   # après fermer() (écran des résultats) : plus rien à noter
            self.noter()
        return ok

    def noter(self):
        """Une ligne pour le step qui vient d'avoir lieu."""
        tr = self.tracker
        lecture = self.enregistreur.lues - 1 if self.enregistreur is not None else self.pas
        cal = getattr(tr, "cal", None)
        ligne = [self.pas, lecture, _nombre(tr.now)]
        if cal is None:
            self._cal = None
            ligne += [0, "", ""] + [""] * len(ETAT_CALIBRATION) + [""]
        else:
            if cal is not self._cal:
                self._cal = cal
                self.calibrations += 1
            etat = tr.calibration_state() if hasattr(tr, "calibration_state") else None
            x, y = (etat[0] if etat else (None, None))
            ligne += [self.calibrations, _nombre(x), _nombre(y)]
            ligne += [_nombre(getattr(cal, a, None)) for a in ETAT_CALIBRATION]
            kind = getattr(cal, "kind", None) if not getattr(cal, "done", False) else None
            ligne.append(kind if isinstance(kind, str) else "")
        self.pas += 1
        if self.erreur is None:
            try:
                self._csv.writerow(ligne)
            except OSError as e:   # disque plein : la passation continue, sans chronologie
                self.erreur = f"{type(e).__name__} : {e}"
                print(f"[REJEU] chronologie interrompue : {self.erreur}")

    def fermer(self):
        """Ferme les fichiers et retourne les métadonnées (clé `chronologie` de session.json)."""
        if not self._fichier.closed:
            try:
                self._fichier.close()
            except OSError as e:
                self.erreur = self.erreur or f"{type(e).__name__} : {e}"
        (self.dossier / FICHIER_COMMANDES).write_text(json.dumps(self.commandes, indent=1, ensure_ascii=False))
        return dict(fichier=FICHIER_CHRONOLOGIE, commandes=FICHIER_COMMANDES, pas=self.pas,
                    calibrations=self.calibrations, start_time=self.start_time,
                    version_code=version_code(), erreur=self.erreur)


# --- Relecture -----------------------------------------------------------------------------------
def _lire_nombre(v):
    """Inverse de _nombre : None, int ou float."""
    if v in ("", None):
        return None
    try:
        return int(v)
    except ValueError:
        return float(v)


def lire_chronologie(dossier):
    """Lignes de chronologie.csv (dict typés), dans l'ordre des pas."""
    with open(Path(dossier) / FICHIER_CHRONOLOGIE, newline="") as f:
        lignes = []
        for li in csv.DictReader(f):
            d = dict(pas=int(li["pas"]), lecture=int(li["lecture"]), t=float(li["t"]),
                     calibration=int(li["calibration"]), cal_x=_lire_nombre(li["cal_x"]),
                     cal_y=_lire_nombre(li["cal_y"]))
            d["cal_x"], d["cal_y"] = (None if d[k] is None else float(d[k]) for k in ("cal_x", "cal_y"))
            for a in ETAT_CALIBRATION:
                d[f"cal_{a}"] = _lire_nombre(li.get(f"cal_{a}"))
            d["cal_type"] = li.get("cal_type") or None
            lignes.append(d)
    return lignes


def lire_commandes(dossier):
    chemin = Path(dossier) / FICHIER_COMMANDES
    return json.loads(chemin.read_text()) if chemin.exists() else []
