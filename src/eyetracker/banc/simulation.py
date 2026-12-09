"""Tracker simulé à paramètres connus : sert à valider l'analyse (on doit retrouver le biais, le bruit,
le retard... injectés) et à essayer le banc sans caméra (eyetracker-banc --simulation).

Modèle :
  * œil « humain » : saccade vers chaque nouvelle cible après une latence de ~200 ms (durée ~50 ms),
    poursuite sans retard d'une cible mobile une fois rattrapée, micro-mouvements de fixation ;
  * tracker : retard de traitement fixe, biais affine + légère distorsion quadratique, erreur
    proportionnelle à la rotation de la tête, bruit blanc + dérive lente (AR(1)), pertes (clignements),
    puis le même filtre One Euro que l'application.
"""
import math
import random
import time
from collections import deque

import numpy as np

from . import protocole


class ModeleSimule:
    def __init__(self, graine=0, biais=(0.012, -0.018), gain=(0.06, -0.04), courbure=0.05,
                 bruit=(0.006, 0.009), bruit_lent=0.004, latence=0.07, latence_saccade=0.2,
                 duree_saccade=0.05, taux_clignement=0.2, duree_perte=0.25, erreur_tete=0.0012,
                 min_cutoff=0.6, beta=3.0):
        from ..utils import ONE_EURO_D_CUTOFF, OneEuroFilter  # import tardif : MediaPipe
        self.rng = random.Random(graine)
        self.np_rng = np.random.default_rng(graine)
        self.biais, self.gain, self.courbure = np.array(biais), np.array(gain), courbure
        self.bruit, self.bruit_lent = np.array(bruit), bruit_lent
        self.latence, self.latence_saccade, self.duree_saccade = latence, latence_saccade, duree_saccade
        self.taux_clignement, self.duree_perte, self.erreur_tete = taux_clignement, duree_perte, erreur_tete
        self.filtres = [OneEuroFilter(min_cutoff, beta, ONE_EURO_D_CUTOFF) for _ in range(2)]
        self.oeil = None
        self.saccade = None          # (début, fin, départ, arrivée)
        self.histo = deque(maxlen=200)
        self.lent = np.zeros(2)
        self.perte_jusqua = -1.0
        self.t_prec = None
        self.t0_phase, self.phase = None, None

    # --- œil ---
    def _oeil(self, t, cible, mobile):
        cible = np.asarray(cible, dtype=float)
        if self.oeil is None:
            self.oeil = cible.copy()
        if self.saccade is not None:
            ts, te, a, b = self.saccade
            if t < ts:
                return self.oeil
            if t < te:
                return a + (b - a) * (t - ts) / (te - ts)
            self.oeil, self.saccade = b, None
        ecart = np.linalg.norm(cible - self.oeil)
        if mobile and ecart < 0.06:
            self.oeil = cible.copy()                      # poursuite lisse
        elif ecart > 0.01:
            lat = self.latence_saccade * self.rng.uniform(0.85, 1.25)
            arrivee = cible + (np.array([self.rng.gauss(0, 0.01), self.rng.gauss(0, 0.01)]) if mobile else 0)
            self.saccade = (t + lat, t + lat + self.duree_saccade, self.oeil.copy(), arrivee)
        return self.oeil + self.np_rng.normal(0, 0.0015, 2)  # micro-mouvements de fixation

    def _oeil_retarde(self, t):
        for ts, p in reversed(self.histo):
            if ts <= t - self.latence:
                return p
        return self.histo[0][1]

    # --- tête ---
    def _tete(self, t, phase):
        if phase != self.phase:
            self.phase, self.t0_phase = phase, t
        u = t - self.t0_phase
        if phase == "tete":
            return (15 * math.sin(2 * math.pi * 0.2 * u), 8 * math.sin(2 * math.pi * 0.13 * u + 1.0),
                    60 + 6 * math.sin(2 * math.pi * 0.07 * u))
        return self.rng.gauss(0, 0.8), self.rng.gauss(0, 0.6), 60 + self.rng.gauss(0, 0.3)

    def mesurer(self, t, cible, mobile, phase):
        """Mesure à l'instant t. Retourne (valide, regard filtré, regard brut, (yaw, pitch, distance))."""
        oeil = self._oeil(t, cible, mobile)
        self.histo.append((t, oeil))
        yaw, pitch, dist = self._tete(t, phase)
        dt = 1 / 30 if self.t_prec is None else max(t - self.t_prec, 1e-3)
        self.t_prec = t
        if t >= self.perte_jusqua and self.rng.random() < self.taux_clignement * dt:
            self.perte_jusqua = t + self.duree_perte * self.rng.uniform(0.7, 1.4)
        if t < self.perte_jusqua:
            return False, None, None, (yaw, pitch, dist)
        e = self._oeil_retarde(t)
        c = e - 0.5
        a = math.exp(-dt / 1.5)
        self.lent = a * self.lent + math.sqrt(1 - a * a) * self.np_rng.normal(0, self.bruit_lent, 2)
        brut = (e + self.biais + self.gain * c + self.courbure * c * c * np.array([1, 1])
                + self.erreur_tete * np.array([yaw, pitch])
                + self.lent + self.np_rng.normal(0, 1, 2) * self.bruit)
        filtre = np.array([self.filtres[k](brut[k], t) for k in range(2)])
        return True, filtre, brut, (yaw, pitch, dist)


def simuler(phases, modele=None, fps=30.0, pause=2.0, graine=0):
    """Passation complète simulée hors ligne (sans pygame, en accéléré).
    Retourne les lignes de mesures (même format que l'application) ; renseigne essai.debut."""
    modele = modele or ModeleSimule(graine=graine)
    rng = random.Random(graine + 1)
    lignes, t = [], 10.0
    derniere = protocole.CENTRE
    for ph in phases:
        fin_pause = t + pause
        while t < fin_pause:  # pendant la pause l'œil reste sur la dernière cible, rien n'est enregistré
            modele.mesurer(t, derniere, False, "pause")
            t += 1 / fps
        for e in ph.essais:
            e.debut = t
            while t < e.debut + e.duree:
                pos = e.position(t)
                ok, g, r, (yaw, pitch, dist) = modele.mesurer(t, pos, e.trajectoire is not None, ph.nom)
                lignes.append(ligne(t, ph.nom, e.index, ok, g, r, (yaw, pitch, 0.0, dist)))
                t += (1 / fps) * rng.uniform(0.9, 1.1)
            derniere = e.position(t)
    return lignes


def ligne(t, phase, essai, valide, gaze, brut, tete):
    """Une ligne du fichier de mesures."""
    nan = float("nan")
    gx, gy = (float(gaze[0]), float(gaze[1])) if valide else (nan, nan)
    rx, ry = (float(brut[0]), float(brut[1])) if valide and brut is not None else (nan, nan)
    yaw, pitch, dist = (float(tete[0]), float(tete[1]), float(tete[3]) if tete[3] is not None else nan) \
        if tete is not None else (nan, nan, nan)
    return dict(t=t, phase=phase, essai=essai, valide=int(bool(valide)), gx=gx, gy=gy, rx=rx, ry=ry,
                yaw=yaw, pitch=pitch, dist=dist)


class TrackerSimule:
    """Même interface que GazeTracker (mode synchrone : step()) pour l'application du banc."""
    calibrating, calibrated, alive, status, frame, frame_id, annotate = False, True, True, "simulation", None, 0, False

    def __init__(self, graine=0, fps=30.0, **params):
        self.modele = ModeleSimule(graine=graine, **params)
        self.periode = 1 / fps
        self.cible = lambda: (protocole.CENTRE, False, "pause")  # remplacé par l'application
        self.gaze, self.offset = np.array([0.5, 0.5]), np.zeros(2)
        self.raw_hist = deque(maxlen=20)
        self.last_valid, self.usable, self.head_pose = None, False, None
        self.now, self.fps, self._prochain = time.monotonic(), fps, time.monotonic()

    def step(self):
        attente = self._prochain - time.monotonic()
        if attente > 0:
            time.sleep(attente)
        self._prochain = max(self._prochain + self.periode, time.monotonic())
        self.now = time.monotonic()
        pos, mobile, phase = self.cible()
        ok, g, r, (yaw, pitch, dist) = self.modele.mesurer(self.now, pos, mobile, phase)
        self.usable, self.head_pose = ok, (yaw, pitch, 0.0, dist)
        if ok:
            self.gaze = g
            self.raw_hist.append(r)
            self.last_valid = self.now
        self.frame_id += 1
        return True

    def gaze_fresh(self, max_age):
        return self.last_valid is not None and time.monotonic() - self.last_valid <= max_age

    def calibration_state(self):
        return None

    def close(self):
        pass

    start_calibration = cancel_calibration = recenter = reset = lambda self: None
