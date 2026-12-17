"""Tracker simulé à paramètres connus : sert à valider l'analyse (on doit retrouver le biais, le bruit,
le retard... injectés) et à essayer le banc sans caméra (eyetracker-banc --simulation).

Modèle :
  * œil « humain » : saccade vers chaque nouvelle cible après une latence de ~200 ms (durée ~50 ms),
    poursuite sans retard d'une cible mobile une fois rattrapée, micro-mouvements de fixation ;
  * tracker : retard de traitement fixe (`latence` : de la prise de vue à la sortie du regard, exposé
    comme tracker.t_capture), biais affine + légère distorsion quadratique, erreur proportionnelle à
    la rotation de la tête, bruit blanc + dérive lente (AR(1)), clignements (image aberrante juste
    avant la coupure, comme la paupière qui se ferme sans atteindre le seuil ; une partie peut ne pas
    être détectée du tout : pic de quelques images sans coupure), puis le même filtre One Euro que
    l'application.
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
                 aberration=0.25, non_detectes=0.0, latence_affichage=0.012, derive=(0.0, 0.0),
                 min_cutoff=0.6, beta=3.0, derive_y_px_min=0.0, hauteur_px=None):
        """aberration : décalage vertical (fraction de la hauteur) de l'image qui précède chaque coupure ;
        non_detectes : part des clignements non détectés (2 images aberrantes, pas de coupure) ;
        latence_affichage : de la sortie du regard à l'affichage (s) ; derive : biais ajouté par
        minute (fraction de la fenêtre, x et y) ; derive_y_px_min : dérive verticale lente VERS LE HAUT, en pixels
        par minute (comme celle observée sur le tracker v2), ajoutée à derive ; hauteur_px : hauteur de la
        fenêtre, pour convertir les pixels (défaut 1080)."""
        from ..utils import ONE_EURO_D_CUTOFF, OneEuroFilter  # import tardif : MediaPipe
        self.rng = random.Random(graine)
        self.np_rng = np.random.default_rng(graine)
        self.biais, self.gain, self.courbure = np.array(biais), np.array(gain), courbure
        self.bruit, self.bruit_lent = np.array(bruit), bruit_lent
        self.latence, self.latence_saccade, self.duree_saccade = latence, latence_saccade, duree_saccade
        self.taux_clignement, self.duree_perte, self.erreur_tete = taux_clignement, duree_perte, erreur_tete
        self.aberration, self.non_detectes = aberration, non_detectes
        self.latence_affichage, self.derive = latence_affichage, np.array(derive, dtype=float)
        self.derive[1] -= derive_y_px_min / (hauteur_px or 1080)
        self.pic, self.perte_prevue, self.t0 = 0, 0.0, None
        self.clignements = []        # (t, détecté) : vérité terrain pour les tests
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
        if self.t0 is None:
            self.t0 = t
        if t >= self.perte_jusqua and self.pic == 0 and self.rng.random() < self.taux_clignement * dt:
            detecte = self.rng.random() >= self.non_detectes
            self.clignements.append((t, detecte))
            self.pic = (1 if self.aberration else 0) if detecte else 2
            self.perte_prevue = self.duree_perte * self.rng.uniform(0.7, 1.4) if detecte else 0.0
            if self.pic == 0:
                self.perte_jusqua = t + self.perte_prevue
        aberrant = self.pic > 0
        if aberrant:  # la paupière se ferme : image encore acceptée, mais regard faux
            self.pic -= 1
            if self.pic == 0 and self.perte_prevue:
                self.perte_jusqua = t + 1e-6 + self.perte_prevue
        if t < self.perte_jusqua and not aberrant:
            return False, None, None, (yaw, pitch, dist)
        e = self._oeil_retarde(t)
        c = e - 0.5
        a = math.exp(-dt / 1.5)
        self.lent = a * self.lent + math.sqrt(1 - a * a) * self.np_rng.normal(0, self.bruit_lent, 2)
        brut = (e + self.biais + self.gain * c + self.courbure * c * c * np.array([1, 1])
                + self.erreur_tete * np.array([yaw, pitch])
                + self.lent + self.np_rng.normal(0, 1, 2) * self.bruit + self.derive * (t - self.t0) / 60)
        if aberrant:
            brut[1] += self.aberration or 0.3
        filtre = np.array([self.filtres[k](brut[k], t) for k in range(2)])
        return True, filtre, brut, (yaw, pitch, dist)


def simuler(phases, modele=None, fps=30.0, pause=2.0, graine=0):
    """Passation complète simulée hors ligne (sans pygame, en accéléré).
    Retourne les lignes de mesures (même format que l'application) ; renseigne essai.debut et essai.fin.
    Horodatage : prise de vue à t − latence, regard disponible à t, affiché à t + latence_affichage."""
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
                lignes.append(ligne(t, ph.nom, e.index, ok, g, r, (yaw, pitch, 0.0, dist),
                                    t_capture=t - modele.latence if ok else None, t_sortie=t,
                                    t_affiche=t + modele.latence_affichage))
                t += (1 / fps) * rng.uniform(0.9, 1.1)
            e.fin = t
            derniere = e.position(t)
    return lignes


DIAG_CLES = ("ap", "fl", "bv", "lum", "theta", "phi", "ox", "oy", "roll")


def ligne(t, phase, essai, valide, gaze, brut, tete, t_capture=None, t_sortie=None, t_affiche=None,
          diag=None, paupieres=None):
    """Une ligne du fichier de mesures. t_capture : prise de vue de l'image dont vient le regard ;
    t_sortie : regard disponible pour l'interface ; t_affiche : image affichée (time.monotonic) ;
    diag : dict de diagnostic du tracker (ap, fl, bv, lum, theta, phi) ou None ; paupieres : (gauche, droite)
    ou None. Les valeurs indisponibles valent nan (cellule vide dans mesures.csv)."""
    nan = float("nan")
    gx, gy = (float(gaze[0]), float(gaze[1])) if valide else (nan, nan)
    rx, ry = (float(brut[0]), float(brut[1])) if valide and brut is not None else (nan, nan)
    yaw, pitch, dist = (float(tete[0]), float(tete[1]), float(tete[3]) if tete[3] is not None else nan) \
        if tete is not None else (nan, nan, nan)
    def temps(x):
        return float(x) if x is not None else nan
    diag = diag or {}
    pg, pd = (paupieres[0], paupieres[1]) if paupieres is not None and len(paupieres) >= 2 else (None, None)
    return dict(t=t, phase=phase, essai=essai, valide=int(bool(valide)), gx=gx, gy=gy, rx=rx, ry=ry,
                yaw=yaw, pitch=pitch, dist=dist, t_capture=temps(t_capture), t_sortie=temps(t_sortie),
                t_affiche=temps(t_affiche), **{k: temps(diag.get(k)) for k in DIAG_CLES},
                paupiere_g=temps(pg), paupiere_d=temps(pd))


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
        self.diag = None             # diagnostic simulé : fl suit la dérive verticale (hypothèse « paupières »)
        self.paupieres = None        # pas de paupières simulées : le mode safe par les yeux reste inactif
        self.t_capture = None        # prise de vue de l'image dont vient le regard courant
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
            self.t_capture = self.now - self.modele.latence
            decal = self.modele.derive[1] * (self.now - self.modele.t0) / 60
            self.diag = dict(ap=0.3 + 0.02 * float(decal), fl=0.5 - float(decal), bv=0.0, lum=120.0,
                             theta=None, phi=None)
        self.frame_id += 1
        return True

    def gaze_fresh(self, max_age):
        return self.last_valid is not None and time.monotonic() - self.last_valid <= max_age

    def calibration_state(self):
        return None

    def close(self):
        pass

    start_calibration = cancel_calibration = recenter = reset = lambda self: None
