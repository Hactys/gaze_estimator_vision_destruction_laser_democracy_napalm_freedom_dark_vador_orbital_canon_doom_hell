"""Passation du banc de mesure (pygame) et ligne de commande `eyetracker-banc`.

    eyetracker-banc                       # tracker v1, configuration par défaut
    eyetracker-banc --v2                  # tracker v2
    eyetracker-banc --ecran-cm 34.5       # largeur physique de l'écran (sinon lue dans l'EDID si possible)
    eyetracker-banc --distance-cm 60      # distance œil-écran (sinon estimée par le tracker)
    eyetracker-banc --simulation          # tracker simulé à paramètres connus (démonstration, sans caméra)
    eyetracker-banc --souris              # la souris remplace le regard (tester le déroulé)
    eyetracker-banc --etapes poursuite    # une seule étape ; plusieurs : --etapes fixation,tete
                                          # (fixation, poursuite, selection, tete ; toujours dans cet ordre)
    eyetracker-banc --recal-direct        # la sélection appelle la vraie recalibration au clic du tracker
    eyetracker-banc --simulation --derive-y 600   # tracker simulé dont le regard dérive de 600 px/min vers le haut
    eyetracker-banc --analyser resultats_banc/2026-12-09_14h30_v1     # refaire l'analyse / le rapport
    eyetracker-banc --analyser DOSSIER --disposition grille=2x2,zone_morte=30x20   # rejouer les clics autrement
    eyetracker-banc --comparer DOSSIER_V1 DOSSIER_V2                  # tableau comparatif
    eyetracker-banc --sans-video          # ne pas enregistrer la vidéo de la caméra
    eyetracker-banc --video sans-perte    # vidéo sans perte (HuffYUV, ≈ 1 Go/min) au lieu de MJPG
    eyetracker-banc --rejouer DOSSIER [--v1|--v2]   # rejouer un tracker sur la vidéo d'une passation

Déroulé : calibration (touche C de l'application, ≈ 45 s en v1, ≈ 80 s en v2 avec le contrôle de dérive), puis 4 phases de mesure
(≈ 110 s au total, 130 s au plus) séparées par des pauses au rythme de l'utilisateur. L'ordre et le
rythme des cibles sont tirés au hasard (graine enregistrée). Résultats dans
resultats_banc/<date>_<tracker>/ : mesures.csv, session.json, resultats.json, rapport.html, et, quand le
tracker les fournit, calibration.npz et echantillons_calibration.npz (calibration faite par le banc), et la
vidéo brute de la caméra (camera.avi, camera_temps.csv ; voir video.py) avec les trackers v1 et v2.
Avec --etapes, seules les étapes choisies sont passées (la calibration reste faite) : leurs cibles sont
les mêmes que dans le protocole complet de même graine, et le rapport signale la passation partielle.
"""
import argparse
import json
import math
import shutil
import sys
import time
import webbrowser
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import pygame
import pygame.gfxdraw

from .. import config
from ..chemins import DOSSIER_CONFIG
from . import analyse, protocole, rapport, simulation, video
from . import chronologie, rejeu

FPS_SIMULE = 30.0


# --- Taille physique de l'écran -----------------------------------------------------------------
def largeur_ecran_edid(w_px, h_px):
    """Largeur en cm de l'unique écran branché, lue dans son EDID (Linux). None si ambigu ou incohérent."""
    trouves = []
    for c in sorted(Path("/sys/class/drm").glob("card*-*")):
        try:
            if (c / "status").read_text().strip() != "connected":
                continue
            edid = (c / "edid").read_bytes()
        except OSError:
            continue
        if len(edid) < 128:
            continue
        # taille en mm du premier descripteur de timing détaillé, sinon taille en cm de l'en-tête
        wmm, hmm = edid[66] | ((edid[68] & 0xF0) << 4), edid[67] | ((edid[68] & 0x0F) << 8)
        if not (wmm and hmm):
            wmm, hmm = edid[21] * 10, edid[22] * 10
        if wmm and hmm:
            trouves.append((c.name.split("-", 1)[1], wmm / 10, hmm / 10))
    if len(trouves) != 1:
        return None
    nom, wcm, hcm = trouves[0]
    if abs((wcm / hcm) / (w_px / h_px) - 1) > 0.08:  # proportions différentes de l'écran affiché : méfiance
        return None
    return wcm, f"EDID de l'écran {nom}"


# --- Trackers de substitution -------------------------------------------------------------------
class TrackerSourisBanc:
    """La souris remplace le regard (mode synchrone). Sert à vérifier le déroulé du banc."""
    calibrating, calibrated, alive, status, frame, frame_id, annotate = False, True, True, "souris", None, 0, False

    def __init__(self):
        self.gaze, self.offset = np.array([0.5, 0.5]), np.zeros(2)
        self.raw_hist, self.head_pose = deque(maxlen=20), None
        self.last_valid, self.usable, self.now = None, False, time.monotonic()
        self._prochain = time.monotonic()

    def step(self):
        attente = self._prochain - time.monotonic()
        if attente > 0:
            time.sleep(attente)
        self._prochain = max(self._prochain + 1 / FPS_SIMULE, time.monotonic())
        self.now = time.monotonic()
        w, h = pygame.display.get_surface().get_size()
        x, y = pygame.mouse.get_pos()
        self.usable = bool(pygame.mouse.get_focused())
        if self.usable:
            self.gaze = np.array([x / w, y / h])
            self.raw_hist.append(self.gaze.copy())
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


# --- Paramètres de l'application enregistrés dans la session (lus de façon tolérante) -------------
def params_selection(cfg):
    """Période de grâce du Selecteur (reglages.tolerance_sortie, ou toute clé « grace » / « tolerance »)."""
    for section in ("reglages", "avance"):
        sec = getattr(cfg, section, None)
        for k, v in (vars(sec).items() if sec is not None else ()):
            if ("grace" in k or "tolerance" in k) and isinstance(v, (int, float)) and not isinstance(v, bool):
                return dict(grace=float(v), cle=f"{section}.{k}")
    return {}


def params_safe(cfg):
    av = cfg.avance
    if not hasattr(av, "mode_safe"):
        return None
    return dict(actif=bool(av.mode_safe), zone=getattr(av, "zone_safe", 110), delai=getattr(av, "delai_safe", 0.3))


def params_fixation(cfg):
    """Réglages de la position médiane de la fixation (None si la configuration n'en a pas)."""
    av = cfg.avance
    if not hasattr(av, "fixation_mediane"):
        return None
    return dict(actif=bool(av.fixation_mediane), methode=av.fixation_methode, vitesse=av.fixation_vitesse,
                dispersion=av.fixation_dispersion, duree_min=av.fixation_duree_min)


def params_recalibration(cfg):
    return {k: v for k, v in vars(cfg.avance).items() if k.startswith("recalibration")}


INFOS_CALIBRATION = ("message_calibration", "calibration_a_refaire", "erreur_calibration", "distance_calibration",
                     "controle_calibration")
MOYENNES_CALIBRATION = ("yaw", "pitch", "dist", "ap")   # tableaux par échantillon dont on garde la moyenne


def moyennes_calibration(echantillons):
    """{nom: moyenne} des tableaux 1D par échantillon de la calibration (pose de la tête, ouverture des yeux)."""
    res = {}
    for k in MOYENNES_CALIBRATION:
        v = echantillons.get(k)
        if v is None:
            continue
        v = np.asarray(v, dtype=float).ravel()
        v = v[np.isfinite(v)]
        if len(v):
            res[k] = float(v.mean())
    return res


# --- Passation ----------------------------------------------------------------------------------
class Arret(Exception):
    """Échap pendant la passation (les mesures déjà faites sont gardées)."""


class Passation:
    def __init__(self, cfg, ecran, tracker, rendu, phases, auto=False, session=None, dossier=None,
                 recal_direct=False):
        self.auto = auto            # enchaîner sans attendre Espace (tests automatiques)
        self.dossier = dossier      # dossier de la passation : y sont écrits calibration.npz, échantillons
        self.recal_direct = recal_direct    # sélection : vraie recalibration au clic (add_calibration_point)
        self.session = session or {}
        self.cfg, self.ecran, self.tracker, self.rendu, self.phases = cfg, ecran, tracker, rendu, phases
        self.w, self.h = ecran.get_size()
        self.t = rendu.t
        self.lignes = []
        self.landmarks = []         # (instant, landmarks utiles, bv, ap) de chaque image mesurée (tracker v2)
        self.affiches = []          # (phase, essai) dans l'ordre d'affichage, pour dater les mesures
        self.courant = None         # (phase, essai) affiché
        self.fond_selection = None
        if hasattr(tracker, "cible"):  # tracker simulé : il « regarde » la cible affichée
            tracker.cible = self._cible_vue

    # --- outils ---
    def _cible_vue(self):
        if self.courant is None:
            return protocole.CENTRE, False, "pause"
        ph, e = self.courant
        return e.position(time.monotonic()), e.trajectoire is not None, ph.nom

    def _pas(self):
        """Une image caméra : met à jour le regard. Arrêt si la caméra ne répond plus."""
        if not self.tracker.step():
            raise Arret("caméra")

    def _evenements(self):
        """Touches pressées (liste) ; Échap lève Arret."""
        touches = []
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                raise Arret("fenêtre fermée")
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    raise Arret("Échap")
                touches.append(ev.key)
        return touches

    def _texte(self, lignes, titre=None, bas=None):
        r, ecran = self.rendu, self.ecran
        ecran.fill(self.t["fond"])
        y = self.h * 0.28
        if titre:
            img = r.texte(titre, round(r.petit * 1.8), self.t["texte"])
            ecran.blit(img, img.get_rect(midtop=(self.w // 2, y)))
            y += img.get_height() * 1.8
        for li in lignes:
            img = r.texte(li, r.petit, self.t["texte"])
            ecran.blit(img, img.get_rect(midtop=(self.w // 2, y)))
            y += img.get_height() * 1.5
        if bas:
            img = r.texte(bas, r.petit, self.t["texte_doux"])
            ecran.blit(img, img.get_rect(midbottom=(self.w // 2, self.h - 2 * r.d.marge)))
        pygame.display.flip()

    def attendre(self, lignes, titre=None, bas="Espace : continuer   ·   Échap : arrêter", touches=(pygame.K_SPACE,)):
        """Écran d'information ; le tracker continue de tourner (filtre et caméra restent « chauds »)."""
        self.courant = None
        self._texte(lignes, titre, bas)
        if self.auto:
            self._pas()
            return touches[0]
        while True:
            self._pas()
            for k in self._evenements():
                if k in touches:
                    return k

    def _cible(self, x, y, croix=False):
        R = max(9, round(0.013 * self.h))
        x, y = round(x), round(y)
        pygame.gfxdraw.filled_circle(self.ecran, x, y, R, self.rendu.accent)
        pygame.gfxdraw.aacircle(self.ecran, x, y, R, self.rendu.accent)
        pygame.gfxdraw.filled_circle(self.ecran, x, y, max(2, R // 4), self.t["fond"])
        if croix:
            L = 3 * R
            pygame.draw.line(self.ecran, self.t["texte"], (x - L, y), (x - R - 3, y), 2)
            pygame.draw.line(self.ecran, self.t["texte"], (x + R + 3, y), (x + L, y), 2)
            pygame.draw.line(self.ecran, self.t["texte"], (x, y - L), (x, y - R - 3), 2)
            pygame.draw.line(self.ecran, self.t["texte"], (x, y + R + 3), (x, y + L), 2)

    def _fond_selection(self):
        """Découpage réel de l'interface (cases, bandes, zone morte), dessiné une fois."""
        if self.fond_selection is None:
            d = self.rendu.d
            s = pygame.Surface((self.w, self.h)).convert()
            s.fill(self.t["fond"])
            for rc in list(d.cartes) + list(d.bandes.values()):
                pygame.draw.rect(s, self.t["carte"], rc, border_radius=d.marge)
                pygame.draw.rect(s, self.t["contour"], rc, width=2, border_radius=d.marge)
            if d.a > 0 and d.b > 0:
                pygame.draw.polygon(s, self.t["morte"], d.contour_zone_morte(d.marge))
            self.fond_selection = s
        return self.fond_selection

    def _enregistrer(self):
        tr = self.tracker
        if not self.affiches:
            return
        # la mesure appartient à l'essai affiché au moment de la prise de vue
        ph, e = self.affiches[-1]
        for ph_i, e_i in reversed(self.affiches):
            if e_i.debut <= tr.now:
                ph, e = ph_i, e_i
                break
        else:
            return
        if tr.now > (e.fin or e.debut + e.duree) + 0.2:
            return
        valide = tr.last_valid is not None and tr.last_valid == tr.now
        brut = (np.asarray(tr.raw_hist[-1]) + tr.offset) if valide and tr.raw_hist else None
        # t_capture : prise de vue de l'image dont vient le regard (trackers récents) ; t_sortie : maintenant
        self.lignes.append(simulation.ligne(tr.now, ph.nom, e.index, valide, tr.gaze, brut,
                                            getattr(tr, "head_pose", None), t_capture=getattr(tr, "t_capture", None),
                                            t_sortie=time.monotonic(),
                                            diag=getattr(tr, "diag", None), paupieres=getattr(tr, "paupieres", None)))
        diag = getattr(tr, "diag", None)
        if isinstance(diag, dict) and diag.get("lmk") is not None:
            self.landmarks.append((tr.now, diag["lmk"], diag.get("bv"), diag.get("ap")))
        return self.lignes[-1]

    # --- étapes ---
    def calibrer(self):
        from ..main import afficher_consigne
        tr = self.tracker
        while True:
            tr.start_calibration()
            self._pas()
            while tr.calibrating:
                self._pas()
                for ev in pygame.event.get():
                    if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                        tr.cancel_calibration()
                        self._pas()
                        raise Arret("calibration annulée")
                self.rendu.dessiner_calibration(tr.calibration_state())
                afficher_consigne(self.rendu, getattr(tr, "calibration_hint", None))
            infos = {k: getattr(tr, k) for k in INFOS_CALIBRATION if getattr(tr, k, None) is not None}
            self.session.update(analyse.sans_prives(infos))
            message = getattr(tr, "message_calibration", None)
            if tr.calibrated:
                if getattr(tr, "calibration_a_refaire", False) and message:
                    k = self.attendre(message.split("\n"), "Calibration terminée",
                                      "C : recommencer   ·   Espace : continuer   ·   Échap : quitter",
                                      touches=(pygame.K_SPACE, pygame.K_c))
                    if k == pygame.K_c:
                        continue
                self._sauver_calibration()
                return tr.status
            lignes = message.split("\n") if message else [
                "La calibration a échoué (visage perdu, trop de clignements ?).",
                "Vérifie l'éclairage et ta position, puis recommence."]
            self.attendre(lignes, "Calibration échouée", "C : recommencer   ·   Échap : quitter", touches=(pygame.K_c,))

    def _sauver_calibration(self):
        """Écrit calibration.npz et echantillons_calibration.npz dans le dossier de la passation, et la moyenne
        de la pose / de l'ouverture des yeux pendant la calibration dans la session. Tout ce que le tracker ne
        propose pas est ignoré ; une erreur d'écriture n'interrompt pas la passation."""
        tr = self.tracker
        try:
            ech = getattr(tr, "echantillons_calibration", None)
            ech = ech() if callable(ech) else None
            if ech:
                moy = moyennes_calibration(ech)
                if moy:
                    self.session["calibration_moyennes"] = moy
            if self.dossier is None:
                return
            sauver = getattr(tr, "save_calibration", None)
            if not (callable(sauver) or ech):
                return
            Path(self.dossier).mkdir(parents=True, exist_ok=True)
            if callable(sauver):
                sauver(str(Path(self.dossier) / "calibration.npz"))
            if ech:
                np.savez_compressed(Path(self.dossier) / "echantillons_calibration.npz", **ech)
        except Exception as e:  # noqa: BLE001 : la calibration enregistrée est un plus, pas une condition du banc
            print(f"Calibration non enregistrée : {e}")

    def sauver_landmarks(self):
        """Écrit landmarks_usage.npz : landmarks utiles, bv et ap de chaque image mesurée, datés par l'instant
        de l'image (colonne t de mesures.csv). Avec la calibration, ils permettent de rejouer exactement un
        autre modèle sur la passation (eyetracker-banc --rejouer-modele). Rien sans tracker v2 ; une erreur
        d'écriture n'interrompt pas la passation."""
        if not self.landmarks or self.dossier is None:
            return
        try:
            from ..utils_v2 import LANDMARKS_UTILES
            t, lmk, bv, ap = zip(*self.landmarks)
            nan = float("nan")
            Path(self.dossier).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(Path(self.dossier) / "landmarks_usage.npz", indices=np.array(LANDMARKS_UTILES),
                                t=np.array(t, dtype=float), landmarks=np.array(lmk, dtype=np.float32),
                                bv=np.array([nan if v is None else v for v in bv], dtype=float),
                                ap=np.array([nan if v is None else v for v in ap], dtype=float))
        except Exception as e:  # noqa: BLE001 : un plus, pas une condition du banc
            print(f"Landmarks non enregistrés : {e}")

    def _recalibrer(self, cible):
        """--recal-direct : comme main.py, un point de calibration entre le centre de la case et le regard,
        pondéré par l'écart du regard au centre de la case. Sans effet si le tracker ne le propose pas."""
        tr = self.tracker
        if not (self.recal_direct and getattr(tr, "calibrated", False) and hasattr(tr, "add_calibration_point")):
            return
        if not isinstance(cible, int):          # bandes et zone morte : pas de recalibration
            return
        from .. import main
        w, h = self.w, self.h
        gx = min(max(tr.gaze[0], 0.0), 1.0) * (w - 1)
        gy = min(max(tr.gaze[1], 0.0), 1.0) * (h - 1)
        case = self.rendu.d.cartes[cible]
        poids = main.poids_recalibration((gx, gy), case)
        if poids <= 0:
            return
        a = getattr(self.cfg.avance, "recalibration_part_centre", analyse.REJEU_PART_CENTRE)
        tr.add_calibration_point(((a * case.centerx + (1 - a) * gx) / (w - 1),
                                  (a * case.centery + (1 - a) * gy) / (h - 1)), time.monotonic(), poids=poids)

    def _guide(self, x, y):
        """Repère « nez » de la phase tête : anneau creux, à viser avec le nez (pas avec les yeux)."""
        R = max(20, round(0.035 * self.h))
        x, y = round(x), round(y)
        for k in range(3):
            pygame.gfxdraw.aacircle(self.ecran, x, y, R - k, self.t["texte"])
        img = self.rendu.texte("nez", self.rendu.petit, self.t["texte_doux"])
        self.ecran.blit(img, img.get_rect(midtop=(x, min(y + R + 4, self.h - img.get_height()))))

    def _selection_directe(self, e):
        """Logique de sélection de l'application pendant l'essai : l'essai s'arrête peu après le clic."""
        grace, safe = analyse.params_selection(self.session)
        sd = analyse.SelectionDirecte(self.rendu.d, self.session.get("duree_clic", 2.0),
                                      self.session.get("delai_perte_regard", 0.5), grace, safe,
                                      self.session.get("fixation"))
        tr = self.tracker
        if tr.last_valid is not None:
            sd.amorcer(tr.last_valid, tr.gaze)
        return sd

    def phase(self, ph, k, n):
        duree = ph.duree_prevue(self.session.get("duree_clic"))
        self.attendre(ph.consigne, f"Phase {k}/{n} — {ph.titre}  (≈ {duree:.0f} s)")
        for e in ph.essais:
            e.debut, e.fin = None, None
            fin = None
            sd = None
            while fin is None or time.monotonic() < fin:
                self._pas()
                ligne = self._enregistrer()
                self._evenements()
                tr = self.tracker
                if sd is not None and tr.now >= e.debut:
                    valide = tr.last_valid is not None and tr.last_valid == tr.now
                    rb = getattr(tr, "regard_brut", None)
                    brut = rb[1] if valide and rb is not None and rb[0] == getattr(tr, "t_capture", None) else None
                    zone, clic = sd.pas(tr.now, valide, tr.gaze, brut)
                    if clic:
                        self._recalibrer(zone)  # clic déclenché : encore SELECTION_APRES s de mesures, puis essai suivant
                        fin = min(fin, time.monotonic() + protocole.SELECTION_APRES)
                        sd = None
                now = time.monotonic()
                # dessin de l'image courante
                if ph.nom == "selection":
                    self.ecran.blit(self._fond_selection(), (0, 0))
                else:
                    self.ecran.fill(self.t["fond"])
                if e.debut is not None:
                    x, y = e.position(now)
                else:
                    x, y = e.cible or protocole.position_trajectoire(e.trajectoire, 0.0)
                self._cible(x * self.w, y * self.h, croix=ph.nom == "selection")
                if ph.nom == "tete":
                    if e.guide is not None:
                        gx, gy = protocole.position_guide(e.guide, now - e.debut if e.debut is not None else 0.0)
                        self._guide(gx * self.w, gy * self.h)
                    img = self.rendu.texte("Yeux sur le point · pointe le nez vers le cercle", self.rendu.petit,
                                           self.t["texte_doux"])
                    self.ecran.blit(img, img.get_rect(midtop=(self.w // 2, self.rendu.d.marge)))
                pygame.display.flip()
                if ligne is not None:   # instant où l'image calculée avec ce regard est affichée
                    ligne["t_affiche"] = time.monotonic()
                if e.debut is None:     # première image de l'essai : c'est l'instant d'apparition réel
                    e.debut = time.monotonic()
                    fin = e.debut + e.duree
                    self.courant = (ph, e)
                    self.affiches.append((ph, e))
                    if ph.nom == "selection":
                        sd = self._selection_directe(e)
            e.fin = time.monotonic()
        self.courant = None


def _creer_tracker(args, cfg, hauteur=None):
    if args.simulation:
        return simulation.TrackerSimule(graine=int(time.time()), min_cutoff=cfg.avance.filtre_stabilite,
                                        beta=cfg.avance.filtre_reactivite,
                                        derive_y_px_min=getattr(args, "derive_y", None) or 0.0,
                                        hauteur_px=hauteur), "simulation"
    if args.souris:
        return TrackerSourisBanc(), "souris"
    from ..main import appliquer_au_tracker, creer_tracker
    tracker = creer_tracker(cfg.avance, args.v2)
    appliquer_au_tracker(tracker, cfg.avance, tracker.calibration_file)   # comme l'application : coupure verticale du filtre en v2
    return tracker, "v2" if args.v2 else "v1"


def _phases_en_texte(phases):
    if len(phases) == 1:
        return f"une seule phase ({phases[0].titre.lower()})"
    return f"{len(phases)} courtes phases"


def _etapes(texte):
    """Type argparse de --etapes : le message de lire_etapes est repris tel quel."""
    try:
        return protocole.lire_etapes(texte)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _ancrages(texte):
    """Type argparse de --ancrages : liste de nombres positifs ou nuls séparés par des virgules."""
    try:
        vals = tuple(float(v) for v in str(texte).split(",") if v.strip())
    except ValueError:
        vals = ()
    if not vals or any(not math.isfinite(v) or v < 0 for v in vals):
        raise argparse.ArgumentTypeError(f"ancrages « {texte} » : attendu des nombres ≥ 0 séparés par des "
                                         "virgules, par exemple 0,0.3,0.1")
    return vals


def _disposition(texte):
    """Type argparse de --disposition."""
    try:
        return analyse.lire_disposition(texte)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def passation(args):
    chemin = args.config or config.chercher(DOSSIER_CONFIG)
    try:
        cfg = config.charger(chemin)
    except config.ErreurConfig as e:
        print(e)
        sys.exit(1)

    pygame.init()
    pygame.display.set_caption("Eye Tracker — banc de mesure")
    ecran_ref = pygame.display.get_desktop_sizes()[0]
    if args.fenetre:
        ecran = pygame.display.set_mode(tuple(int(v) for v in cfg.ecran.taille_fenetre))
    else:
        ecran = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    w, h = ecran.get_size()

    from ..interface import Rendu
    rendu = Rendu(cfg)
    rendu.construire(ecran)
    rendu.ecran.fill(rendu.t["fond"])
    img = rendu.texte("Chargement du tracker…", rendu.petit, rendu.t["texte"])
    ecran.blit(img, img.get_rect(center=(w // 2, h // 2)))
    pygame.display.flip()

    # taille physique (ramenée à la fenêtre si elle n'occupe pas tout l'écran)
    largeur_cm, source = args.ecran_cm, "option --ecran-cm"
    if largeur_cm is None:
        edid = largeur_ecran_edid(*ecran_ref)
        if edid:
            largeur_cm, source = edid
    if largeur_cm is not None:
        largeur_cm *= w / ecran_ref[0]

    tracker, nom = _creer_tracker(args, cfg, h)
    if hasattr(tracker, "taille_ecran"):   # erreur de calibration affichée en px / degrés
        tracker.taille_ecran = (w, h)
    if hasattr(tracker, "largeur_ecran_cm"):
        tracker.largeur_ecran_cm = largeur_cm
    if not args.souris:
        pygame.mouse.set_visible(False)
    params_disp = protocole.params_disposition(cfg.ecran)
    graine = protocole.nouvelle_graine() if args.graine is None else args.graine
    etapes = None if args.etapes is None or len(args.etapes) == len(protocole.ETAPES) else args.etapes
    phases = protocole.selectionner(protocole.construire(w, h, params_disp, cfg.reglages.duree_clic, graine=graine),
                                    etapes)
    date = datetime.now()
    session = protocole.nouvelle_session(
        phases, w, h, params_disp, cfg.reglages.duree_clic, cfg.avance.delai_perte_regard, nom,
        largeur_cm=largeur_cm, source_largeur=source if largeur_cm else None, distance_cm=args.distance_cm,
        filtres=dict(min_cutoff=cfg.avance.filtre_stabilite, beta=cfg.avance.filtre_reactivite,
                     min_cutoff_y=cfg.avance.filtre_stabilite_vertical),
        date=date.strftime("%Y-%m-%d %H:%M"), graine=graine, selection=params_selection(cfg), safe=params_safe(cfg),
        fixation=params_fixation(cfg), recalibration=params_recalibration(cfg), etapes=etapes)
    recal_direct = bool(getattr(args, "recal_direct", False))
    session["recal_direct"] = recal_direct
    dossier = Path(args.sortie) / f"{date.strftime('%Y-%m-%d_%Hh%M')}_{nom}"
    enregistreur, avert_video = (None, None) if args.sans_video else video.demarrer(
        tracker, dossier, args.video, duree_s=protocole.duree_max(phases) + 180)   # + calibration et pauses
    journal = chronologie.Journal(tracker, dossier, enregistreur) if enregistreur is not None else None  # rejeu
    if journal is not None and Path(chemin).exists():
        shutil.copy(chemin, dossier / (rejeu.NOMS_CONFIG + Path(chemin).suffix))

    p = Passation(cfg, ecran, tracker, rendu, phases, auto=args.auto, session=session, dossier=dossier,
                   recal_direct=recal_direct)
    calib = "calibration " + ("≈ 80 s" if args.v2 else "≈ 45 s") if nom in ("v1", "v2") else "pas de calibration"
    try:
        p.attendre([
            "Ce banc mesure la précision et la réactivité de l'eye tracker.",
            f"Déroulé : {calib}, puis {_phases_en_texte(phases)} "
            f"(≈ {protocole.duree_totale(phases, cfg.reglages.duree_clic):.0f} s de mesures en tout),",
            "séparées par des pauses : tu reprends quand tu veux avec Espace.",
            "Installe-toi comme pour une utilisation normale, et regarde chaque point sans le quitter des yeux.",
            "Le curseur n'est pas affiché : c'est voulu, il ne faut pas le suivre."]
            + (["", avert_video] if avert_video else []),
            "Banc de mesure de l'eye tracker", "Espace : commencer   ·   Échap : quitter")
        if nom in ("v1", "v2"):
            session["calibration"] = p.calibrer()
        for k, ph in enumerate(phases, 1):
            p.phase(ph, k, len(phases))
    except Arret as e:
        session["interrompu"] = True
        print(f"Passation interrompue ({e}).")
    finally:
        tracker.close()
        if enregistreur is not None:
            session["video"] = enregistreur.arreter()
        if journal is not None:
            session["chronologie"] = journal.fermer()

    if not p.lignes:
        pygame.quit()
        print("Aucune mesure enregistrée.")
        if enregistreur is not None:
            print(f"Vidéo de la caméra : {dossier / video.FICHIER_VIDEO}")
        return
    session["phases"] = [dict(nom=ph.nom, titre=ph.titre, consigne=ph.consigne,
                              essais=[e.vers_dict() for e in ph.essais]) for ph in phases]
    analyse.enregistrer(dossier, session, p.lignes)
    p.sauver_landmarks()
    p._texte(["Analyse des mesures…"], "Terminé")
    r, u = rapport.generer(dossier, session, p.lignes, figures=not args.sans_figures)
    s = r["synthese"]
    lignes = [s["verdict"], ""] + [f"{c['critere']} : {c['valeur']} ({c['libelle']})" for c in s["criteres"]]
    lignes += ["", f"Rapport : {dossier / 'rapport.html'}"]
    try:
        p.attendre(lignes, "Résultats", "Espace ou Échap : quitter")
    except Arret:
        pass
    pygame.quit()
    afficher_resume(r, dossier)
    if not args.sans_ouvrir:
        webbrowser.open((dossier / "rapport.html").resolve().as_uri())


def afficher_resume(r, dossier):
    s = r["synthese"]
    print("\n" + s["verdict"])
    for c in s["criteres"]:
        print(f"  [{c['libelle']:>11}] {c['critere']} : {c['valeur']}")
    for c in s["conclusions"]:
        print("  - " + c)
    for c in s["limites"]:
        print("  ! " + c)
    print(f"\nRésultats : {dossier}/ (rapport.html, resultats.json, mesures.csv)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="eyetracker-banc", description="Banc de mesure de l'eye tracker.")
    ap.add_argument("config", nargs="?", help="fichier de configuration (défaut : config/config.yaml)")
    ap.add_argument("--v2", action="store_true", help="tracker v2 (modèle 3D)")
    ap.add_argument("--souris", action="store_true", help="la souris remplace le regard")
    ap.add_argument("--simulation", action="store_true", help="tracker simulé à paramètres connus")
    ap.add_argument("--ecran-cm", type=float, help="largeur physique de l'écran en cm")
    ap.add_argument("--distance-cm", type=float, help="distance œil-écran en cm")
    ap.add_argument("--sortie", default="resultats_banc", help="dossier des résultats (défaut : resultats_banc)")
    ap.add_argument("--fenetre", action="store_true", help="fenêtre au lieu du plein écran")
    ap.add_argument("--sans-figures", action="store_true", help="rapport sans figures (plus rapide)")
    ap.add_argument("--sans-ouvrir", action="store_true", help="ne pas ouvrir le rapport dans le navigateur")
    ap.add_argument("--analyser", metavar="DOSSIER", help="refaire l'analyse d'une passation enregistrée")
    ap.add_argument("--comparer", nargs="+", metavar="DOSSIER", help="comparer plusieurs passations")
    ap.add_argument("--graine", type=int, help="graine de l'ordre et du rythme des cibles (défaut : au hasard)")
    ap.add_argument("--etapes", type=_etapes, metavar="NOM[,NOM...]",
                    help="ne passer que ces étapes : fixation, poursuite, selection, tete (défaut : toutes)")
    ap.add_argument("--recal-direct", action="store_true",
                    help="sélection : appeler la vraie recalibration au clic du tracker (add_calibration_point)")
    ap.add_argument("--disposition", type=_disposition, metavar="CLE=VAL[,...]",
                    help="avec --analyser : rejouer la sélection avec une autre disposition, "
                         "par ex. grille=2x2,zone_morte=30x20 (clés : grille, zone_morte, bandes)")
    ap.add_argument("--derive-y", type=float, metavar="PX_PAR_MIN",
                    help="avec --simulation : dérive verticale lente du regard simulé vers le haut, en px/min")
    ap.add_argument("--rejouer-modele", metavar="DOSSIER",
                    help="rejouer une passation v2 avec le modèle réajusté sur sa calibration (sans et avec "
                         "ancrage de l'échelle sur la taille de l'écran) et comparer les analyses")
    ap.add_argument("--ancrages", type=_ancrages, default=(0.0, 0.3, 0.2, 0.1), metavar="S[,S...]",
                    help="avec --rejouer-modele : écarts-types relatifs de l'ancrage d'échelle à essayer "
                         "(0 = échelle libre ; défaut : 0,0.3,0.2,0.1)")
    ap.add_argument("--video", choices=sorted(video.FORMATS), default=video.FORMAT_DEFAUT,
                    help="format de la vidéo de la caméra : mjpg (défaut, ≈ 200 Mo/min en 640x480) "
                         "ou sans-perte (≈ 1 Go/min)")
    ap.add_argument("--sans-video", action="store_true", help="ne pas enregistrer la vidéo de la caméra")
    ap.add_argument("--rejouer", metavar="DOSSIER", help="rejouer un tracker sur la vidéo d'une passation (rejeu.py)")
    ap.add_argument("--v1", action="store_true", help="avec --rejouer : tracker v1 (défaut : celui de la passation)")
    ap.add_argument("--nom", help="avec --rejouer : nom du dossier de sortie rejeu_<nom> (défaut : tracker_branche)")
    ap.add_argument("--auto", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.disposition and not args.analyser:
        ap.error("--disposition s'utilise avec --analyser")
    if args.derive_y is not None and not args.simulation:
        ap.error("--derive-y s'utilise avec --simulation")

    if args.rejouer_modele:
        from . import rejeu_modele
        try:
            res = rejeu_modele.rejouer(args.rejouer_modele, args.ancrages)
        except rejeu_modele.ErreurRejeu as e:
            print(f"Rejeu impossible : {e}")
            sys.exit(1)
        print(rejeu_modele.texte(res))
        sortie = Path(args.rejouer_modele) / "rejeu_modele.json"
        sortie.write_text(json.dumps(analyse.sans_prives(res), indent=2, ensure_ascii=False, default=analyse._json))
        print(f"\nRésultats : {sortie}")
        return
    if args.analyser:
        session, lignes = analyse.charger(args.analyser)
        if args.ecran_cm:
            session["ecran"].update(largeur_cm=args.ecran_cm, source_largeur="option --ecran-cm")
        if args.distance_cm:
            session["distance_cm"] = args.distance_cm
        r, _ = rapport.generer(args.analyser, session, lignes, figures=not args.sans_figures,
                               disposition=args.disposition)
        afficher_resume(r, Path(args.analyser))
        return
    if args.rejouer:
        try:
            sortie = rejeu.rejouer(args.rejouer, "v2" if args.v2 else "v1" if args.v1 else None,
                                   chemin_config=args.config, nom=args.nom, figures=not args.sans_figures)
        except (rejeu.ErreurRejeu, config.ErreurConfig) as e:
            print(e)
            sys.exit(1)
        print(f"Rejeu : {sortie}/ (rapport.html, mesures.csv, session.json)")
        if not args.sans_ouvrir and (sortie / "rapport.html").exists():
            webbrowser.open((sortie / "rapport.html").resolve().as_uri())
        return
    if args.comparer:
        sortie = Path(args.sortie) / "comparaison.html"
        sortie.parent.mkdir(parents=True, exist_ok=True)
        rapport.comparer(args.comparer, sortie)
        print(f"Comparaison : {sortie}")
        if not args.sans_ouvrir:
            webbrowser.open(sortie.resolve().as_uri())
        return
    passation(args)


if __name__ == "__main__":
    main()
