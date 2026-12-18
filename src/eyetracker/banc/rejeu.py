"""Rejeu d'un tracker sur la vidéo d'une passation du banc : mêmes images, mêmes instants, mêmes cibles.

    eyetracker-banc --rejouer resultats_banc/2026-12-18_10h00_v2          # même tracker que la passation
    eyetracker-banc --rejouer DOSSIER --v1                                # un autre tracker
    eyetracker-banc --rejouer DOSSIER --nom essai_filtre                  # nom du dossier de sortie

Il faut, dans le dossier de la passation : camera.avi et camera_temps.csv (video.py), chronologie.csv et
commandes.json (chronologie.py), session.json et mesures.csv. Le résultat va dans
DOSSIER/rejeu_<nom>/ (mesures.csv, session.json, rapport) : `--analyser` et `--comparer` le lisent
comme une passation.

Conception (voir docs/FONCTIONNEMENT.md § 12.7) :
- **Le temps.** Les trackers lisent `time.monotonic()`. Pendant le rejeu, l'attribut `time` des
  modules du paquet est remplacé par une `Horloge` dont `monotonic()` rend l'instant d'origine du step
  en cours (colonne `t` de chronologie.csv), ou l'instant d'appel d'une commande. Les trackers ne
  changent pas, et le rejeu va aussi vite que le tracker calcule.
- **Les commandes** de la passation sont rejouées au début du même step, horloge à l'instant d'appel.
- **Les cibles de calibration.** Le tirage aléatoire des cibles est remplacé par les cibles
  affichées pendant la passation (`imposer_cibles`). Avant chaque step, la machine de calibration
  (idx, t0, retries) est recalée sur son état d'origine : un tracker qui garderait ou rejetterait un
  point autrement suit quand même la chronologie de la vidéo, et ne compte ses échantillons que pour la
  cible réellement affichée. Le nombre d'images recalées est rapporté.
- **Les mesures** sont prises aux mêmes images que dans la passation, avec le même `_enregistrer` que
  la passation (mêmes colonnes) ; `t_sortie` et `t_affiche` sont ceux d'origine (le rejeu ne mesure pas
  le temps de calcul).
"""
import math
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import analyse, chronologie, protocole, video

PREFIXE = "rejeu_"
NOMS_CONFIG = "config_passation"     # copie de la configuration faite au début de la passation


class ErreurRejeu(Exception):
    """Passation impossible à rejouer (fichiers absents, tracker inconnu)."""


# --- Horloge -------------------------------------------------------------------------------------
class Horloge:
    """Remplace le module `time` : monotonic() rend `t`, le reste est celui du vrai module."""

    def __init__(self, t=0.0):
        self.t = float(t)

    def monotonic(self):
        return self.t

    def __getattr__(self, nom):
        return getattr(time, nom)


def _modules_du_paquet():
    racine = __name__.split(".")[0]
    return [m for nom, m in list(sys.modules.items())
            if m is not None and (nom == racine or nom.startswith(racine + ".")) and nom != __name__]


@contextmanager
def horloge_injectee(horloge):
    """Pendant le bloc, les modules du paquet déjà importés lisent l'heure sur `horloge`. À utiliser
    seul dans le processus (le remplacement vaut pour tous les threads). Importer les trackers avant."""
    modules = [m for m in _modules_du_paquet() if getattr(m, "time", None) is time]
    for m in modules:
        m.time = horloge
    try:
        yield horloge
    finally:
        for m in modules:
            m.time = time


@contextmanager
def camera_imposee(camera):
    """Pendant le bloc, ouvrir_camera (utils, utils_v2…) rend `camera` : le tracker se construit sans webcam."""
    modules = [m for m in _modules_du_paquet() if callable(getattr(m, "ouvrir_camera", None))]
    anciens = [m.ouvrir_camera for m in modules]
    for m in modules:
        m.ouvrir_camera = lambda *a, **k: camera
    try:
        yield camera
    finally:
        for m, f in zip(modules, anciens):
            m.ouvrir_camera = f


# --- Calibration ---------------------------------------------------------------------------------
def cibles_par_calibration(chrono):
    """{numéro de calibration: {idx: (x, y)}} d'après la chronologie (cible affichée à chaque index)."""
    cibles = {}
    for li in chrono:
        if li["calibration"] and li["cal_idx"] is not None and li["cal_x"] is not None:
            cibles.setdefault(li["calibration"], {}).setdefault(int(li["cal_idx"]), (li["cal_x"], li["cal_y"]))
    return cibles


def imposer_cibles(cal, cibles):
    """Remplace les cibles tirées au hasard par celles de la passation. Reconnaît utils.Calibration
    (`targets`) et utils_v2.Calibration3D (`steps` = (cible, type)). Retourne False si la calibration
    n'a ni l'un ni l'autre (autre protocole : à ajouter ici)."""
    if cal is None or not cibles:
        return False
    if isinstance(getattr(cal, "targets", None), list):
        liste, cle = cal.targets, None
    elif isinstance(getattr(cal, "steps", None), list):
        liste, cle = cal.steps, 0
    else:
        return False
    for idx, c in cibles.items():
        if 0 <= idx < len(liste):
            liste[idx] = tuple(c) if cle is None else (tuple(c), *liste[idx][1:])
    return True


def recaler_calibration(cal, etat):
    """Met idx, t0, retries de la machine de calibration à leurs valeurs d'origine (`etat` : ligne de
    chronologie). Retourne True si quelque chose a changé."""
    change = False
    for a in chronologie.ETAT_CALIBRATION:
        v = etat.get(f"cal_{a}")
        if v is None or not hasattr(cal, a):
            continue
        if isinstance(getattr(cal, a), (int, np.integer)) and not isinstance(getattr(cal, a), bool):
            v = int(v)
        if getattr(cal, a) != v:
            setattr(cal, a, v)
            change = True
    return change


def terminer_calibration(cal):
    """La calibration d'origine s'est terminée à ce step : on amène la machine à sa fin (idx au bout)."""
    if not hasattr(cal, "idx") or not hasattr(type(cal), "done"):
        return False
    for _ in range(10000):
        if cal.done:
            return True
        cal.idx += 1
        if hasattr(cal, "cur"):
            cal.cur = []
    return cal.done


# --- Rejeu ---------------------------------------------------------------------------------------
def config_de_la_passation(dossier):
    """Copie de la configuration enregistrée au début de la passation, ou None."""
    copies = sorted(Path(dossier).glob(NOMS_CONFIG + ".*"))
    return copies[0] if copies else None


def charger_config(dossier, chemin=None):
    """(configuration, chemin) : `chemin` s'il est donné, sinon la copie de la passation si elle se
    charge, sinon la configuration courante du dépôt."""
    from .. import config
    from ..chemins import DOSSIER_CONFIG
    if chemin is not None:
        return config.charger(str(chemin)), str(chemin)
    copie = config_de_la_passation(dossier)
    if copie is not None:
        try:
            return config.charger(str(copie)), str(copie)
        except config.ErreurConfig as e:
            print(f"[REJEU] configuration de la passation illisible par ce code, configuration courante utilisée :\n{e}")
    chemin = config.chercher(DOSSIER_CONFIG)
    return config.charger(chemin), str(chemin)


def _nom_sortie(version, nom, code):
    if nom:
        brut = nom
    else:
        brut = version + (f"_{code['branche']}" if code.get("branche") and code["branche"] != "HEAD" else "")
    return PREFIXE + "".join(c if c.isalnum() or c in "-_." else "-" for c in brut)


def _essais(session):
    """{(phase, index): (Phase, Essai)} reconstruits depuis session.json."""
    out = {}
    for ph in session.get("phases", []):
        phase = protocole.Phase(ph["nom"], ph.get("titre", ""), ph.get("consigne", []))
        for d in ph.get("essais", []):
            e = protocole.Essai.depuis_dict(d)
            phase.essais.append(e)
            out[(ph["nom"], int(e.index))] = (phase, e)
    return out


def _appeler(tracker, commande):
    methode = getattr(tracker, commande["nom"], None)
    if not callable(methode):
        print(f"[REJEU] commande {commande['nom']} absente de ce tracker : ignorée")
        return False
    if commande["nom"] in ("load_calibration", "save_calibration"):
        print(f"[REJEU] commande {commande['nom']} ignorée (le rejeu ne lit ni n'écrit de fichier de calibration)")
        return False
    methode(*commande.get("args", []), **commande.get("kw", {}))
    return True


def ecart(originales, rejouees, w, h):
    """Écart entre le regard d'origine et le regard rejoué, image par image (mêmes `t`), en px."""
    par_t = {round(li["t"], 6): li for li in originales}
    d, desaccords, communes = [], 0, 0
    for li in rejouees:
        o = par_t.get(round(li["t"], 6))
        if o is None:
            continue
        communes += 1
        if bool(o["valide"]) != bool(li["valide"]):
            desaccords += 1
        elif li["valide"] and not any(math.isnan(v) for v in (o["gx"], o["gy"], li["gx"], li["gy"])):
            d.append(math.hypot((li["gx"] - o["gx"]) * w, (li["gy"] - o["gy"]) * h))
    d = np.array(d)
    return dict(images_communes=communes, validite_differente=desaccords, n=int(d.size),
                mediane_px=float(np.median(d)) if d.size else None,
                p95_px=float(np.percentile(d, 95)) if d.size else None,
                max_px=float(d.max()) if d.size else None)


def rejouer(dossier, version=None, cfg=None, chemin_config=None, nom=None, fabrique=None, rapport_html=True,
            figures=False, bavard=True):
    """Rejoue un tracker sur la vidéo de la passation `dossier`. Retourne le dossier de sortie.

    version : "v1" ou "v2" (défaut : celle de la passation). cfg : configuration (défaut : copie de la
    passation, sinon config/ du dépôt). fabrique(cfg, version) : construit le tracker (défaut :
    main.creer_tracker) ; ouvrir_camera y rend la vidéo. nom : suffixe du dossier rejeu_<nom>."""
    dossier = Path(dossier)
    manquants = [f for f in (video.FICHIER_VIDEO, video.FICHIER_TEMPS, chronologie.FICHIER_CHRONOLOGIE,
                             "session.json", "mesures.csv") if not (dossier / f).exists()]
    if manquants:
        raise ErreurRejeu(f"{dossier} : impossible de rejouer, il manque {', '.join(manquants)}"
                          + (" (passation enregistrée sans vidéo, ou avant le journal du rejeu)"
                             if chronologie.FICHIER_CHRONOLOGIE in manquants or video.FICHIER_VIDEO in manquants
                             else ""))
    session, originales = analyse.charger(dossier)
    version = version or session.get("tracker")
    if version not in ("v1", "v2"):
        raise ErreurRejeu(f"tracker {version!r} : seuls v1 et v2 se rejouent (préciser --v1 ou --v2)")
    if cfg is None:
        cfg, chemin_config = charger_config(dossier, chemin_config)
    chrono = chronologie.lire_chronologie(dossier)
    if not chrono:
        raise ErreurRejeu(f"{dossier / chronologie.FICHIER_CHRONOLOGIE} est vide")
    commandes = sorted(chronologie.lire_commandes(dossier), key=lambda c: c["pas"])
    par_lecture = {li["lecture"]: li for li in chrono}
    par_pas = {li["pas"]: li for li in chrono}
    cibles = cibles_par_calibration(chrono)
    lecture_de_t = {round(li["t"], 6): li["lecture"] for li in chrono}
    a_mesurer = {}
    for o in originales:
        lec = lecture_de_t.get(round(o["t"], 6))
        if lec is not None:
            a_mesurer[lec] = o
    essais = _essais(session)
    code = chronologie.version_code()
    infos_chrono = session.get("chronologie") or {}

    # le tracker et l'application sont importés avant de remplacer l'horloge
    from .. import main, utils, utils_v2  # noqa: F401
    from .app import INFOS_CALIBRATION, Passation
    if fabrique is None:
        def fabrique(cfg, version):
            return main.creer_tracker(cfg.avance, version == "v2")

    camera = video.CameraVideo(dossier / video.FICHIER_VIDEO)
    horloge = Horloge(chrono[0]["t"])
    stats = dict(images_video=len(camera.temps or []), images_rejouees=0, images_hors_chronologie=0,
                 commandes=0, calibrations=0, cibles_imposees=0, calibration_recalee=0,
                 calibration_terminee_de_force=0, calibration_differente=0, mesures_sans_essai=0)
    lignes, statut_calibration, infos_calibration = [], None, {}
    t0_rejeu = time.perf_counter()
    with horloge_injectee(horloge), camera_imposee(camera):
        tracker = fabrique(cfg, version)
        if hasattr(tracker, "calibration_file"):
            tracker.calibration_file = None          # jamais d'écriture dans calibration/
        if infos_chrono.get("start_time") is not None and hasattr(tracker, "start_time"):
            tracker.start_time = infos_chrono["start_time"]   # mêmes horodatages MediaPipe
        ecran = session.get("ecran", {})
        if hasattr(tracker, "taille_ecran") and ecran.get("w"):
            tracker.taille_ecran = (ecran["w"], ecran["h"])
        if hasattr(tracker, "largeur_ecran_cm"):
            tracker.largeur_ecran_cm = ecran.get("largeur_cm")
        mesureur = Passation.__new__(Passation)      # pour reprendre _enregistrer tel quel
        mesureur.tracker, mesureur.session, mesureur.lignes = tracker, session, []
        mesureur.landmarks = []
        mesureur.w, mesureur.h, mesureur.courant, mesureur.affiches = ecran.get("w"), ecran.get("h"), None, []
        k_cmd, n_cal, etait_en_calibration = 0, 0, False
        try:
            while camera.temps is not None and camera.index + 1 < len(camera.temps):
                _, lecture, _ = camera.temps[camera.index + 1]
                li = par_lecture.get(lecture)
                if li is None:          # image hors du journal (avant ou après) : on la lit sans la traiter
                    stats["images_hors_chronologie"] += 1
                    camera.read()
                    continue
                # commandes reçues avant ce step (y compris pendant des images perdues à l'enregistrement)
                while k_cmd < len(commandes) and commandes[k_cmd]["pas"] <= li["pas"]:
                    c = commandes[k_cmd]
                    k_cmd += 1
                    horloge.t = c["t"]
                    if _appeler(tracker, c):
                        stats["commandes"] += 1
                        if c["nom"] == "start_calibration":
                            n_cal += 1
                            stats["calibrations"] += 1
                            cib = cibles.get(n_cal, {})

                            def imposer(cib=cib):
                                if imposer_cibles(tracker.cal, cib):
                                    stats["cibles_imposees"] += len(cib)
                            tracker._cmds.put(imposer)       # juste après la création de la calibration
                horloge.t = li["t"]
                # la machine de calibration repart de son état d'origine après le step précédent
                cal = getattr(tracker, "cal", None)
                prec = par_pas.get(li["pas"] - 1)
                if (cal is not None and prec is not None and tracker._cmds.empty()
                        and prec["calibration"] and prec["calibration"] == n_cal):
                    stats["calibration_recalee"] += recaler_calibration(cal, prec)
                if not tracker.step():
                    break
                stats["images_rejouees"] += 1
                cal = getattr(tracker, "cal", None)
                if cal is not None and not li["calibration"] and tracker._cmds.empty():
                    # la calibration d'origine s'est terminée à ce step : celle du rejeu finit au suivant
                    stats["calibration_terminee_de_force"] += terminer_calibration(cal)
                if cal is not None or li["calibration"]:
                    etat = tracker.calibration_state() if cal is not None else None
                    cible = tuple(etat[0]) if etat else None
                    attendue = (li["cal_x"], li["cal_y"]) if li["calibration"] else None
                    if (cible is None) != (attendue is None) or (
                            cible is not None and attendue[0] is not None
                            and max(abs(cible[0] - attendue[0]), abs(cible[1] - attendue[1])) > 1e-9):
                        stats["calibration_differente"] += 1
                if etait_en_calibration and cal is None:
                    statut_calibration = getattr(tracker, "status", None)
                    infos_calibration = {k: getattr(tracker, k) for k in INFOS_CALIBRATION
                                         if getattr(tracker, k, None) is not None}
                etait_en_calibration = cal is not None
                o = a_mesurer.get(lecture)
                if o is not None:
                    pe = essais.get((o["phase"], int(o["essai"])))
                    ligne = None
                    if pe is not None:
                        mesureur.affiches, mesureur.lignes = [pe], []
                        ligne = mesureur._enregistrer()
                    if ligne is None:
                        stats["mesures_sans_essai"] += 1
                    else:
                        ligne["t_sortie"], ligne["t_affiche"] = o.get("t_sortie"), o.get("t_affiche")
                        lignes.append(ligne)
                if bavard and stats["images_rejouees"] % 500 == 0:
                    print(f"[REJEU] {stats['images_rejouees']} images ({camera.index + 1}/{stats['images_video']})")
        finally:
            tracker.close()
    duree = time.perf_counter() - t0_rejeu
    duree_video = chrono[-1]["t"] - chrono[0]["t"]

    w, h = session.get("ecran", {}).get("w") or 1, session.get("ecran", {}).get("h") or 1
    nom_sortie = _nom_sortie(version, nom, code)
    sortie = dossier / nom_sortie
    lecture_journal = {li["lecture"] for li in chrono}
    stats.update(images_journal=len(chrono),
                 images_perdues_enregistrement=len(lecture_journal - {t[1] for t in camera.temps or []}),
                 mesures_originales=len(originales), mesures_rejouees=len(lignes),
                 duree_calcul_s=round(duree, 3), duree_passation_s=round(duree_video, 3),
                 vitesse=round(duree_video / duree, 2) if duree > 0 else None)
    nouvelle = dict(session)
    if infos_calibration:
        nouvelle.update(analyse.sans_prives(infos_calibration))
    nouvelle["calibration"] = statut_calibration
    nouvelle["tracker"] = f"{version} rejoué" + (f" ({code['branche']}@{code['commit']})" if code.get("commit") else "")
    nouvelle["rejeu"] = dict(source=str(dossier), tracker=version, config=chemin_config, version_code=code,
                             version_code_passation=infos_chrono.get("version_code"),
                             date=time.strftime("%Y-%m-%d %H:%M"), **stats,
                             ecart_original=ecart(originales, lignes, w, h))
    if sortie.exists():
        shutil.rmtree(sortie)
    analyse.enregistrer(sortie, nouvelle, lignes)
    if bavard:
        r = nouvelle["rejeu"]
        e = r["ecart_original"]
        print(f"[REJEU] {version} sur {dossier.name} : {r['images_rejouees']} images en {duree:.1f} s "
              f"(×{r['vitesse'] or 0:.1f} temps réel), {len(lignes)}/{len(originales)} mesures")
        if e["mediane_px"] is not None:
            print(f"[REJEU] écart au regard d'origine : médiane {e['mediane_px']:.1f} px, p95 {e['p95_px']:.1f} px, "
                  f"max {e['max_px']:.1f} px ; validité différente sur {e['validite_differente']} images")
        if r["calibration_recalee"] or r["calibration_terminee_de_force"] or r["calibration_differente"]:
            print(f"[REJEU] calibration : {r['calibration_recalee']} image(s) recalée(s) sur la chronologie, "
                  f"{r['calibration_differente']} image(s) avec une autre cible")
        if r["images_perdues_enregistrement"]:
            print(f"[REJEU] {r['images_perdues_enregistrement']} image(s) perdue(s) à l'enregistrement : non rejouées")
    if rapport_html and lignes:
        from . import rapport
        rapport.generer(sortie, nouvelle, lignes, figures=figures)
    return sortie
