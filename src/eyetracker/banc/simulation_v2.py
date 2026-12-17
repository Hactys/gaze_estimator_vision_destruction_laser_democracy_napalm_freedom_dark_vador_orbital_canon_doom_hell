"""Utilisateur virtuel du tracker v2 : sert à comparer les protocoles de calibration sans caméra.

Contrairement à `simulation.py` (qui simule directement un regard 2D), ce module produit des
**landmarks** MediaPipe à partir d'une tête 3D synthétique, comme les tests du v2. Les vraies classes
de calibration (`Calibration3D`, `CalibrationRiche`, `ControleDerive`) et le vrai modèle (`HeadModel`,
`GeoGazeModel`) sont donc utilisés tels quels.

Ce que l'utilisateur virtuel reproduit (paramètres tirés au hasard par utilisateur, graine fixe) :
  * œil : saccade vers chaque nouvelle cible après une latence de ~200 ms ; poursuite d'une cible
    mobile avec un gain < 1 et des saccades de rattrapage ; micro-mouvements de fixation ;
  * mesure : angles de l'œil mesurés avec un décalage (kappa), un gain propre à chaque axe (vertical
    écrasé), un effet des paupières sur le vertical (l'ouverture `ap` déplace l'iris mesuré) et une
    dérive lente inexpliquée ; landmarks lissés dans le temps (comme MediaPipe, qui retarde le regard
    de 0,1 à 0,2 s) puis bruités ; clignements (images perdues) ;
  * ouverture des yeux : plus grande au début (attention), elle se relâche avec le temps ; plus petite
    quand la consigne demande de plisser ;
  * tête : immobile à quelques dixièmes de degré près sur les cibles ; pendant la phase « tête » de
    l'ancien protocole, mouvements libres dont l'amplitude dépend de l'utilisateur (avant-arrière
    souvent négligé, comme au banc) ; avec le cercle « nez » (protocole riche, phase tête du banc),
    le nez suit le cercle avec un gain et un retard. La tête tourne autour du cou : les yeux se
    déplacent de quelques cm.

Ce qu'il ne reproduit pas (à mesurer en réel) : la fatigue, l'attention réelle portée à une cible
mobile, les erreurs de MediaPipe propres à un visage, l'éclairage.

Usage :
    PYTHONPATH=src venv/bin/python -m eyetracker.banc.simulation_v2 --n 12
    PYTHONPATH=src venv/bin/python -m eyetracker.banc.simulation_v2 --n 12 --fps 7.5 --sans-derive
"""
import argparse
import math
import time

import numpy as np

from .. import utils_v2 as v2
from ..utils import EYE_A, EYE_B
from . import protocole

LARGEUR_CM, HAUTEUR_CM = 30.0, 16.9   # fenêtre (16:9), dans le plan de la caméra
HAUT_CM = 1.0                          # bord haut de la fenêtre, sous la caméra
ECRAN_PX = (3840, 2160)                # comme l'écran du banc
IMAGE = (640, 480)
COU = np.array([0.0, 10.0, 9.0])       # pivot du cou dans le repère tête (cm : bas, arrière)


# --- géométrie ---------------------------------------------------------------------------------
def forme_tete(rng):
    """Points 3D (cm, repère tête : x droite, y bas, z arrière) des 478 landmarks + centres des globes."""
    pts = np.zeros((478, 3))
    for i in v2.RIGID_IDX:
        x, y = rng.uniform(-6, 6), rng.uniform(-8, 6)
        pts[i] = (x, y, 0.02 * (x * x + y * y) + rng.normal(0, 0.2))
    for i, x in {EYE_A["outer"]: -4.5, EYE_A["inner"]: -1.8, EYE_B["inner"]: 1.8, EYE_B["outer"]: 4.5}.items():
        pts[i] = (x, 0.0, 0.0)
    oeils = np.array([[-3.15, 0.0, v2.EYE_DEPTH_CM], [3.15, 0.0, v2.EYE_DEPTH_CM]])
    for eye, c in ((EYE_A, oeils[0]), (EYE_B, oeils[1])):
        pts[eye["top"]] = c + (0, -0.5, -1.0)
        pts[eye["bottom"]] = c + (0, 0.5, -1.0)
    return pts, oeils


def direction(th, ph):
    return np.array([math.cos(ph) * math.sin(th), math.sin(ph), -math.cos(ph) * math.cos(th)])


def angles(g):
    return math.atan2(g[0], -g[2]), math.atan2(g[1], math.hypot(g[0], g[2]))


def point_ecran(c):
    """Point (cm, repère caméra) d'une position (x, y) normalisée de la fenêtre."""
    return np.array([LARGEUR_CM * (c[0] - 0.5), HAUT_CM + HAUTEUR_CM * c[1], 0.0])


def px_par_degre(distance_cm):
    return ECRAN_PX[0] / LARGEUR_CM * distance_cm * math.tan(math.radians(1.0))


def projeter(pc, cam):
    z0 = pc[v2.RIGID_IDX, 2].mean()
    return np.column_stack([pc[:, 0] / pc[:, 2] * cam.f + cam.c[0], pc[:, 1] / pc[:, 2] * cam.f + cam.c[1],
                            (pc[:, 2] - z0) * cam.f / z0])


# --- utilisateur virtuel -------------------------------------------------------------------------
class UtilisateurVirtuel:
    """Tête, yeux et paupières d'un utilisateur, et ce que le tracker en mesure image par image.

    image(t, consigne) -> (landmarks (478, 3) ou None, bv, ap). `consigne` : dict avec
      type   : fix | pour | head | val | pause | tete_libre | tete_guidee ;
      cible  : (x, y) affichée à l'instant t, ou None (pause) ;
      nez    : (x, y) du cercle « nez » (tete_guidee), ou None ;
      plisse : la consigne demande de plisser les yeux.
    Les instants t sont absolus (s) : le relâchement des paupières et la dérive en dépendent."""

    def __init__(self, graine=0, fps=30.0, derive=True, **imposes):
        rng = np.random.default_rng(graine)
        self.rng = rng
        self.fps = float(fps)
        self.tete = forme_tete(rng)
        self.cam = v2.Camera(*IMAGE)
        d = dict(
            distance=rng.uniform(42, 55),
            kappa=np.radians(rng.normal(0, 2.0, 2)),              # décalage axe optique / visuel
            gain=np.array([rng.uniform(0.85, 1.0), rng.uniform(0.6, 0.9)]),   # gain mesuré des angles
            effet_paupiere=rng.uniform(0.8, 2.0),                 # rad de φ mesuré par unité d'ouverture
            ap0=rng.uniform(0.36, 0.40),                          # ouverture au début (attentive)
            relache=rng.uniform(0.02, 0.04),                      # perte d'ouverture une fois détendu
            tau_relache=rng.uniform(20.0, 40.0),                  # s
            plisse=rng.uniform(0.04, 0.08),                       # ouverture perdue en plissant
            derive=np.radians(rng.normal(0, [0.3, 0.8])) / 60 if derive else np.zeros(2),   # rad/s (θ, φ)
            # mise en place : décalage vertical qui suit le relâchement des paupières sans que `ap` le voie
            # (banc du 16/12 : 3 à 6° en 30 à 60 s, le plus souvent vers le haut)
            derive_cachee=(math.radians(rng.uniform(1.0, 4.0)) * (-1 if rng.random() < 0.75 else 1)
                           if derive else 0.0),
            lissage=rng.uniform(0.08, 0.18),                      # constante de temps des landmarks (s)
            latence_affichage=0.03,
            bruit_iris=0.12, bruit_lmk=0.15,                      # px (image 640x480) : ~0,4° par image
            clignements=0.25, duree_clignement=0.2,               # par s, s
            latence_saccade=rng.uniform(0.18, 0.25), duree_saccade=0.05,
            gain_poursuite=rng.uniform(0.85, 0.95), seuil_rattrapage=math.radians(0.8),
            latence_rattrapage=0.15,
            # ancienne phase « tête en mouvement » (consignes écrites) : amplitude propre à l'utilisateur
            libre=np.array([rng.uniform(3, 9), rng.uniform(2, 7), rng.uniform(0.2, 2.0)]),   # yaw °, pitch °, cm
            # cercle « nez » : gain et retard du suivi
            gain_nez=rng.uniform(0.6, 1.0), retard_nez=rng.uniform(0.25, 0.5),
        )
        d.update(imposes)
        self.p = d
        self.pos0 = np.array([0.0, HAUT_CM + HAUTEUR_CM / 2 - 1.0, d["distance"]])   # yeux face au centre
        self.regard = np.array([0.5, 0.5])   # point fixé (fraction de fenêtre)
        self.saccade = None                  # (début, fin, départ, arrivée)
        self.attente_rattrapage = None
        self.t_prec = None
        self.lmk_lisse = None
        self.clignement_jusqua = -1.0
        self.tete_pose = np.zeros(3)         # yaw, pitch (°), avance (cm) courants
        self.nez_histo = []
        self.sway = np.zeros(4)
        self._cible_prec = None
        self.cibles_affichees = []           # (t, cible) : l'œil voit la cible avec la latence d'affichage

    # --- ouverture des yeux ---
    def ouverture(self, t, plisse=False):
        p = self.p
        ap = p["ap0"] - p["relache"] * (1 - math.exp(-max(t, 0.0) / p["tau_relache"]))
        if plisse:
            ap -= p["plisse"]
        return ap + self.rng.normal(0, 0.003)

    # --- pose de la tête ---
    def _pose(self, t, dt, consigne):
        p = self.p
        a = math.exp(-dt / 1.0)
        self.sway = a * self.sway + math.sqrt(1 - a * a) * self.rng.normal(0, [0.3, 0.3, 0.1, 0.1])
        yaw, pitch, avance = self.sway[0], self.sway[1], 0.0
        lat = np.array([self.sway[2], self.sway[3], 0.0])
        typ = consigne["type"]
        if typ == "tete_libre":
            u = t
            yaw += p["libre"][0] * math.sin(2 * math.pi * 0.35 * u)
            pitch += p["libre"][1] * math.sin(2 * math.pi * 0.27 * u + 1.0)
            avance += p["libre"][2] * math.sin(2 * math.pi * 0.21 * u + 2.0)
        elif typ == "tete_guidee" and consigne.get("nez") is not None:
            self.nez_histo.append((t, consigne["nez"]))
            nez = self.nez_histo[0][1]
            for tn, pn in self.nez_histo:
                if tn <= t - p["retard_nez"]:
                    nez = pn
            self.nez_histo = [(tn, pn) for tn, pn in self.nez_histo if tn > t - 2.0]
            o = self.pos0
            g = point_ecran(nez) - o
            th, ph = angles(g / np.linalg.norm(g))
            yaw += p["gain_nez"] * math.degrees(th)
            pitch += p["gain_nez"] * math.degrees(ph)
        if typ != "tete_guidee":
            self.nez_histo = []
        # yaw, pitch : direction du visage (mêmes conventions que les angles du regard : x droite, y bas)
        rot = v2.rot_y(math.radians(-yaw)) @ v2.rot_x(math.radians(pitch))
        # rotation autour du cou : le pivot reste fixe
        pivot = self.pos0 + COU
        pos = pivot - rot @ COU + lat + np.array([0.0, 0.0, -avance])
        return rot, pos

    # --- œil ---
    def _oeil(self, t, dt, consigne):
        """Point fixé (fraction de fenêtre) : saccades vers les nouvelles cibles, poursuite des cibles
        mobiles (gain < 1, saccades de rattrapage), micro-mouvements ajoutés par l'appelant."""
        p = self.p
        cible = consigne.get("cible")
        if cible is None:
            return self.regard
        cible = np.asarray(cible, dtype=float)
        v = np.zeros(2) if self._cible_prec is None else cible - self._cible_prec
        self._cible_prec = cible
        poursuite = consigne["type"] == "pour"
        if self.saccade is not None:
            ts, te, a, b = self.saccade
            if t >= te:
                self.regard, self.saccade = b, None
            elif t >= ts:
                return a + (b - a) * (t - ts) / (te - ts)
            else:                                  # latence : la poursuite continue
                if poursuite:
                    self.regard = self.regard + p["gain_poursuite"] * v
                return self.regard
        if poursuite:
            self.regard = self.regard + p["gain_poursuite"] * v
        ecart = self._ecart_rad(cible - self.regard)
        if poursuite and ecart < math.radians(4):
            if ecart > p["seuil_rattrapage"]:      # saccade de rattrapage, visée là où sera la cible
                lat = p["latence_rattrapage"]
                arrivee = cible + v / max(dt, 1e-3) * (lat + p["duree_saccade"])
                self.saccade = (t + lat, t + lat + p["duree_saccade"], self.regard.copy(), arrivee)
        elif ecart > math.radians(0.3):
            lat = p["latence_saccade"] * self.rng.uniform(0.85, 1.2)
            arrivee = cible + (v / max(dt, 1e-3) * (lat + p["duree_saccade"]) if poursuite else 0.0)
            self.saccade = (t + lat, t + lat + p["duree_saccade"], self.regard.copy(), arrivee)
        return self.regard

    def _ecart_rad(self, d):
        return float(np.linalg.norm(np.asarray(d) * [LARGEUR_CM, HAUTEUR_CM])) / self.p["distance"]

    # --- image ---
    def image(self, t, consigne):
        p = self.p
        dt = 1 / self.fps if self.t_prec is None else max(t - self.t_prec, 1e-3)
        self.t_prec = t
        # ce que l'œil voit : la cible affichée un peu plus tôt (latence d'affichage)
        visible = dict(consigne)
        self.cibles_affichees.append((t, consigne.get("cible")))
        vue = self.cibles_affichees[0][1]
        for tc, c in self.cibles_affichees:
            if tc <= t - p["latence_affichage"]:
                vue = c
        self.cibles_affichees = [(tc, c) for tc, c in self.cibles_affichees if tc > t - 1.0]
        visible["cible"] = vue
        regard = self._oeil(t, dt, visible) + self.rng.normal(0, 0.0012, 2)   # micro-mouvements
        rot, pos = self._pose(t, dt, consigne)
        ap = self.ouverture(t, consigne.get("plisse", False))
        # angles visuels œil/tête vers le point regardé, puis angles mesurés
        oeils = self.tete[1]
        o = pos + rot @ oeils.mean(axis=0)
        g = point_ecran(regard) - o
        th_v, ph_v = angles(rot.T @ (g / np.linalg.norm(g)))
        th = p["kappa"][0] + p["gain"][0] * th_v + p["derive"][0] * t
        relache = 1 - math.exp(-max(t, 0.0) / p["tau_relache"])
        ph = (p["kappa"][1] + p["gain"][1] * ph_v + p["effet_paupiere"] * (ap - p["ap0"])
              + p["derive"][1] * t + p["derive_cachee"] * relache)
        pts = self.tete[0].copy()
        for eye, c in ((EYE_A, oeils[0]), (EYE_B, oeils[1])):
            pts[eye["iris"]] = c + v2.EYE_RADIUS_CM * direction(th, ph)
        lmk = projeter(pts @ rot.T + pos, self.cam)
        a = 1 - math.exp(-dt / p["lissage"])
        self.lmk_lisse = lmk if self.lmk_lisse is None else self.lmk_lisse + a * (lmk - self.lmk_lisse)
        bv = 2.0 * ph_v + self.rng.normal(0, 0.05)
        # clignements : images perdues
        if t < self.clignement_jusqua:
            return None, bv, ap
        if self.rng.random() < p["clignements"] * dt:
            self.clignement_jusqua = t + p["duree_clignement"]
            return None, bv, ap
        out = self.lmk_lisse.copy()
        out[:, :2] += self.rng.normal(0, p["bruit_lmk"], (len(out), 2))
        for i in (v2.IRIS_A, v2.IRIS_B):
            out[i, :2] += self.rng.normal(0, p["bruit_iris"], 2)
        return out, bv, ap


# --- passation d'une calibration ----------------------------------------------------------------
def consigne_calibration(cal, t):
    """Ce que montre une calibration (Calibration3D ou CalibrationRiche) à l'instant t."""
    cible, *_, extra = cal.etat(t)
    kind = cal.kind
    typ = {"head": "tete_guidee" if extra.get("nez") is not None or isinstance(cal, v2.CalibrationRiche)
           else "tete_libre"}.get(kind, kind)
    return dict(type=typ, cible=cible, nez=extra.get("nez"), plisse=cal.plisser_actuel)


def passer_calibration(cal, user, t0=0.0, t_max=300.0):
    """Fait passer une calibration à l'utilisateur, image par image. Retourne l'instant de fin."""
    t = t0
    while not cal.done and t < t0 + t_max:
        lmk, bv, ap = user.image(t, consigne_calibration(cal, t))
        cal.update(t, None if lmk is None else (lmk, bv, ap), user.cam)
        t += 1 / user.fps
    return t


def passer_controle(ctrl, head, user, t0):
    """Ancien contrôle de dérive (pause de 10 s puis 3 cibles)."""
    t = t0
    while not ctrl.done:
        cible = ctrl.target
        lmk, bv, ap = user.image(t, dict(type="pause" if cible is None else "fix", cible=cible or (0.5, 0.5)))
        smp = None
        if lmk is not None and not ctrl.pause:
            o = head.observe(lmk)
            if o is not None:
                o["ap"] = ap
                smp = (o, bv)
        ctrl.update(t, smp)
        t += 1 / user.fps
    return t


def _predire(head, model, lmk, bv, ap):
    o = head.observe(lmk)
    if o is None:
        return None
    o["ap"] = ap
    return model.predict(v2.stack_obs([o], [bv]))[0]


def evaluer_usage(head, model, user, t0, graine=0):
    """Phases « fixation » et « tête » du banc, juste après la calibration (sans filtre ni recalibration).

    Retourne {"fixation": exactitude moyenne (px), "fixation_y": biais vertical moyen (px),
    "tete": erreur moyenne pendant la phase tête (px), "fin": instant de fin}."""
    w, h = ECRAN_PX
    phases = protocole.construire(w, h, {"grille": [2, 2], "largeur_bandes": 7,
                                         "zone_morte": {"largeur": 30, "hauteur": 40, "aplatissement_haut": 0}},
                                  2.0, graine=graine)
    fix = next(ph for ph in phases if ph.nom == "fixation")
    t = t0
    exact, by = [], []
    for e in fix.essais:
        preds = []
        fin = t + e.duree
        while t < fin:
            lmk, bv, ap = user.image(t, dict(type="fix", cible=e.cible))
            if lmk is not None and t - (fin - e.duree) >= e.exclusion:
                p = _predire(head, model, lmk, bv, ap)
                if p is not None:
                    preds.append(p)
            t += 1 / user.fps
        if preds:
            b = (np.mean(preds, axis=0) - e.cible) * [w, h]
            exact.append(float(np.hypot(*b)))
            by.append(float(b[1]))
    # phase tête guidée du banc : yeux sur le centre, nez sur le repère
    err = []
    debut = t
    while t < debut + protocole.TETE_DUREE:
        nez = protocole.position_guide(protocole.TETE_GUIDE, t - debut)
        lmk, bv, ap = user.image(t, dict(type="tete_guidee", cible=protocole.CENTRE, nez=nez))
        if lmk is not None and t - debut >= protocole.TETE_EXCLUSION:
            p = _predire(head, model, lmk, bv, ap)
            if p is not None:
                err.append(float(np.hypot(*((p - protocole.CENTRE) * [w, h]))))
        t += 1 / user.fps
    return {"fixation": float(np.mean(exact)), "fixation_y": float(np.mean(by)),
            "tete": float(np.mean(err)) if err else float("nan"), "fin": t}


def simuler_protocole(nom, graine=0, fps=30.0, derive=True, **imposes):
    """Calibration complète d'un utilisateur virtuel avec le protocole `nom` (riche | grille), puis
    usage. Retourne un dict de résultats (durée, erreur annoncée, erreur en usage, avertissements...)."""
    import random
    random.seed(graine)   # ordre de la grille (Calibration3D mélange avec random)
    user = UtilisateurVirtuel(graine=graine, fps=fps, derive=derive, **imposes)
    cal = v2.CalibrationRiche(plisser=v2.CAL_PLISSER) if nom == "riche" else v2.Calibration3D(plisser=v2.CAL_PLISSER)
    t_fin = passer_calibration(cal, user)
    debut_fit = time.perf_counter()
    res = cal.fit(user.cam)
    duree_fit = time.perf_counter() - debut_fit
    if res is None:
        return {"protocole": nom, "echec": True}
    head, model, train, annonce, head_err, bouge = res
    t_fin += duree_fit
    w, h = ECRAN_PX
    out = {"protocole": nom, "echec": False, "graine": graine, "fps": fps,
           "duree_collecte": t_fin - duree_fit, "duree_ajustement": duree_fit,
           "annonce_px": float(np.hypot(*(np.asarray(annonce) * [w, h]))),
           "px_par_degre": px_par_degre(user.p["distance"])}
    riche = nom == "riche"
    defauts = v2.defauts_mouvement(bouge["fix"], bouge["head"], distance=not riche)
    out["avert_tete"] = any("pas assez bougé" in d for d in defauts)
    out["avert_avant_arriere"] = any("avant-arrière" in d for d in defauts)
    out["bouge_tete"] = None if bouge["head"] is None else [float(v) for v in bouge["head"]]
    if riche:
        out["retard_estime"] = cal.retard
        out["retard_vrai"] = user.p["lissage"] + user.p["latence_affichage"]
        out["biais_controle_px"] = (float(np.hypot(*(np.asarray(cal.validation["biais"]) * [w, h])))
                                    if cal.validation else float("nan"))
    else:
        ctrl = v2.ControleDerive()
        t_fin = passer_controle(ctrl, head, user, t_fin)
        b = ctrl.biais(model)
        out["biais_controle_px"] = float(np.hypot(*(b * [w, h]))) if b is not None else float("nan")
    out["duree"] = t_fin
    usage = evaluer_usage(head, model, user, t_fin + 5.0, graine=graine)
    out.update({"usage_px": usage["fixation"], "usage_y_px": usage["fixation_y"], "tete_px": usage["tete"]})
    out["ecart_px"] = abs(out["annonce_px"] - out["usage_px"])
    out["kf"] = float(model.p[v2.P_KF])
    return out


def comparer(n=8, fps=30.0, derive=True, graine0=0, protocoles=("grille", "riche"), **imposes):
    """Simule n utilisateurs avec chaque protocole (mêmes utilisateurs). Retourne {protocole: [résultats]}."""
    return {nom: [simuler_protocole(nom, graine=graine0 + k, fps=fps, derive=derive, **imposes) for k in range(n)]
            for nom in protocoles}


def resume(resultats):
    """Lignes de texte : moyennes par protocole (degrés calculés avec la distance de chaque utilisateur)."""
    lignes = [f"{'protocole':10} {'durée':>7} {'annoncé':>9} {'usage':>9} {'écart':>9} {'tête':>9} "
              f"{'avert. tête':>11} {'avant-arr.':>10} {'échecs':>6}"]
    for nom, rs in resultats.items():
        ok = [r for r in rs if not r["echec"]]
        if not ok:
            lignes.append(f"{nom:10} (tous en échec)")
            continue

        def deg(cle):
            return float(np.mean([r[cle] / r["px_par_degre"] for r in ok]))
        lignes.append(
            f"{nom:10} {np.mean([r['duree'] for r in ok]):6.1f}s {deg('annonce_px'):8.2f}° {deg('usage_px'):8.2f}° "
            f"{deg('ecart_px'):8.2f}° {deg('tete_px'):8.2f}° {sum(r['avert_tete'] for r in ok):>5}/{len(ok):<5} "
            f"{sum(r['avert_avant_arriere'] for r in ok):>4}/{len(ok):<5} {len(rs) - len(ok):>6}")
    return lignes


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compare les protocoles de calibration v2 avec des utilisateurs virtuels.")
    ap.add_argument("--n", type=int, default=8, help="nombre d'utilisateurs virtuels (défaut 8)")
    ap.add_argument("--fps", type=float, default=30.0, help="images par seconde de la caméra simulée")
    ap.add_argument("--graine", type=int, default=0)
    ap.add_argument("--sans-derive", action="store_true", help="pas de dérive lente inexpliquée du regard")
    ap.add_argument("--detail", action="store_true", help="une ligne par utilisateur")
    args = ap.parse_args(argv)
    res = comparer(args.n, args.fps, not args.sans_derive, args.graine)
    if args.detail:
        for nom, rs in res.items():
            for r in rs:
                if r["echec"]:
                    print(nom, "échec")
                    continue
                k = r["px_par_degre"]
                print(f"{nom:7} g{r['graine']:<3} durée {r['duree']:5.1f}s (ajust. {r['duree_ajustement']:.1f}s) "
                      f"annoncé {r['annonce_px'] / k:4.2f}° usage {r['usage_px'] / k:4.2f}° (y {r['usage_y_px'] / k:+5.2f}°) "
                      f"tête {r['tete_px'] / k:4.2f}° contrôle {r['biais_controle_px'] / k:4.2f}° kf {r['kf']:+.2f} "
                      f"amplitude tête {np.round(r['bouge_tete'], 1).tolist() if r['bouge_tete'] else '-'}"
                      + (f" retard {r['retard_estime'] * 1000:3.0f}/{r['retard_vrai'] * 1000:3.0f} ms"
                         if "retard_estime" in r else ""))
    print("\n".join(resume(res)))


if __name__ == "__main__":
    main()
