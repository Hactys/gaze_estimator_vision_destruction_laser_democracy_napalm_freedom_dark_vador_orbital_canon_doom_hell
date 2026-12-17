"""Rejouer une passation v2 avec un autre modèle de regard (hors ligne, sans caméra).

    eyetracker-banc --rejouer-modele resultats_banc/2026-12-16_20h11_v2
    eyetracker-banc --rejouer-modele DOSSIER --ancrages 0,0.3,0.2,0.1

La passation doit contenir la calibration du banc (calibration.npz, echantillons_calibration.npz) et les
mesures de diagnostic de la v2 (colonnes theta, phi, bv, ap de mesures.csv). Le modèle est réajusté sur
les échantillons de la calibration, avec chaque variante (aujourd'hui : l'ancrage de l'échelle sur la
taille physique de l'écran, voir utils_v2.echelle_fenetre), puis il prédit le regard de chaque image de
la passation. Le regard enregistré est remplacé par ce regard (le retard du filtre One Euro enregistré est
gardé : g' = g + (brut' − brut)), et l'analyse complète du banc est refaite.

Reconstruction des mesures 3D d'une image, de la plus exacte à la plus approchée :
  - « landmarks » : landmarks_usage.npz (passations récentes) : mesure refaite comme en direct ;
  - « pose » : colonnes ox, oy, roll : rotation par les angles d'Euler, position des yeux enregistrée ;
  - « approchée » : roulis moyen de la calibration, et position latérale/verticale des yeux recalculée pour
    que le modèle enregistré redonne exactement le regard brut enregistré (tout ce qui n'est pas mesuré est
    alors attribué à la position de la tête).
"""
import copy
import csv
import math
from pathlib import Path

import numpy as np

from .. import utils_v2 as v2
from . import analyse


class ErreurRejeu(Exception):
    """Passation impossible à rejouer (fichiers ou colonnes manquants) : message en français."""


# --- calibration ------------------------------------------------------------------------------------
def params_actuels(p):
    """Paramètres d'un fichier de calibration -> disposition actuelle (N_PARAMS). Un fichier d'avant le
    terme d'ouverture (base de 7 termes, 23 paramètres) reçoit des coefficients d'ouverture nuls."""
    p = np.asarray(p, dtype=float)
    if len(p) == v2.N_PARAMS:
        return p.copy()
    nb = v2.N_BASIS - 1
    if len(p) != 6 + 2 * nb + 3:
        raise ErreurRejeu(f"calibration : {len(p)} paramètres, disposition inconnue")
    q = np.zeros(v2.N_PARAMS)
    q[:6] = p[:6]
    q[v2.P_TH:v2.P_TH + nb] = p[6:6 + nb]
    q[v2.P_PH:v2.P_PH + nb] = p[6 + nb:6 + 2 * nb]
    q[v2.P_TILT:] = p[6 + 2 * nb:]
    return q


def charger_calibration(dossier):
    """(caméra, modèle de tête, modèle enregistré, Calibration3D remplie avec les échantillons)."""
    dossier = Path(dossier)
    try:
        with np.load(dossier / "calibration.npz", allow_pickle=False) as d:
            fic = {k: d[k] for k in d.files}
        with np.load(dossier / "echantillons_calibration.npz", allow_pickle=False) as d:
            ech = {k: d[k] for k in d.files}
    except FileNotFoundError as e:
        raise ErreurRejeu(f"{Path(e.filename).name} absent de {dossier} : passation sans calibration du banc") from None
    w, h = (int(v) for v in ech["taille_image"])
    cam = v2.Camera(w, h, f=float(ech["f_ratio"]) * w)
    head = v2.HeadModel(fic["pts"], fic["eyes"], cam)
    modele = v2.GeoGazeModel(params_actuels(fic["params"]), float(fic.get("ap_ref", 0.0)))
    cal = v2.Calibration3D()
    cal.plisse = {int(i) for i in ech.get("plisse", [])}   # absent des passations d'avant le 17/12 : aucune
    idx = ech["indices"]
    for lmk, bv, cible, groupe, kind, ap in zip(ech["landmarks"], ech["bv"], ech["cible"], ech["groupe"],
                                                 ech["type"], ech["ap"]):
        plein = np.zeros((478, 3))
        plein[idx] = lmk
        cal.samples.append((plein, float(bv), tuple(float(c) for c in cible), int(groupe), str(kind)))
        cal.aps.append(float(ap))
    return cam, head, modele, cal


# --- passation --------------------------------------------------------------------------------------
def _r_euler(yaw, pitch, roll):
    """Rotation tête -> caméra de angles d'Euler (degrés) donnés par utils_v2.euler_deg."""
    y, p, r = np.radians([yaw, pitch, roll])
    z = -np.array([math.sin(y) * math.cos(p), math.sin(p), -math.cos(y) * math.cos(p)])
    x0 = np.cross([0.0, 1.0, 0.0], z)
    x0 /= np.linalg.norm(x0)
    y0 = np.cross(z, x0)
    # roulis au sens de euler_deg : atan2(R[1, 0], R[0, 0]) ; on cherche l'angle a de x = cos a·x0 + sin a·y0
    tr = math.tan(r)
    a = math.atan2(-(x0[1] - tr * x0[0]), y0[1] - tr * y0[0])
    x = math.cos(a) * x0 + math.sin(a) * y0
    if abs(math.atan2(x[1], x[0]) - r) > 1.0:   # mauvaise branche (à π près)
        x = -x
    return np.stack([x, np.cross(z, x), z], axis=1)


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def observations_usage(dossier, head, modele, cal_obs):
    """Mesures 3D des images de la passation dont le regard brut a été enregistré.

    -> (indices des lignes de mesures.csv portant le regard brut de l'image, observations empilées,
        regard brut enregistré (fractions), mode de reconstruction). Le regard brut d'une ligne vient de
    l'image précédente (t_capture = t de la ligne d'avant)."""
    dossier = Path(dossier)
    with open(dossier / "mesures.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or "theta" not in rows[0]:
        raise ErreurRejeu("mesures.csv sans les colonnes de diagnostic de la v2 (theta, phi, bv, ap)")
    par_t = {}
    fic = dossier / "landmarks_usage.npz"
    if fic.exists():
        with np.load(fic, allow_pickle=False) as d:
            plein = np.zeros((478, 3))
            for t, lmk, bv, ap in zip(d["t"], d["landmarks"], d["bv"], d["ap"]):
                plein[d["indices"]] = lmk
                par_t[round(float(t), 6)] = (plein.copy(), float(bv), float(ap))
        mode = "landmarks"
    elif "ox" in rows[0] and rows[0].get("ox", "") not in ("", None):
        mode = "pose"
    else:
        mode = "approchée"
    lignes, obs, brut = [], [], []
    roll_moy = float(np.mean([v2.euler_deg(r)[2] for r in cal_obs["R"]]))
    oxy = cal_obs["O"][:, :2].mean(axis=0) / cal_obs["O"][:, 2].mean()
    for i in range(1, len(rows)):
        prec, r = rows[i - 1], rows[i]
        if r["valide"] != "1" or not np.isfinite(_f(r["rx"])) or abs(_f(r["t_capture"]) - _f(prec["t"])) > 1e-4:
            continue
        if mode == "landmarks":
            m = par_t.get(round(_f(prec["t"]), 6))
            o = head.observe(m[0]) if m is not None else None
            if o is None:
                continue
            o["bv"], o["ap"] = m[1], m[2]
        else:
            vals = [_f(prec[k]) for k in ("theta", "phi", "bv", "ap", "yaw", "pitch", "dist")]
            if not all(np.isfinite(vals)):
                continue
            th, ph, bv, ap, yaw, pitch, dist = vals
            if mode == "pose":
                ox, oy, roll = (_f(prec[k]) for k in ("ox", "oy", "roll"))
                if not all(np.isfinite([ox, oy, roll])):
                    continue
            else:
                ox, oy, roll = oxy[0] * dist, oxy[1] * dist, roll_moy
            o = {"R": _r_euler(yaw, pitch, roll), "O": np.array([ox, oy, dist]), "ang": np.array([th, ph]),
                 "bv": bv, "ap": ap}
        lignes.append(i)
        obs.append(o)
        brut.append((_f(r["rx"]), _f(r["ry"])))
    if not obs:
        raise ErreurRejeu("aucune image de la passation n'a pu être reconstruite")
    ob = v2.stack_obs(obs, [o["bv"] for o in obs], [o["ap"] for o in obs])
    brut = np.array(brut)
    if mode == "approchée":
        _resoudre_position(modele, ob, brut)
    return np.array(lignes), ob, brut, mode


def _resoudre_position(modele, ob, brut, iterations=8):
    """Position latérale et verticale des yeux (en place) pour que `modele` redonne le regard brut."""
    for _ in range(iterations):
        base = modele.predict(ob)
        jac = np.empty((len(base), 2, 2))
        for k in range(2):
            o2 = dict(ob, O=ob["O"].copy())
            o2["O"][:, k] += 0.01
            jac[:, :, k] = (modele.predict(o2) - base) / 0.01
        d = np.linalg.solve(jac, (brut - base)[:, :, None])[:, :, 0]
        ob["O"][:, :2] += np.clip(d, -2.0, 2.0)


# --- rejeu -------------------------------------------------------------------------------------------
def remplacer_regard(lignes, indices, brut_enr, brut_nouveau):
    """Copie des lignes de mesures où le regard (filtré et brut) est décalé de brut' − brut."""
    out = copy.deepcopy(lignes)
    for i, a, b in zip(indices, brut_enr, brut_nouveau):
        d = b - a
        out[i]["gx"] += d[0]
        out[i]["gy"] += d[1]
        out[i]["rx"] += d[0]
        out[i]["ry"] += d[1]
    return out


def resume(r):
    """Indicateurs principaux d'une analyse du banc (dict de analyse.analyser)."""
    f, de, t = r.get("fixation", {}), r.get("derive", {}), r.get("tete", {})
    v = (r.get("selection") or {}).get("variantes", {})

    def sel(nom):
        s = v.get(nom)
        return None if s is None else dict(n=s["n"], reussis=s["reussis"], erreurs=s["erreurs"], aucun=s["aucun"])
    return dict(exactitude=f.get("exactitude_moyenne"), exactitude_x=f.get("exactitude_x"),
                exactitude_y=f.get("exactitude_y"), biais=f.get("biais_global"),
                pente_y=(de.get("pente") or [None, None])[1], pente_y_ic95=(de.get("pente_ic95") or [None, None])[1],
                pente_y_fixations=((de.get("fixations_seules") or {}).get("pente") or [None, None])[1],
                tete_px_par_deg=[t.get("pente_yaw"), t.get("pente_pitch")], tete_erreur=t.get("erreur_moyenne"),
                selection=sel("sans"), selection_recalibration=sel("recalibration"))


def rejouer(dossier, ancrages=(0.0, 0.3, 0.2, 0.1), ouverture=(True, False)):
    """Rejoue la passation avec le modèle enregistré, puis réajusté pour chaque ancrage (0 = échelle libre),
    avec et/ou sans le terme d'ouverture des yeux (`ouverture` : valeurs à essayer ; sans ce terme, `ap` est
    ignoré, comme dans les calibrations d'avant le 16/12 au soir ou sans cibles à plisser).
    -> dict : mode de reconstruction, et pour chaque variante l'échelle du modèle et resume() de l'analyse."""
    try:
        session, lignes = analyse.charger(dossier)
    except FileNotFoundError as e:
        raise ErreurRejeu(f"{Path(e.filename).name} absent de {dossier} : ce n'est pas une passation du banc") from None
    cam, head, modele, cal = charger_calibration(dossier)
    w, h = session["ecran"]["w"], session["ecran"]["h"]
    largeur = session["ecran"].get("largeur_cm")
    cal_obs = v2.stack_obs([o for o in (head.observe(s[0]) for s in cal.samples) if o is not None], [])
    indices, ob, brut, mode = observations_usage(dossier, head, modele, cal_obs)
    physique = v2.echelle_fenetre((w, h), largeur, 1.0)

    def variante(nom, m, erreurs=None, obs=ob):
        li = remplacer_regard(lignes, indices, brut, m.predict(obs))
        res, _ = analyse.analyser(session, li)
        d = dict(nom=nom, **resume(res))
        if physique is not None:
            d["echelle_sur_physique"] = [float(m.p[0] / physique[0]), float(m.p[4] / physique[1])]
        if erreurs is not None:
            d["calibration_train"], d["calibration_lopo"] = (np.asarray(e) * [w, h] for e in erreurs)
        return d

    out = dict(dossier=str(dossier), mode=mode, n_images=int(len(indices)), variantes=[variante("enregistré", modele)])
    for avec_ap in ouverture:
        c = copy.deepcopy(cal)
        obs = ob
        c.terme_ouverture = avec_ap
        if not avec_ap:       # terme d'ouverture nul : l'ouverture d'usage est ignorée aussi
            obs = dict(ob, ap=np.zeros(len(ob["ap"])))
        for s in ancrages:
            echelle = v2.echelle_fenetre((w, h), largeur, s)
            if s and echelle is None:
                continue    # taille physique inconnue : pas d'ancrage possible
            fitted = copy.deepcopy(c).fit(cam, echelle) if echelle is not None else copy.deepcopy(c).fit(cam)
            if fitted is None:
                raise ErreurRejeu("la calibration enregistrée ne peut pas être réajustée (trop peu de cibles)")
            _, m, train, cv, _, _ = fitted
            nom = "échelle libre" if not s else f"ancrage d'échelle σ = {s:g}"
            nom += ", avec terme d'ouverture" if avec_ap else ", sans terme d'ouverture"
            out["variantes"].append(variante(nom, m, (train, cv), obs))
    return out


def _txt(v, fmt="{:.0f}"):
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else fmt.format(v)


def texte(res):
    """Tableau lisible du résultat de rejouer()."""
    lignes = [f"Rejeu du modèle : {res['dossier']} ({res['n_images']} images, reconstruction « {res['mode']} »)", ""]
    for v in res["variantes"]:
        s, sr = v.get("selection"), v.get("selection_recalibration")
        sel = "—" if s is None else f"{s['reussis']}/{s['erreurs']}/{s['aucun']} sur {s['n']}"
        selr = "—" if sr is None else f"{sr['reussis']}/{sr['erreurs']}/{sr['aucun']}"
        ech = v.get("echelle_sur_physique")
        lignes.append(f"- {v['nom']}")
        if "calibration_lopo" in v:
            lignes.append(f"    calibration : train x {_txt(v['calibration_train'][0])} y {_txt(v['calibration_train'][1])} px, "
                          f"validée x {_txt(v['calibration_lopo'][0])} y {_txt(v['calibration_lopo'][1])} px")
        if ech:
            lignes.append(f"    échelle du modèle / échelle physique : x {ech[0]:.2f}, y {ech[1]:.2f}")
        ic = v.get("pente_y_ic95") or [None, None]
        lignes.append(f"    exactitude {_txt(v['exactitude'])} px (x {_txt(v['exactitude_x'])}, y {_txt(v['exactitude_y'])}) ; "
                      f"dérive y {_txt(v['pente_y'], '{:+.0f}')} px/min [IC95 {_txt(ic[0], '{:+.0f}')} ; {_txt(ic[1], '{:+.0f}')}], "
                      f"fixations seules {_txt(v['pente_y_fixations'], '{:+.0f}')} px/min")
        tp = v.get("tete_px_par_deg") or [None, None]
        lignes.append(f"    tête : {_txt(tp[0])} / {_txt(tp[1])} px/° (lacet / tangage), erreur {_txt(v['tete_erreur'])} px ; "
                      f"sélection réussis/erreurs/aucun {sel}, avec recalibration {selr}")
    lignes += ["", "Les essais de sélection « indéterminés » (arrêtés par le clic en direct) ne sont pas comptés."]
    return "\n".join(lignes)
