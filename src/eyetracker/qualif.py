"""Qualification du modèle de regard sur l'ensemble des calibrations : `eyetracker-qualif`.

    eyetracker-qualif                       # calibration/historique/ et resultats_banc/
    eyetracker-qualif DOSSIER|FICHIER ...   # autres sources
    eyetracker-qualif --avec-a-refaire      # garder aussi les calibrations jugées à refaire

But : mieux régler le modèle (valeurs de départ, a priori, constantes comme le champ de la caméra) à
partir des calibrations réellement obtenues, et voir de quoi dépend leur qualité.

Sources lues :
  * calibration/historique/ : l'application et le banc y archivent chaque calibration réussie
    (utils.archiver_calibration_du_tracker) : paramètres du modèle, qualité (erreur, distance,
    mouvement de la tête), caméra (nom, pilote, résolution, exposition), écran (fenêtre, bureau,
    largeur physique), système et réglages du tracker ;
  * des passations du banc (session.json), y compris les anciennes : qualité relue dans le message de
    statut, écran ; paramètres du modèle s'ils ont été enregistrés (session["modele_calibration"]) ;
  * un fichier de calibration .npz (calibration/calibration_v2.npz : paramètres seuls).

Analyses :
  1. configurations matérielles (tracker, caméra, écran) : nombre de calibrations, erreur moyenne ;
  2. par tracker, pour chaque grandeur : n, moyenne, écart-type, variance, intervalle de confiance à
     95 % de la moyenne (Student), min, médiane, max. Grandeurs : qualité de la calibration, paramètres
     nommés du modèle et, pour la v2, grandeurs physiques (gain et offset des angles de l'œil,
     inclinaison de l'écran, champ de la caméra, position des globes) ;
  3. v2 : paramètres face à leurs a priori (centrés sur 0, écart-type utils_v2.PRIOR_SIGMA), et valeurs
     de départ proposées (P0_MOYEN) ;
  4. v2 : champ horizontal équivalent de chaque caméra, face au champ supposé (utils_v2.CAM_HFOV_DEG) ;
  5. corrélations notables entre le contexte (distance, taille de la fenêtre, résolution de la caméra,
     exposition, mouvement de la tête) et la qualité ou les grandeurs physiques.

Les calibrations rechargées (banc --no-calib : déjà comptées) et les calibrations « à refaire »
(consigne non suivie, erreur élevée) sont écartées, sauf avec --avec-a-refaire pour les secondes. Une
même calibration lue deux fois (archive et passation du banc) n'est comptée qu'une fois.
"""
import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .chemins import DOSSIER_CALIBRATION, DOSSIER_HISTORIQUE, RACINE

DOSSIER_RESULTATS_BANC = RACINE / "resultats_banc"
SORTIE = DOSSIER_CALIBRATION / "qualif.json"

# Quantile à 97,5 % de la loi de Student (intervalle de confiance à 95 % de la moyenne), par degré de liberté
_STUDENT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
            10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980}
N_FIABLE = 5        # en dessous, la variance estimée est trop incertaine pour régler un a priori
N_CORRELATION = 4   # calibrations minimum pour calculer une corrélation
SEUIL_CORRELATION = 0.6
CHAMP_SUPPOSE_DEG = 60.0   # utils_v2.CAM_HFOV_DEG, pour les calibrations qui ne l'ont pas archivé

# Noms des paramètres de la v2 (voir utils_v2 : P_SCREEN, P_TH, P_PH, P_TILT, P_KF)
_BASES = ["offset", "×θ", "×φ", "×θ²", "×φ²", "×θφ", "×paupière"]
NOMS_V2 = (["écran x ← a", "écran x ← b", "écran x : constante", "écran y ← a", "écran y ← b", "écran y : constante"]
           + [f"correction θ {b}" for b in _BASES] + [f"correction φ {b}" for b in _BASES]
           + ["inclinaison écran x (rad)", "inclinaison écran y (rad)", "log facteur de focale"])
_COLONNES_V1 = ["fx", "fy", "fl", "bv", "ap", "yaw", "pitch", "hx", "hy", "hs", "fx²", "fy²", "fx·fy"]
_META_NPZ = ("format", "version", "camera", "resolution", "infos")

_RE_ERREUR = re.compile(r"erreur validee: x ([\d.]+)% y ([\d.]+)%")
_RE_TETE_V1 = re.compile(r"\| tete: yaw ([\d.]+) pitch ([\d.]+) deg")
_RE_TETE_V2 = re.compile(r"tete (fixe|en mouvement): yaw ([\d.]+) pitch ([\d.]+) deg dist ([\d.]+) cm")
_SIGMAS = ("σ yaw (°)", "σ pitch (°)", "σ distance (cm)")


# --- statistiques ---------------------------------------------------------------------------------
def quantile_student(ddl):
    """Quantile à 97,5 % de Student à ddl degrés de liberté (valeur tabulée immédiatement inférieure :
    l'intervalle est un peu large, jamais trop étroit)."""
    if ddl < 1:
        return math.nan
    return _STUDENT[max(k for k in _STUDENT if k <= ddl)] if ddl < 1000 else 1.960


def resumer(valeurs):
    """Statistiques d'une grandeur scalaire (les valeurs non finies sont ignorées) ou None si aucune."""
    v = np.asarray([x for x in valeurs if x is not None], dtype=float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return None
    sd = (0.0 if np.ptp(v) == 0 else float(v.std(ddof=1))) if n > 1 else None   # valeurs égales : 0 exact
    return {"n": n, "moyenne": float(v[0]) if np.ptp(v) == 0 else float(v.mean()), "ecart_type": sd, "variance": sd * sd if sd is not None else None,
            "ic95": quantile_student(n - 1) * sd / math.sqrt(n) if sd is not None else None,
            "min": float(v.min()), "mediane": float(np.median(v)), "max": float(v.max())}


def correlation(x, y):
    """(r de Pearson, n) sur les couples où les deux valeurs sont connues ; None si moins de
    N_CORRELATION couples ou si l'une des deux grandeurs est constante."""
    xy = np.array([(a, b) for a, b in zip(x, y) if a is not None and b is not None], dtype=float).reshape(-1, 2)
    xy = xy[np.isfinite(xy).all(axis=1)]
    if len(xy) < N_CORRELATION or np.ptp(xy[:, 0]) == 0 or np.ptp(xy[:, 1]) == 0:
        return None
    return float(np.corrcoef(xy[:, 0], xy[:, 1])[0, 1]), len(xy)


# --- lecture des sources --------------------------------------------------------------------------
def _fiche(source, tracker, date=None, statut=None):
    return {"source": str(source), "tracker": tracker, "date": date, "statut": statut, "a_refaire": False,
            "rechargee": False, "quantites": {}, "modele": None, "contexte": {}}


def quantites_du_statut(statut):
    """Erreur et mouvement de la tête relus dans le message de statut de la calibration (anciennes
    passations : ces valeurs n'étaient pas enregistrées à part)."""
    q = {}
    if not statut:
        return q
    m = _RE_ERREUR.search(statut)
    if m:
        q["erreur x (fraction de fenêtre)"], q["erreur y (fraction de fenêtre)"] = (float(g) / 100 for g in m.groups())
    m = _RE_TETE_V1.search(statut)
    if m:
        q["tête fixe : σ yaw (°)"], q["tête fixe : σ pitch (°)"] = (float(g) for g in m.groups())
    for m in _RE_TETE_V2.finditer(statut):
        for k, g in zip(_SIGMAS, m.groups()[1:]):
            q[f"tête {m.group(1)} : {k}"] = float(g)
    return q


def quantites_de_la_qualite(qualite):
    """Quantités d'une calibration archivée (infos["qualite"], voir utils.archiver_calibration_du_tracker)."""
    q = {}
    for cle, nom in (("erreur", "erreur"), ("erreur_tete_mouvement", "erreur tête en mouvement")):
        if qualite.get(cle) is not None:
            q[f"{nom} x (fraction de fenêtre)"], q[f"{nom} y (fraction de fenêtre)"] = map(float, qualite[cle])
    if qualite.get("distance_cm") is not None:
        q["distance à la caméra (cm)"] = float(qualite["distance_cm"])
    for cle, nom in (("tete_fixe", "tête fixe"), ("tete_mouvement", "tête en mouvement")):
        if qualite.get(cle) is not None:
            for k, v in zip(_SIGMAS, qualite[cle]):
                q[f"{nom} : {k}"] = float(v)
    if qualite.get("cibles_ignorees") is not None:
        q["cibles ignorées"] = float(qualite["cibles_ignorees"])
    return q


def lire_session(dossier):
    """Fiche de la calibration d'une passation du banc, ou None si elle n'en a pas (simulation, souris)."""
    dossier = Path(dossier)
    s = json.loads((dossier / "session.json").read_text())
    statut = s.get("calibration")
    if s.get("tracker") not in ("v1", "v2") or not isinstance(statut, str):
        return None
    f = _fiche(dossier, s["tracker"], s.get("date"), statut)
    f["rechargee"] = statut.startswith("rechargée")
    f["a_refaire"] = bool(s.get("calibration_a_refaire", "ATTENTION" in statut))
    f["quantites"] = quantites_du_statut(statut)
    erreur = s.get("erreur_calibration")
    if erreur is not None and len(erreur) == 2:
        f["quantites"]["erreur x (fraction de fenêtre)"], f["quantites"]["erreur y (fraction de fenêtre)"] = erreur
    if s.get("distance_calibration") is not None:
        f["quantites"]["distance à la caméra (cm)"] = s["distance_calibration"]
    if s.get("modele_calibration"):
        f["modele"] = {k: np.asarray(v, dtype=float) for k, v in s["modele_calibration"].items()}
    ecran = s.get("ecran") or {}
    f["contexte"] = {"origine": "banc", "distance_mesuree_cm": s.get("distance_cm"),
                     "ecran": {"fenetre_px": [ecran["w"], ecran["h"]] if "w" in ecran else None,
                               "largeur_cm": ecran.get("largeur_cm"), "source_largeur": ecran.get("source_largeur")},
                     "reglages": {"filtre_stabilite": (s.get("filtres") or {}).get("min_cutoff"),
                                  "filtre_reactivite": (s.get("filtres") or {}).get("beta")}}
    return f


def lire_npz(fichier):
    """Fiche d'un fichier de calibration : archive de calibration/historique/ (paramètres, qualité et
    contexte) ou fichier sauvegardé par l'application (paramètres seuls)."""
    with np.load(fichier, allow_pickle=False) as d:
        version = str(d["version"]) if "version" in d.files else "?"
        infos = json.loads(str(d["infos"])) if "infos" in d.files else {}
        modele = {k: np.asarray(d[k], dtype=float) for k in d.files if k not in _META_NPZ}
        resolution = d["resolution"].tolist() if "resolution" in d.files else None
    qualite = infos.get("qualite", {})
    f = _fiche(fichier, version, infos.get("date"), qualite.get("statut"))
    f["a_refaire"] = bool(qualite.get("a_refaire", False))
    f["quantites"] = quantites_de_la_qualite(qualite)
    f["modele"] = modele
    f["contexte"] = {k: v for k, v in infos.items() if k not in ("date", "qualite")}
    f["contexte"].setdefault("camera", {"resolution_demandee": resolution})
    return f


def collecter(sources):
    """Fiches de toutes les sources : fichiers .npz, dossiers de passation, dossiers qui contiennent des
    .npz (calibration/historique/) et/ou des passations (resultats_banc/). Une calibration lue deux
    fois (mêmes paramètres) n'est gardée qu'une fois : la première lue."""
    fiches, vus = [], set()
    for src in map(Path, sources):
        if src.is_file() and src.suffix == ".npz":
            trouvees = [lire_npz(src)]
        elif (src / "session.json").is_file():
            trouvees = [lire_session(src)]
        elif src.is_dir():
            trouvees = [lire_npz(f) for f in sorted(src.glob("*.npz"))]
            trouvees += [lire_session(d) for d in sorted(src.iterdir()) if (d / "session.json").is_file()]
        else:
            raise FileNotFoundError(f"ni archive .npz, ni passation du banc, ni dossier qui en contient : {src}")
        for f in trouvees:
            if f is None:
                continue
            if f["modele"] is not None:
                vecteur = f["modele"].get("params", f["modele"].get("w", np.zeros(0)))
                cle = (f["tracker"], tuple(np.round(vecteur, 12).ravel()))
                if cle in vus:
                    continue
                vus.add(cle)
            fiches.append(f)
    return fiches


# --- grandeurs ------------------------------------------------------------------------------------
def parametres_nommes(tracker, modele):
    """Paramètres du modèle -> {nom: valeur} (le modèle de tête « pts » de la v2, propre au visage,
    n'est pas repris)."""
    out = {}
    if tracker == "v2":
        for nom, v in zip(NOMS_V2, modele["params"]):
            out[nom] = float(v)
        for i, oeil in enumerate(("A", "B")):
            for j, axe in enumerate("xyz"):
                out[f"globe {oeil} : {axe} (cm)"] = float(modele["eyes"][i, j])
        out["f / largeur image"] = float(modele["f_ratio"])
    elif tracker == "v1":
        out["lambda ridge"] = float(modele["lam"])
        for k, nom in enumerate(_COLONNES_V1):
            out[f"poids x ← {nom}"], out[f"poids y ← {nom}"] = (float(v) for v in modele["w"][k])
        for k, nom in enumerate(_COLONNES_V1):
            out[f"moyenne de {nom}"], out[f"écart-type de {nom}"] = float(modele["mu"][k]), float(modele["sd"][k])
        out["ordonnée x"], out["ordonnée y"] = (float(v) for v in modele["ym"])
    return out


def grandeurs_physiques_v2(modele):
    """Grandeurs lisibles tirées des paramètres de la v2."""
    from .utils_v2 import N_BASIS, P_KF, P_PH, P_TH, P_TILT
    p, eyes = modele["params"], modele["eyes"]
    f_eff = float(modele["f_ratio"]) * math.exp(p[P_KF])
    return {"gain de l'angle θ de l'œil": 1 + p[P_TH + 1], "gain de l'angle φ de l'œil": 1 + p[P_PH + 2],
            "offset θ (kappa horizontal, °)": math.degrees(p[P_TH]), "offset φ (kappa vertical, °)": math.degrees(p[P_PH]),
            "effet paupière sur θ": p[P_TH + N_BASIS - 1], "effet paupière sur φ": p[P_PH + N_BASIS - 1],
            "inclinaison écran x (°)": math.degrees(p[P_TILT]), "inclinaison écran y (°)": math.degrees(p[P_TILT + 1]),
            "facteur de focale": math.exp(p[P_KF]),
            "champ horizontal équivalent (°)": math.degrees(2 * math.atan(0.5 / f_eff)),
            "écart des globes (cm)": float(np.linalg.norm(eyes[1] - eyes[0])),
            "profondeur des globes (cm)": float(eyes[:, 2].mean()), "hauteur des globes (cm)": float(eyes[:, 1].mean())}


def variables_contexte(f):
    """Variables numériques du contexte d'une calibration (None si inconnues)."""
    ctx, q = f["contexte"], f["quantites"]
    ecran, camera = ctx.get("ecran") or {}, ctx.get("camera") or {}
    fenetre, bureau = ecran.get("fenetre_px"), ecran.get("bureau_px")
    largeur_cm = ecran.get("largeur_cm")
    if largeur_cm is None and ecran.get("largeur_ecran_cm") and fenetre and bureau:
        largeur_cm = ecran["largeur_ecran_cm"] * fenetre[0] / bureau[0]
    image = camera.get("resolution_image") or camera.get("resolution_demandee")
    v = {"distance à la caméra (cm)": q.get("distance à la caméra (cm)"),
         "largeur de la fenêtre (cm)": largeur_cm,
         "largeur de la fenêtre (px)": fenetre[0] if fenetre else None,
         "hauteur de la fenêtre (px)": fenetre[1] if fenetre else None,
         "largeur de l'image caméra (px)": image[0] if image else None,
         "exposition de la caméra": camera.get("exposition")}
    for k in q:
        if k.startswith("tête"):
            v[k] = q[k]
    return v


def nom_camera(f):
    camera = f["contexte"].get("camera") or {}
    image = camera.get("resolution_image") or camera.get("resolution_demandee")
    nom = camera.get("nom") or (f"caméra {camera['index']}" if camera.get("index") is not None else "caméra inconnue")
    return nom + (f" {image[0]}×{image[1]}" if image else "")


def nom_configuration(f):
    ecran = f["contexte"].get("ecran") or {}
    taille = ecran.get("bureau_px") or ecran.get("fenetre_px")
    cm = ecran.get("largeur_ecran_cm") or ecran.get("largeur_cm")
    txt_ecran = (f"{taille[0]}×{taille[1]} px" if taille else "taille inconnue") + (f", {cm:.1f} cm" if cm else "")
    return f"{f['tracker']} · {nom_camera(f)} · écran {txt_ecran}"


# --- analyses -------------------------------------------------------------------------------------
def _resumer_dicts(dicts):
    noms = list(dict.fromkeys(k for d in dicts for k in d))
    return {k: r for k in noms if (r := resumer([d.get(k) for d in dicts])) is not None}


def comparer_a_priori(parametres):
    """v2 : moyenne et dispersion observées face aux a priori de l'ajustement (centrés sur 0).
    Liste de dicts (seulement les paramètres qui ont un a priori)."""
    from .utils_v2 import PRIOR_SIGMA
    lignes = []
    for i, nom in enumerate(NOMS_V2):
        r = parametres.get(nom)
        if r is None or not math.isfinite(PRIOR_SIGMA[i]):
            continue
        sigma = float(PRIOR_SIGMA[i])
        avis = []
        if abs(r["moyenne"]) > sigma:
            avis.append("moyenne à plus d'un σ de l'a priori : le centrer sur la moyenne")
        if r["ecart_type"] is not None and r["ecart_type"] > sigma:
            avis.append("dispersion plus large que l'a priori : l'élargir")
        lignes.append({"indice": i, "nom": nom, "moyenne": r["moyenne"], "ecart_type": r["ecart_type"],
                       "sigma_a_priori": sigma, "ecart_en_sigma": abs(r["moyenne"]) / sigma, "avis": avis})
    return lignes


def suggestion_v2(fiches):
    """Valeurs de départ proposées pour la v2 : p0 = moyenne des paramètres, σ observé par paramètre."""
    p = np.array([f["modele"]["params"] for f in fiches])
    return {"n": len(p), "p0": p.mean(axis=0).tolist(),
            "ecart_type": p.std(axis=0, ddof=1).tolist() if len(p) > 1 else None}


def configurations(fiches):
    """Calibrations regroupées par configuration matérielle (tracker, caméra, écran)."""
    groupes = defaultdict(list)
    for f in fiches:
        groupes[nom_configuration(f)].append(f)
    out = []
    for nom, fs in sorted(groupes.items()):
        dates = sorted(f["date"] for f in fs if f["date"])
        q = _resumer_dicts([f["quantites"] for f in fs])
        out.append({"configuration": nom, "n": len(fs), "premiere": dates[0] if dates else None,
                    "derniere": dates[-1] if dates else None,
                    **{cle: q[k]["moyenne"] for cle, k in (("erreur_x", "erreur x (fraction de fenêtre)"),
                                                          ("erreur_y", "erreur y (fraction de fenêtre)"),
                                                          ("distance_cm", "distance à la caméra (cm)")) if k in q}})
    return out


def cameras_v2(fiches):
    """v2 : champ horizontal équivalent de chaque caméra (calibré) face au champ supposé par le modèle."""
    groupes = defaultdict(list)
    for f in fiches:
        if f["tracker"] == "v2" and f["modele"] is not None:
            groupes[nom_camera(f)].append(f)
    out = []
    for nom, fs in sorted(groupes.items()):
        r = resumer([grandeurs_physiques_v2(f["modele"])["champ horizontal équivalent (°)"] for f in fs])
        suppose = (fs[0]["contexte"].get("reglages") or {}).get("champ_camera_suppose_deg") or CHAMP_SUPPOSE_DEG
        out.append({"camera": nom, "champ_suppose_deg": suppose, "champ_equivalent": r})
    return out


def correlations(fiches, seuil=SEUIL_CORRELATION):
    """Corrélations de Pearson entre les variables de contexte et la qualité ou les grandeurs physiques,
    |r| ≥ seuil, triées par |r| décroissant."""
    lignes = []
    for tracker in sorted({f["tracker"] for f in fiches}):
        fs = [f for f in fiches if f["tracker"] == tracker]
        if len(fs) < N_CORRELATION:
            continue
        explicatives = [variables_contexte(f) for f in fs]
        cibles = []
        for f in fs:
            c = {k: v for k, v in f["quantites"].items() if k.startswith("erreur")}
            if tracker == "v2" and f["modele"] is not None:
                c.update(grandeurs_physiques_v2(f["modele"]))
            cibles.append(c)
        noms_x = list(dict.fromkeys(k for d in explicatives for k in d))
        noms_y = list(dict.fromkeys(k for d in cibles for k in d))
        for x in noms_x:
            for y in noms_y:
                res = correlation([d.get(x) for d in explicatives], [d.get(y) for d in cibles])
                if res is not None and abs(res[0]) >= seuil:
                    lignes.append({"tracker": tracker, "variable": x, "grandeur": y, "r": res[0], "n": res[1]})
    return sorted(lignes, key=lambda li: -abs(li["r"]))


def analyser(fiches, avec_a_refaire=False, seuil=SEUIL_CORRELATION):
    """Toutes les analyses. Renvoie {"gardees", "ecartees", "configurations", "trackers", "cameras",
    "correlations"}."""
    gardees, ecartees = [], []
    for f in fiches:
        raison = ("calibration rechargée (déjà comptée)" if f["rechargee"]
                  else "calibration à refaire" if f["a_refaire"] and not avec_a_refaire else None)
        if raison:
            ecartees.append({"source": f["source"], "raison": raison})
        else:
            gardees.append(f)
    trackers = {}
    for nom in sorted({f["tracker"] for f in gardees}):
        fs = [f for f in gardees if f["tracker"] == nom]
        avec_modele = [f for f in fs if f["modele"] is not None]
        t = {"n_calibrations": len(fs), "n_modeles": len(avec_modele),
             "quantites": _resumer_dicts([f["quantites"] for f in fs]),
             "contexte": _resumer_dicts([{k: v for k, v in variables_contexte(f).items() if k not in f["quantites"]}
                                         for f in fs]),   # sans la distance ni la tête, déjà dans « quantites »
             "parametres": _resumer_dicts([parametres_nommes(nom, f["modele"]) for f in avec_modele])}
        if nom == "v2" and avec_modele:
            t["grandeurs"] = _resumer_dicts([grandeurs_physiques_v2(f["modele"]) for f in avec_modele])
            t["a_priori"] = comparer_a_priori(t["parametres"])
            t["suggestion"] = suggestion_v2(avec_modele)
        trackers[nom] = t
    return {"gardees": [f["source"] for f in gardees], "ecartees": ecartees,
            "configurations": configurations(gardees), "trackers": trackers,
            "cameras": cameras_v2(gardees), "correlations": correlations(gardees, seuil)}


# --- sortie ---------------------------------------------------------------------------------------
def _nb(x):
    return "—" if x is None else f"{x:.4g}"


def tableau(resumes):
    """Lignes de texte : une grandeur par ligne."""
    if not resumes:
        return ["  (aucune)"]
    larg = max(len(k) for k in resumes)
    lignes = [f"  {'':<{larg}}  {'n':>3}  {'moyenne':>10}  {'± IC95':>9}  {'écart-type':>10}  {'variance':>10}"
              f"  {'min':>10}  {'médiane':>10}  {'max':>10}"]
    for k, r in resumes.items():
        lignes.append(f"  {k:<{larg}}  {r['n']:>3}  {_nb(r['moyenne']):>10}  {_nb(r['ic95']):>9}  "
                      f"{_nb(r['ecart_type']):>10}  {_nb(r['variance']):>10}  {_nb(r['min']):>10}  "
                      f"{_nb(r['mediane']):>10}  {_nb(r['max']):>10}")
    return lignes


def texte(res):
    """Compte rendu lisible de analyser()."""
    out = [f"{len(res['gardees'])} calibration(s) retenue(s), {len(res['ecartees'])} écartée(s)."]
    for e in res["ecartees"]:
        out.append(f"  écartée : {Path(e['source']).name} ({e['raison']})")

    out += ["", "=== Configurations matérielles ==="]
    for c in res["configurations"]:
        erreur = (f"erreur moyenne x {100 * c['erreur_x']:.1f} % y {100 * c['erreur_y']:.1f} %"
                  if "erreur_x" in c else "erreur inconnue")
        distance = f", distance {c['distance_cm']:.0f} cm" if "distance_cm" in c else ""
        out.append(f"  {c['configuration']} : {c['n']} calibration(s), {erreur}{distance}")

    for nom, t in res["trackers"].items():
        out += ["", f"=== Tracker {nom} : {t['n_calibrations']} calibration(s), "
                    f"dont {t['n_modeles']} avec les paramètres du modèle ===", "", "Qualité de la calibration :"]
        out += tableau(t["quantites"])
        out += ["", "Contexte (caméra, écran) :"] + tableau(t["contexte"])
        if t["n_modeles"] == 0:
            out += ["", "Aucun paramètre de modèle enregistré : les prochaines calibrations seront archivées "
                        "dans calibration/historique/."]
            continue
        if t["n_modeles"] < N_FIABLE:
            out += ["", f"ATTENTION : {t['n_modeles']} modèle(s) seulement : moyennes indicatives, variances peu "
                        f"fiables (il en faut au moins {N_FIABLE})."]
        if "grandeurs" in t:
            out += ["", "Grandeurs physiques :"] + tableau(t["grandeurs"])
        out += ["", "Paramètres du modèle :"] + tableau(t["parametres"])
        if t.get("a_priori"):
            out += ["", "A priori de l'ajustement (centrés sur 0) face aux calibrations :"]
            for a in t["a_priori"]:
                avis = " ; ".join(a["avis"]) or "cohérent"
                out.append(f"  [{a['indice']:2d}] {a['nom']:<26} moyenne {_nb(a['moyenne']):>9}  σ observé "
                           f"{_nb(a['ecart_type']):>9}  σ a priori {_nb(a['sigma_a_priori']):>6}  -> {avis}")
        if "suggestion" in t:
            p0 = ", ".join(f"{v:.5g}" for v in t["suggestion"]["p0"])
            out += ["", "Valeurs de départ proposées (moyenne des calibrations, utils_v2.N_PARAMS valeurs) :",
                    f"  P0_MOYEN = np.array([{p0}])"]

    if res["cameras"]:
        out += ["", "=== Champ horizontal des caméras (v2) ==="]
        for c in res["cameras"]:
            r = c["champ_equivalent"]
            ecart = f" ± {r['ic95']:.1f}" if r["ic95"] is not None else ""
            out.append(f"  {c['camera']} : {r['moyenne']:.1f}°{ecart} (n = {r['n']}) ; supposé "
                       f"{c['champ_suppose_deg']:.0f}° (utils_v2.CAM_HFOV_DEG)")

    out += ["", "=== Corrélations notables (|r| ≥ seuil) ==="]
    if not res["correlations"]:
        out.append(f"  aucune (il faut au moins {N_CORRELATION} calibrations par tracker avec des contextes différents)")
    for c in res["correlations"]:
        out.append(f"  {c['tracker']} : {c['variable']} ~ {c['grandeur']} : r = {c['r']:+.2f} (n = {c['n']})")
    return "\n".join(out)


def sources_par_defaut():
    return [d for d in (DOSSIER_HISTORIQUE, DOSSIER_RESULTATS_BANC) if d.is_dir()]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="eyetracker-qualif",
                                 description="Analyse des calibrations : statistiques des paramètres du modèle, "
                                             "caméras, écrans, corrélations.")
    ap.add_argument("sources", nargs="*", metavar="SOURCE",
                    help="archives .npz, dossiers (calibration/historique, resultats_banc) ou passations du banc "
                         "(défaut : calibration/historique et resultats_banc)")
    ap.add_argument("--avec-a-refaire", action="store_true", help="garder aussi les calibrations jugées à refaire")
    ap.add_argument("--seuil-correlation", type=float, default=SEUIL_CORRELATION,
                    help=f"|r| minimal des corrélations affichées (défaut : {SEUIL_CORRELATION})")
    ap.add_argument("--sortie", default=str(SORTIE), help=f"fichier JSON des résultats (défaut : {SORTIE})")
    args = ap.parse_args(argv)
    sources = args.sources or sources_par_defaut()
    if not sources:
        print(f"Aucune calibration : ni {DOSSIER_HISTORIQUE} ni {DOSSIER_RESULTATS_BANC}.")
        sys.exit(1)
    try:
        res = analyser(collecter(sources), avec_a_refaire=args.avec_a_refaire, seuil=args.seuil_correlation)
    except (FileNotFoundError, ValueError, KeyError) as e:
        print(f"Lecture des calibrations impossible : {e}")
        sys.exit(1)
    print(texte(res))
    sortie = Path(args.sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"\nRésultats détaillés : {sortie}")


if __name__ == "__main__":
    main()
