"""Valeur des signaux déjà enregistrés pour prédire le regard vertical (branche v2.c, hors ligne).

Trois mesures, sur les données d'une passation du banc :

1. **Fiche de chaque signal**, prise seule, sur les cibles fixes : pente (signal par pixel d'écran),
   bruit équivalent (écart-type intra-cible ramené en pixels par la pente) et erreur de linéarité
   (erreur sur la cible laissée de côté d'une droite apprise sur les autres). C'est ce que vaut le
   signal indépendamment de tout modèle.
2. **Combinaisons** de signaux, régression ridge en validation croisée « une cible laissée de côté »
   (LOGO), dans la calibration et dans la phase de fixations de la passation.
3. **Transfert** : modèle appris sur la calibration, appliqué aux fixations de la passation qui
   suit. C'est la situation réelle, avec la dérive entre les deux ; la v2 (colonne `ry`) sert de
   référence.

Données utilisées : `echantillons_calibration.npz` (landmarks des yeux et de la tête, `bv`, `ap`,
cible), `calibration.npz` (modèle de tête, pour que φ soit calculé comme pendant la passation) et
`mesures.csv` avec les colonnes de diagnostic (`phi`, `bv`, `ap`, `paupiere_g`…).

    PYTHONPATH=src python -m eyetracker.banc.vertical resultats_banc/2026-12-16_20h11_v2 [--json f]
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .. import utils_v2 as u2
from ..apparence import Ridge
from ..utils import EYE_A, EYE_B
from . import analyse

N_LANDMARKS = 478
LAMBDA = 1e-3            # ridge, par échantillon, sur des colonnes centrées réduites
POIDS_TETE = u2.HEAD_GROUP_WEIGHT
# signaux de la calibration et de la passation, dans l'ordre d'affichage
SIGNAUX_LANDMARKS = ["iris_v", "paupiere_haut", "paupiere_bas", "fl_lm", "ap_lm", "iris_haut"]
SIGNAUX_PASSATION = ["phi", "theta", "bv", "ap", "fl", "paupiere_g", "paupiere_d", "pitch", "yaw", "lum"]
# combinaisons évaluées (seules celles dont toutes les colonnes existent sont calculées)
COMBINAISONS = {
    "φ (v2)": ["phi"],
    "φ + tangage": ["phi", "pitch"],
    "bv (blendshapes)": ["bv"],
    "bv + tangage": ["bv", "pitch"],
    "φ + tangage + bv": ["phi", "pitch", "bv"],
    "φ + tangage + ap": ["phi", "pitch", "ap"],
    "φ + tangage + bv + ap": ["phi", "pitch", "bv", "ap"],
    "bv + ap + tangage": ["bv", "ap", "pitch"],
    "φ + tangage + paupières (landmarks)": ["phi", "pitch", "paupiere_haut", "paupiere_bas"],
    "iris/coins + paupières (landmarks)": ["iris_v", "paupiere_haut", "paupiere_bas", "pitch"],
    "φ + tangage + blink (blendshapes)": ["phi", "pitch", "paupiere"],
    "v2 + bv": ["ry", "bv"],
    "v2 + ap": ["ry", "ap"],
    "v2 + blink (blendshapes)": ["ry", "paupiere"],
    "v2 + bv + ap + blink": ["ry", "bv", "ap", "paupiere"],
    "tous les signaux": ["phi", "pitch", "theta", "bv", "ap", "paupiere_haut", "paupiere_bas", "iris_v",
                         "fl_lm", "paupiere"],
}


# --- Signaux tirés des landmarks ------------------------------------------------------------------
def _oeil(lmk, eye, sens):
    """Mesures d'un œil dans le repère de ses coins (unité : largeur de l'œil, v vers le bas)."""
    a, b = lmk[eye["outer"], :2], lmk[eye["inner"], :2]
    largeur = np.linalg.norm(b - a)
    if largeur < 1e-6:
        return [math.nan] * len(SIGNAUX_LANDMARKS)
    u = sens * (b - a) / largeur
    v = np.array([-u[1], u[0]])
    if v[1] < 0:
        v = -v
    c = (a + b) / 2

    def proj(i):
        return float((lmk[i, :2] - c) @ v) / largeur
    iris, haut, bas = proj(eye["iris"]), proj(eye["top"]), proj(eye["bottom"])
    contour = [proj(i) for i in eye["contour"]]
    return [iris, haut, bas, iris - (haut + bas) / 2, bas - haut, max(contour) - min(contour)]


def signaux_landmarks(lmk):
    """Signaux verticaux d'une image (tableau (478, 3) en pixels), moyenne des deux yeux :
    iris_v (iris sous la ligne des coins), paupiere_haut / paupiere_bas (position des paupières),
    fl_lm (iris par rapport au milieu des paupières), ap_lm (ouverture), iris_haut (hauteur
    apparente du contour de l'iris)."""
    a, b = _oeil(lmk, EYE_A, 1.0), _oeil(lmk, EYE_B, -1.0)
    return dict(zip(SIGNAUX_LANDMARKS, ((x + y) / 2 for x, y in zip(a, b))))


def landmarks_complets(echantillons):
    """Landmarks exportés (seulement les indices utiles) -> tableau (n, 478, 3), zéros ailleurs."""
    idx = np.asarray(echantillons["indices"])
    lm = np.asarray(echantillons["landmarks"], dtype=float)
    full = np.zeros((len(lm), N_LANDMARKS, 3))
    full[:, idx] = lm
    return full


# --- Chargement -----------------------------------------------------------------------------------
def charger_calibration(dossier):
    """Signaux des échantillons de calibration d'une passation, ou None sans
    `echantillons_calibration.npz`. Le modèle de tête est celui de `calibration.npz` s'il existe
    (φ identique à celui de la passation), sinon il est reconstruit depuis les échantillons."""
    dossier = Path(dossier)
    if not (dossier / "echantillons_calibration.npz").exists():
        return None
    e = np.load(dossier / "echantillons_calibration.npz")
    full = landmarks_complets(e)
    w, h = (int(v) for v in e["taille_image"])
    fichier = dossier / "calibration.npz"
    if fichier.exists():
        c = np.load(fichier)
        cam = u2.Camera(w, h, float(c["f_ratio"]) * w)
        tete = u2.HeadModel(c["pts"], c["eyes"], cam)
    else:
        cam = u2.Camera(w, h, float(e["f_ratio"]) * w)
        tete = u2.HeadModel.build(list(full), cam)
    garde, angles, poses, obs = [], [], [], []
    for i, lmk in enumerate(full):
        o = tete.observe(lmk)
        if o is not None:
            garde.append(i)
            obs.append(o)
            angles.append(o["ang"])
            poses.append(u2.euler_deg(o["R"])[:2])
    garde = np.array(garde, dtype=int)
    angles, poses = np.array(angles).reshape(-1, 2), np.array(poses).reshape(-1, 2)
    lms = [signaux_landmarks(full[i]) for i in garde]
    sig = {k: np.array([s[k] for s in lms]) for k in SIGNAUX_LANDMARKS}
    sig.update(theta=angles[:, 0], phi=angles[:, 1], yaw=poses[:, 0], pitch=poses[:, 1],
               bv=np.asarray(e["bv"], dtype=float)[garde], ap=np.asarray(e["ap"], dtype=float)[garde])
    ap = sig["ap"].copy()   # ouverture inconnue : la moyenne, comme Calibration3D.fit (0 si toujours absente)
    ap[~np.isfinite(ap)] = np.nanmean(ap) if np.isfinite(ap).any() else 0.0
    out = {"signaux": sig, "cible": np.asarray(e["cible"], dtype=float)[garde],
           "groupe": np.asarray(e["groupe"])[garde], "type": np.asarray(e["type"])[garde],
           "obs": u2.stack_obs(obs, sig["bv"], ap) if obs else None}
    if "vignettes" in e.files:   # passation faite avec --enregistrer-yeux
        out["vignettes"] = e["vignettes"][garde]
        out["vignettes_ok"] = e["vignettes_ok"][garde]
    return out


def modeles_v2(cal, iters=20):
    """Le modèle géométrique de la v2 (GeoGazeModel, cibles « tête » comprises, mêmes poids que la
    calibration) appris sans chaque cible fixe : {groupe: GeoGazeModel}. Calculé une fois par
    calibration (mis en cache dans `cal`)."""
    if "_modeles_v2" not in cal:
        obs, cible, groupes, types = cal["obs"], cal["cible"], cal["groupe"], cal["type"]
        poids = u2.group_weights(groupes, types)
        complet = u2.GeoGazeModel().fit(obs, cible, poids)
        modeles = {}
        for g in np.unique(groupes[types == "fix"]):
            w = poids.copy()
            w[groupes == g] = 0.0
            modeles[g] = u2.GeoGazeModel().fit(obs, cible, w, p0=complet.p.copy(), iters=iters, ap_ref=complet.ap_ref)
        cal["_modeles_v2"] = modeles
    return cal["_modeles_v2"]


def logo_v2(cal, hauteur):
    """La v2 en validation croisée sur les cibles fixes : erreurs_par_cible."""
    obs, cible, groupes = cal["obs"], cal["cible"], cal["groupe"]
    fixe = cal["type"] == "fix"
    pred = np.full(len(cible), np.nan)
    for g, m in modeles_v2(cal).items():
        test = groupes == g
        pred[test] = m.predict(u2.subset(obs, test))[:, 1]
    return erreurs_par_cible(pred[fixe], cible[fixe, 1], groupes[fixe], hauteur)


def logo_source(cal, x, hauteur, fabrique=Ridge):
    """Une autre source de φ' dans le modèle de la v2, en validation croisée sur les cibles fixes.

    Pour chaque cible laissée de côté : le modèle de la v2 appris sans elle donne l'écran, la pose et
    θ' ; on calcule (GeoGazeModel.viser) le φ' qui aurait envoyé le regard sur chaque cible
    d'apprentissage, cibles « tête » comprises ; un régresseur `fabrique()` apprend φ' depuis les
    colonnes `x` ; sa prédiction remplace φ' sur la cible de test. La compensation de la tête et
    l'horizontale restent celles de la v2. Renvoie erreurs_par_cible."""
    obs, cible, groupes, types = cal["obs"], cal["cible"], cal["groupe"], cal["type"]
    x = np.asarray(x, dtype=float).reshape(len(cible), -1)
    poids = u2.group_weights(groupes, types)
    fixe = types == "fix"
    pred = np.full(len(cible), np.nan)
    for g, m in modeles_v2(cal).items():
        test = groupes == g
        app = ~test & (poids > 0)
        _, phi_vise = u2.GeoGazeModel.viser(m.p, u2.subset(obs, app), cible[app])
        reg = fabrique().fit(x[app], phi_vise, poids[app])
        o_test = u2.subset(obs, test)
        th, _ = u2.GeoGazeModel.corriger(m.p, o_test, m.ap_ref)
        pred[test] = u2.GeoGazeModel.projeter(m.p, o_test, th, reg.predict(x[test]))[:, 1]
    return erreurs_par_cible(pred[fixe], cible[fixe, 1], groupes[fixe], hauteur)


# sources de φ' évaluées dans le modèle de la v2 (colonnes de la calibration ; « th2 »... : produits)
SOURCES_PHI = {
    "φ seul": ["phi"],
    "θ, φ, bv, ap et produits (≈ correction de la v2)": ["theta", "phi", "th2", "ph2", "thph", "bv", "ap"],
    "bv seul (blendshapes)": ["bv"],
    "ap seul (ouverture)": ["ap"],
    "paupières seules (landmarks)": ["paupiere_haut", "paupiere_bas"],
    "φ + bv": ["phi", "bv"],
    "φ + ap": ["phi", "ap"],
    "φ + paupières (landmarks)": ["phi", "paupiere_haut", "paupiere_bas"],
    "φ + bv + ap + paupières": ["phi", "bv", "ap", "paupiere_haut", "paupiere_bas"],
    "sans iris : bv + ap + paupières": ["bv", "ap", "paupiere_haut", "paupiere_bas"],
    "iris/coins + paupières (sans modèle 3D)": ["iris_v", "paupiere_haut", "paupiere_bas"],
}


def colonnes_calibration(cal, noms):
    sig = dict(cal["signaux"])
    sig.update(th2=sig["theta"] ** 2, ph2=sig["phi"] ** 2, thph=sig["theta"] * sig["phi"])
    return np.column_stack([sig[k] for k in noms])


def charger_fixations(dossier):
    """Mesures valides de la phase de fixations (après la fenêtre d'exclusion) : dict avec
    `signaux` (colonnes de diagnostic présentes, `ry` = regard brut de la v2), `cible`, `groupe`
    (index de l'essai), `t` ; ou None sans phase de fixations."""
    session, lignes = analyse.charger(dossier)
    essais = {p["nom"]: p["essais"] for p in session["phases"]}.get("fixation")
    if not essais:
        return None
    cles = ["ry", "rx"] + [k for k in SIGNAUX_PASSATION if lignes and k in lignes[0]]
    lignes_ok, cibles, groupes = [], [], []
    for e in essais:
        debut = e["debut"] + e["exclusion"]
        for li in lignes:
            if li["phase"] == "fixation" and li["essai"] == e["index"] and li["valide"] and li["t"] >= debut:
                lignes_ok.append([li[k] for k in ["t"] + cles])
                cibles.append(e["cible"])
                groupes.append(e["index"])
    tab = np.array(lignes_ok, dtype=float).reshape(-1, len(cles) + 1)
    ok = np.all(np.isfinite(tab), axis=1)
    tab = tab[ok]
    sig = dict(zip(cles, tab[:, 1:].T))
    if "paupiere_g" in sig and "paupiere_d" in sig:
        sig["paupiere"] = (sig["paupiere_g"] + sig["paupiere_d"]) / 2
    return {"signaux": sig, "cible": np.array(cibles, dtype=float).reshape(-1, 2)[ok],
            "groupe": np.array(groupes)[ok], "t": tab[:, 0], "ecran": session["ecran"]}


# --- Mesures --------------------------------------------------------------------------------------
def fiche_signal(v, cible_y, groupes, hauteur):
    """Un signal seul face à la cible verticale (fraction de hauteur), sur des cibles fixes.

    Renvoie pente (signal par pixel), r (corrélation des moyennes par cible), bruit_px (écart-type
    intra-cible médian / pente), erreur_px (|erreur| moyenne LOGO d'une droite apprise sur les autres
    cibles) et snr (écart-type des moyennes par cible / écart-type intra-cible moyen)."""
    v, y = np.asarray(v, dtype=float), np.asarray(cible_y, dtype=float) * hauteur
    ok = np.isfinite(v)
    v, y, groupes = v[ok], y[ok], np.asarray(groupes)[ok]
    gs = np.unique(groupes)
    if len(gs) < 3:
        return {"pente": math.nan, "r": math.nan, "bruit_px": math.inf, "erreur_px": math.nan, "snr": math.nan}
    moy = np.array([v[groupes == g].mean() for g in gs])
    ym = np.array([y[groupes == g].mean() for g in gs])
    intra = np.array([v[groupes == g].std() for g in gs])
    pente = np.polyfit(ym, moy, 1)[0] if len(gs) > 1 and np.ptp(ym) > 0 and np.ptp(moy) > 1e-12 else math.nan
    erreurs = []
    for i in range(len(gs)):
        m = np.arange(len(gs)) != i
        if np.ptp(ym[m]) == 0 or np.ptp(moy[m]) < 1e-12:
            continue
        a, b = np.polyfit(moy[m], ym[m], 1)
        erreurs.append(abs(a * moy[i] + b - ym[i]))
    r = float(np.corrcoef(moy, ym)[0, 1]) if len(gs) > 2 and moy.std() > 0 else math.nan
    return {"pente": float(pente), "r": r,
            "bruit_px": float(np.median(intra) / abs(pente)) if pente and math.isfinite(pente) else math.inf,
            "erreur_px": float(np.mean(erreurs)) if erreurs else math.nan,
            "snr": float(moy.std() / max(intra.mean(), 1e-12))}


def _ajuster_ridge(x, y, poids, lam=LAMBDA):
    return Ridge(lam).fit(x, y, poids).predict


def poids_groupes(groupes, types=None):
    """Poids par échantillon : chaque cible pèse 1 (POIDS_TETE pour une cible « tête »)."""
    groupes = np.asarray(groupes)
    w = np.zeros(len(groupes))
    for g in np.unique(groupes):
        m = groupes == g
        tete = types is not None and np.asarray(types)[m][0] != "fix"
        w[m] = (POIDS_TETE if tete else 1.0) / m.sum()
    return w


def erreurs_par_cible(pred, cible_y, groupes, hauteur):
    """(|biais| moyen, biais moyen, écart-type intra-cible médian), en pixels."""
    gs = np.unique(groupes)
    biais = np.array([(pred[groupes == g] - cible_y[groupes == g]).mean() for g in gs]) * hauteur
    sd = np.array([pred[groupes == g].std() for g in gs]) * hauteur
    return float(np.abs(biais).mean()), float(biais.mean()), float(np.median(sd))


def logo(x, cible_y, groupes, hauteur, poids=None, evaluer=None, lam=LAMBDA):
    """Ridge en validation croisée, une cible laissée de côté. `evaluer` : masque des échantillons
    sur lesquels les cibles sont évaluées (défaut : tous). Renvoie erreurs_par_cible."""
    x = np.asarray(x, dtype=float).reshape(len(cible_y), -1)
    poids = np.ones(len(x)) if poids is None else np.asarray(poids, dtype=float)
    evaluer = np.ones(len(x), dtype=bool) if evaluer is None else evaluer
    pred = np.full(len(x), np.nan)
    for g in np.unique(groupes[evaluer]):
        test = groupes == g
        app = ~test & (poids > 0)
        pred[test] = _ajuster_ridge(x[app], cible_y[app], poids[app], lam)(x[test])
    return erreurs_par_cible(pred[evaluer], cible_y[evaluer], groupes[evaluer], hauteur)


def transfert(cal, fix, colonnes, hauteur, lam=LAMBDA):
    """Ridge appris sur les cibles fixes de la calibration, appliqué aux fixations de la passation.
    (Les cibles « tête » demanderaient un modèle non linéaire de la tête : c'est le rôle de la v2.)"""
    fixe = cal["type"] == "fix"
    x = np.column_stack([cal["signaux"][k][fixe] for k in colonnes])
    f = _ajuster_ridge(x, cal["cible"][fixe, 1], np.ones(len(x)), lam)
    pred = f(np.column_stack([fix["signaux"][k] for k in colonnes]))
    return erreurs_par_cible(pred, fix["cible"][:, 1], fix["groupe"], hauteur)


def analyser(dossier):
    """Toutes les mesures d'une passation (dict sérialisable en JSON)."""
    fix = charger_fixations(dossier)
    cal = charger_calibration(dossier)
    if fix is None:
        raise ValueError(f"{dossier} : pas de phase de fixations")
    h = float(fix["ecran"]["h"])
    out = {"dossier": str(dossier), "hauteur_px": h, "n_fixations": int(len(fix["groupe"])),
           "n_calibration": 0 if cal is None else int(len(cal["groupe"]))}
    ref = erreurs_par_cible(fix["signaux"]["ry"], fix["cible"][:, 1], fix["groupe"], h)
    out["v2"] = {"exactitude_y": ref[0], "biais_y": ref[1], "sd_y": ref[2]}

    fiches = {"passation": {k: fiche_signal(v, fix["cible"][:, 1], fix["groupe"], h)
                            for k, v in fix["signaux"].items() if k not in ("rx",)}}
    if cal is not None:
        f = cal["type"] == "fix"
        fiches["calibration"] = {k: fiche_signal(v[f], cal["cible"][f, 1], cal["groupe"][f], h)
                                 for k, v in cal["signaux"].items()}
    out["fiches"] = fiches

    combis = {}
    for nom, cols in COMBINAISONS.items():
        r = {}
        if all(k in fix["signaux"] for k in cols):
            x = np.column_stack([fix["signaux"][k] for k in cols])
            r["logo_passation"] = logo(x, fix["cible"][:, 1], fix["groupe"], h)
        if cal is not None and all(k in cal["signaux"] for k in cols):
            x = np.column_stack([cal["signaux"][k] for k in cols])
            fixe = cal["type"] == "fix"
            r["logo_calibration"] = logo(x[fixe], cal["cible"][fixe, 1], cal["groupe"][fixe], h)
            if all(k in fix["signaux"] for k in cols):
                r["transfert"] = transfert(cal, fix, cols, h)
        if r:
            combis[nom] = r
    if cal is not None and cal["obs"] is not None:
        combis["modèle 3D de la v2 (référence)"] = {"logo_calibration": logo_v2(cal, h)}
        out["sources_phi"] = {"v2": logo_v2(cal, h)}
        for nom, cols in SOURCES_PHI.items():
            out["sources_phi"][nom] = logo_source(cal, colonnes_calibration(cal, cols), h)
    out["combinaisons"] = combis
    if cal is not None and "phi" in fix["signaux"]:
        # décalage de chaque signal entre la calibration et la passation, en pixels équivalents
        dec = {}
        f = cal["type"] == "fix"
        for k in ("phi", "bv", "ap"):
            if k in fix["signaux"]:
                pente = fiches["calibration"][k]["pente"]
                d = (fix["signaux"][k].mean() - fix["cible"][:, 1].mean() * h * pente) - \
                    (cal["signaux"][k][f].mean() - cal["cible"][f, 1].mean() * h * pente)
                dec[k] = float(d / pente) if pente else math.nan
        out["decalage_px"] = dec
    return out


def _f(v, n=0):
    return "—" if v is None or not math.isfinite(v) else f"{v:.{n}f}"


def texte(res):
    """Compte rendu Markdown d'une analyse."""
    li = [f"## {res['dossier']}", "",
          f"v2 (`ry`, regard brut) : exactitude y {_f(res['v2']['exactitude_y'])} px, "
          f"biais y {_f(res['v2']['biais_y'])} px, écart-type intra-cible {_f(res['v2']['sd_y'])} px "
          f"({res['n_fixations']} mesures de fixation, {res['n_calibration']} échantillons de calibration).", ""]
    for ou, fiches in res["fiches"].items():
        li += [f"### Signaux seuls ({ou})", "", "| Signal | r | SNR | bruit (px) | erreur LOGO (px) |",
               "| --- | --- | --- | --- | --- |"]
        for k, f in sorted(fiches.items(), key=lambda kv: kv[1]["erreur_px"] if math.isfinite(kv[1]["erreur_px"]) else 1e9):
            li.append(f"| {k} | {_f(f['r'], 2)} | {_f(f['snr'], 1)} | {_f(f['bruit_px'])} | {_f(f['erreur_px'])} |")
        li.append("")
    li += ["### Combinaisons (ridge) : exactitude y / écart-type intra-cible, px", "",
           "| Signaux | LOGO calibration | LOGO passation | calibration → passation |", "| --- | --- | --- | --- |"]
    for nom, r in res["combinaisons"].items():
        cell = [f"{_f(r[k][0])} / {_f(r[k][2])}" if k in r else "—"
                for k in ("logo_calibration", "logo_passation", "transfert")]
        li.append(f"| {nom} | " + " | ".join(cell) + " |")
    if "sources_phi" in res:
        li += ["", "### Sources de φ' dans le modèle 3D de la v2 (LOGO calibration, cibles fixes)", "",
               "| Source de φ' | exactitude y (px) | biais y (px) | écart-type intra-cible (px) |",
               "| --- | --- | --- | --- |"]
        for nom, r in res["sources_phi"].items():
            li.append(f"| {nom} | {_f(r[0])} | {_f(r[1])} | {_f(r[2])} |")
    if "decalage_px" in res:
        li += ["", "Décalage calibration → passation (pixels équivalents, négatif = vers le haut) : " +
               ", ".join(f"{k} {_f(v)}" for k, v in res["decalage_px"].items())]
    return "\n".join(li) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description="Valeur des signaux enregistrés pour le regard vertical.")
    p.add_argument("dossiers", nargs="+", help="dossiers de passation (resultats_banc/...)")
    p.add_argument("--json", help="écrit aussi les résultats bruts dans ce fichier")
    a = p.parse_args(argv)
    res = [analyser(d) for d in a.dossiers]
    for r in res:
        print(texte(r))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
