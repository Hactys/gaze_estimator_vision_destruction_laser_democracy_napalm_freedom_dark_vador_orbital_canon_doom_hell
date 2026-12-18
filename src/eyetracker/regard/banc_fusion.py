"""Banc de la fusion v2 + modèle de regard : mêmes données et même calibration que l'arbitrage.

Il reprend les mesures du banc d'arbitrage (`arbitrage.mesurer_v2` et `mesurer_modele` : fichiers
`mesures_v2.npz` et `regard_NOM.npz`) et compare, sur les mêmes images de test :

1. **Images fixes** (chaque image seule, réseau à chaque image) : v2 seule, modèle seul, hybride de
   v2.f (θ de l'iris, φ du modèle) et fusions (`fusion.fusion_statique`), après la même calibration
   courte par session (`calibration.ajuster_court`, 9 points).
2. **Séquences construites** : MPIIFaceGaze n'a pas de vidéo. Pour chaque session, les images de
   test deviennent une suite de fixations de 0,8 à 1,5 s à 30 images/s. Chaque image d'une fixation
   répète le point prédit pour l'image fixe (son erreur systématique), plus un bruit d'image tiré
   des variantes perturbées de la session (bruit de capteur, décalage sous-pixel, luminosité : le
   couple (v2, modèle) d'une même variante est tiré ensemble, leur corrélation est gardée), plus,
   au choix, une dérive verticale lente de la v2. Le réseau ne donne une estimation qu'une image sur
   N. Toutes les méthodes passent par le même filtre de fixation (`fusion.FiltreFusion`, une ou deux
   sources), pour ne mesurer que l'effet de la fusion.

Limites des séquences (à rappeler avec les chiffres) : pas de mouvement réel de l'œil ni de la tête
pendant une fixation, bruit d'image simulé (pas le lissage de MediaPipe en mode vidéo), erreur
systématique figée par image, dérive de la v2 synthétique et linéaire. Elles servent à comparer les
méthodes entre elles, et surtout à mesurer ce que coûte le réseau lancé une image sur N.

Pour les vidéos du banc de rejeu (`banc-rejeu-video`) : `evaluer_trace` prend directement une trace
image par image (instant, cible, point v2, point modèle), celle qu'écrit le tracker `:fusion`
(`GazeTrackerModele.diag`), et donne les mêmes métriques sans rien simuler.
"""
import math
import time
from pathlib import Path

import numpy as np

from . import arbitrage as arb
from . import fusion as fu
from . import geometrie as geo
from .calibration import ajuster_court

K_CALIB = 9
CADENCE = 30.0                  # images/s des séquences construites
DUREE_FIXATION = (0.8, 1.5)     # s
DUREE_SEQUENCE = 120.0          # s : les images de test sont reprises dans un nouvel ordre jusqu'à cette durée
IMAGES_TRANSITION = 6           # images après une saccade comptées dans l'erreur de transition (200 ms)
N_RESEAU = (1, 2, 3, 5)
DERIVES = (0.0, 6.0)            # dérive verticale de la v2, degrés par minute
REPETITIONS = 1                 # séquences tirées par session (graines différentes)
# A priori « MPII » des écarts-types systématiques (px de l'écran du jeu, k = 9, ajustement court) :
# celui des images fixes de l'arbitrage. Ne sert qu'à la variante « a priori mesuré ».
A_PRIORI_MPII = {"v2": np.array([300.0, 300.0]), "modele": np.array([170.0, 175.0])}


# --- Préparation : calibration par session, erreurs systématiques, bruit des variantes ---------------
def _loo(lignes, idx, ang, cibles, norm, pur):
    """Erreur (px) de chaque point de calibration, la calibration refaite sans lui."""
    r = []
    for j in range(len(idx)):
        k = np.delete(np.arange(len(idx)), j)
        m = ajuster_court(arb._obs(lignes, idx[k], ang, pur), cibles[k] / norm)
        r.append(m.predict(arb._obs(lignes, idx[j:j + 1], ang, pur))[0] * norm - cibles[j])
    return np.array(r)


def preparer(dossier, nom):
    """Par session : calibration courte de la v2, du modèle `nom` et de l'hybride, prédictions sur les
    images de test, erreurs de validation croisée des points de calibration, bruit des variantes.
    Retourne une liste de dicts (une session chacun)."""
    dossier = Path(dossier)
    lignes, variantes = arb._charger(dossier / "mesures_v2.npz")
    d = np.load(dossier / f"regard_{nom}.npz")
    g, gv = d["g"], d["gv"]
    angs = {"v2": arb.angles_methode(lignes, None, "v2"), "modele": arb.angles_methode(lignes, g, "modele"),
            "hybride": arb.angles_methode(lignes, g, "hybride")}
    purs = {"v2": False, "modele": True, "hybride": False}
    v2_var = np.array([v["ang"] for v in variantes], float).reshape(-1, 2)
    mv = np.full((len(variantes), 2), np.nan)
    for j, v in enumerate(variantes):
        if np.isfinite(gv[j, 0]):
            mv[j] = geo.angles_tete(gv[j], v["R"])
    var_par_i = {}
    for j, v in enumerate(variantes):
        var_par_i.setdefault(v["i"], []).append(j)

    groupes = {}
    for i, l in enumerate(lignes):
        if l["ok"] and all(np.all(np.isfinite(a[i])) for a in angs.values()):
            groupes.setdefault(l["groupe"], []).append(i)
    sessions = []
    for nom_g, idx in groupes.items():
        if len(idx) < max(arb.MIN_SESSION, K_CALIB + 5):
            continue
        idx = np.array(idx)
        norm = np.asarray(lignes[idx[0]]["ecran"]["taille_px"], float)
        cibles = np.array([lignes[i]["cible_px"] for i in idx])
        cal = arb.choisir_calibration(cibles, K_CALIB)
        test = np.setdiff1d(np.arange(len(idx)), cal)
        s = {"groupe": nom_g, "lignes": [lignes[i] for i in idx[test]], "cibles": cibles[test], "norm": norm,
             "pred": {}, "loo": {}, "modeles": {}}
        try:
            for m, ang in angs.items():
                mod = ajuster_court(arb._obs(lignes, idx[cal], ang, purs[m]), cibles[cal] / norm)
                s["modeles"][m] = mod
                s["pred"][m] = mod.predict(arb._obs(lignes, idx[test], ang, purs[m])) * norm
                if m != "hybride":
                    s["loo"][m] = _loo(lignes, idx[cal], ang, cibles[cal], norm, purs[m])
        except (np.linalg.LinAlgError, ValueError):
            continue
        # bruit d'image : écarts des variantes à leur moyenne (v2 et modèle tirés ensemble)
        ecarts = []
        for i in idx:
            js = [j for j in var_par_i.get(i, []) if np.all(np.isfinite(v2_var[j])) and np.all(np.isfinite(mv[j]))]
            if len(js) < 3:
                continue
            pv = s["modeles"]["v2"].predict(_obs_variantes(variantes, js, v2_var, False)) * norm
            pm = s["modeles"]["modele"].predict(_obs_variantes(variantes, js, mv, True)) * norm
            c = math.sqrt(len(js) / (len(js) - 1))   # écart à la moyenne de n tirages : variance × (n-1)/n
            ecarts += list(np.stack([pv - pv.mean(axis=0), pm - pm.mean(axis=0)], axis=1) * c)
        s["bruit"] = np.array(ecarts).reshape(-1, 2, 2)   # (K, source, axe)
        sessions.append(s)
    return sessions


def _obs_variantes(variantes, js, ang, pur):
    return {"O": np.array([variantes[j]["O"] for j in js]), "R": np.array([variantes[j]["R"] for j in js]),
            "ang": np.asarray(ang, float)[js],
            "bv": np.zeros(len(js)) if pur else np.array([variantes[j]["bv"] for j in js], float),
            "ap": np.zeros(len(js)) if pur else np.array([variantes[j]["ap"] for j in js], float)}


def parametres(s, sessions, mode="commun"):
    """(sys, bruit) de la fusion pour la session s, tels que le tracker les apprendrait.

    mode : "brut" (validation croisée seule), "commun" (rétrécie vers la moyenne des deux sources) ou
    "mpii" (rétrécie vers A_PRIORI_MPII). Le bruit vient des variantes de la session (toutes les
    sessions si elle n'en a pas assez)."""
    b = s["bruit"] if len(s["bruit"]) >= 8 else np.concatenate([t["bruit"] for t in sessions])
    bruit = {"v2": fu.ecart_type_robuste(b[:, 0]), "modele": fu.ecart_type_robuste(b[:, 1])}
    brut = {m: fu.ecarts_types(s["loo"][m], bruit[m])[0] for m in ("v2", "modele")}
    if mode == "brut":
        return brut, bruit
    if mode == "commun":
        ap = fu.a_priori_commun(brut["v2"], brut["modele"])
        return {m: fu.ecarts_types(s["loo"][m], bruit[m], ap)[0] for m in ("v2", "modele")}, bruit
    return {m: fu.ecarts_types(s["loo"][m], bruit[m], A_PRIORI_MPII[m])[0] for m in ("v2", "modele")}, bruit


# --- Métriques ------------------------------------------------------------------------------------
def erreurs_deg(ligne, pred_px):
    """Écarts (horizontal, vertical) en degrés de points prédits (N, 2) à la cible d'une image."""
    from .donnees import ecran_vers_camera
    fc, cible = ligne["regard_3d"]
    p3 = ecran_vers_camera(ligne["ecran"], pred_px)
    dh, dv = geo.ecarts_h_v(p3 - np.asarray(fc), np.asarray(cible) - np.asarray(fc))
    return np.atleast_1d(dh), np.atleast_1d(dv)


def px_par_degre_vertical(ligne):
    """px de l'écran par degré, vu du visage, en vertical (pour exprimer une dérive en °/min)."""
    fc, cible = ligne["regard_3d"]
    dist = np.linalg.norm(np.asarray(cible) - np.asarray(fc))
    e = ligne["ecran"]
    mm_par_px = e["taille_mm"][1] / e["taille_px"][1]
    return dist * math.tan(math.radians(1.0)) / mm_par_px


def _resume(dh, dv):
    dh, dv = np.asarray(dh, float), np.asarray(dv, float)
    return {"h_deg": float(np.mean(np.abs(dh))), "v_deg": float(np.mean(np.abs(dv))),
            "tot_deg": float(np.mean(np.hypot(dh, dv)))}


# --- 1. Images fixes ------------------------------------------------------------------------------
def evaluer_statique(sessions):
    """Erreurs moyennes (deg, px) image par image, réseau à chaque image."""
    methodes = {"v2": lambda s: s["pred"]["v2"], "modele": lambda s: s["pred"]["modele"],
                "hybride": lambda s: s["pred"]["hybride"]}
    for mode in ("brut", "commun", "mpii"):
        methodes[f"fusion ({mode})"] = (lambda s, mode=mode: fu.fusion_statique(
            s["pred"]["v2"], s["pred"]["modele"], *parametres(s, sessions, mode)))
    methodes["moyenne 50/50"] = lambda s: (s["pred"]["v2"] + s["pred"]["modele"]) / 2
    out = {}
    for nom, f in methodes.items():
        dh, dv, px = [], [], []
        for s in sessions:
            p = f(s)
            px.append(np.abs(p - s["cibles"]))
            for l, q in zip(s["lignes"], p):
                a, b = erreurs_deg(l, q[None])
                dh.append(a[0])
                dv.append(b[0])
        px = np.vstack(px)
        out[nom] = dict(_resume(dh, dv), x_px=float(px[:, 0].mean()), y_px=float(px[:, 1].mean()))
    return out


# --- 2. Séquences construites ---------------------------------------------------------------------
def construire_sequence(s, rng, derive_deg_min=0.0, cadence=CADENCE):
    """Séquence d'une session : liste de fixations (index de l'image de test, nombre d'images), et pour
    chaque image (t, index de fixation, mesure v2, mesure modèle) en px. La dérive (verticale, vers
    le haut de l'écran) s'ajoute à la v2 depuis t = 0 (fin de la calibration)."""
    tours = max(1, int(math.ceil(DUREE_SEQUENCE / (np.mean(DUREE_FIXATION) * len(s["lignes"])))))
    ordre = np.concatenate([rng.permutation(len(s["lignes"])) for _ in range(tours)])
    bruit = s["bruit"] if len(s["bruit"]) else np.zeros((1, 2, 2))
    t, rangs, v2, mod, fix = [], [], [], [], []
    k = 0
    for f, i in enumerate(ordre):
        n = int(round(rng.uniform(*DUREE_FIXATION) * cadence))
        e = bruit[rng.integers(0, len(bruit), n)]
        for j in range(n):
            tt = k / cadence
            derive = derive_deg_min / 60.0 * tt * px_par_degre_vertical(s["lignes"][i])
            t.append(tt)
            fix.append(f)
            rangs.append(j)
            v2.append(s["pred"]["v2"][i] + e[j, 0] + [0.0, -derive])
            mod.append(s["pred"]["modele"][i] + e[j, 1])
            k += 1
    return {"ordre": ordre, "t": np.array(t), "fix": np.array(fix), "rang": np.array(rangs),
            "v2": np.array(v2), "modele": np.array(mod)}


def rejouer(seq, filtre, n_reseau=1, phase=0, sources=("v2", "modele")):
    """Passe la séquence dans un filtre (FiltreFusion ou None : mesures brutes, modèle maintenu entre
    deux estimations). Retourne les points (K, 2), NaN tant qu'il n'y a rien."""
    out = np.full((len(seq["t"]), 2), np.nan)
    dernier = None
    for k, tt in enumerate(seq["t"]):
        z_v2 = seq["v2"][k] if "v2" in sources else None
        z_m = seq["modele"][k] if "modele" in sources and (k - phase) % n_reseau == 0 else None
        if filtre is not None:
            r = filtre.update(tt, z_v2, z_m)
        else:   # brut : la source seule, le modèle maintenu entre deux estimations
            r = z_v2 if z_v2 is not None else (z_m if z_m is not None else dernier)
        if r is not None:
            out[k] = r
            dernier = r
    return out


def metriques_sequence(s, seq, pred):
    """Erreurs (deg) en fixation établie et pendant la transition, stabilité (px) en fixation."""
    ok = np.all(np.isfinite(pred), axis=1)
    etabli = ok & (seq["rang"] >= IMAGES_TRANSITION)
    trans = ok & (seq["rang"] < IMAGES_TRANSITION) & (seq["fix"] > 0)
    dh, dv, th, tv, sx, sy = [], [], [], [], [], []
    for f, i in enumerate(seq["ordre"]):
        sel = seq["fix"] == f
        ligne = s["lignes"][i]
        for masque, (a, b) in ((etabli & sel, (dh, dv)), (trans & sel, (th, tv))):
            if masque.any():
                x, y = erreurs_deg(ligne, pred[masque])
                a += list(x)
                b += list(y)
        m = etabli & sel
        if m.sum() > 3:
            sx.append(pred[m, 0].std())
            sy.append(pred[m, 1].std())
    r = _resume(dh, dv)
    r["transition_deg"] = float(np.mean(np.hypot(th, tv))) if th else float("nan")
    r["stabilite_px"] = (float(np.mean(sx)), float(np.mean(sy)))
    r["stabilite_mediane_px"] = (float(np.median(sx)), float(np.median(sy)))
    return r


def _cumuler(acc, cle, r, poids):
    a = acc.setdefault(cle, {"n": 0.0})
    for k, v in r.items():
        v = np.asarray(v, float)
        a[k] = a.get(k, 0.0) + v * poids
    a["n"] += poids


def evaluer_sequences(sessions, n_reseau=N_RESEAU, derives=DERIVES, repetitions=REPETITIONS, mode="commun",
                      graine=0):
    """Toutes les méthodes sur les séquences construites. Retourne {(dérive, méthode, N): métriques}."""
    acc = {}
    for si, s in enumerate(sessions):
        sys, bruit = parametres(s, sessions, mode)
        for derive in derives:
            for rep in range(repetitions):
                rng = np.random.default_rng((graine, si, rep))
                seq = construire_sequence(s, rng, derive)
                poids = float(len(seq["t"]))

                def lancer(cle, filtre, n=1, sources=("v2", "modele")):
                    phase = int(rng.integers(0, n))
                    p = rejouer(seq, filtre, n, phase, sources)
                    _cumuler(acc, (derive, cle, n), metriques_sequence(s, seq, p), poids)

                lancer("v2 brute", None, sources=("v2",))
                lancer("v2 filtrée", fu.FiltreFusion({"v2": sys["v2"]}, {"v2": bruit["v2"]}), sources=("v2",))
                for n in n_reseau:
                    lancer("modèle brut", None, n, sources=("modele",))
                    lancer("modèle filtré", fu.FiltreFusion({"modele": sys["modele"]}, {"modele": bruit["modele"]}),
                           n, sources=("modele",))
                    lancer("fusion", fu.FiltreFusion(sys, bruit), n)
                    lancer("fusion sans biais", fu.FiltreFusion(sys, bruit, corriger_biais=False), n)
    out = {}
    for cle, a in acc.items():
        n = a.pop("n")
        out[cle] = {k: (tuple(float(x) for x in v / n) if np.ndim(v) else float(v / n)) for k, v in a.items()}
    return out


def evaluer_hybride_sequences(sessions, derives=DERIVES, repetitions=REPETITIONS, graine=0):
    """L'hybride de v2.f (réseau à chaque image) sur les mêmes séquences : brut et filtré. Son bruit
    d'image est approché par celui de la v2 en x et du modèle en y."""
    acc = {}
    for si, s in enumerate(sessions):
        h = dict(s)
        h["pred"] = {"v2": s["pred"]["hybride"], "modele": s["pred"]["modele"]}
        b = s["bruit"].copy()
        if len(b):
            b[:, 0, 1] = b[:, 1, 1]
        h["bruit"] = b
        sys_h = fu.ecarts_types(np.zeros((0, 2)), np.ones(2), A_PRIORI_MPII["modele"])[0]
        bruit_h = fu.ecart_type_robuste(b[:, 0]) if len(b) else np.ones(2)
        for derive in derives:
            for rep in range(repetitions):
                rng = np.random.default_rng((graine, si, rep))
                seq = construire_sequence(h, rng, derive)
                poids = float(len(seq["t"]))
                for cle, filtre in (("hybride brut", None),
                                    ("hybride filtré", fu.FiltreFusion({"v2": sys_h}, {"v2": bruit_h}))):
                    p = rejouer(seq, filtre, 1, 0, ("v2",))
                    _cumuler(acc, (derive, cle, 1), metriques_sequence(h, seq, p), poids)
    out = {}
    for cle, a in acc.items():
        n = a.pop("n")
        out[cle] = {k: (tuple(float(x) for x in v / n) if np.ndim(v) else float(v / n)) for k, v in a.items()}
    return out


def cout_fusion(repetitions=20000):
    """Coût d'une mise à jour du filtre de fusion (µs)."""
    f = fu.FiltreFusion({"v2": np.ones(2), "modele": np.ones(2)}, {"v2": np.ones(2), "modele": np.ones(2)})
    rng = np.random.default_rng(0)
    z = rng.normal(size=(repetitions, 2, 2))
    t0 = time.perf_counter()
    for k in range(repetitions):
        f.update(k / 30.0, z[k, 0], z[k, 1] if k % 3 == 0 else None)
    return 1e6 * (time.perf_counter() - t0) / repetitions


# --- Trace d'une vidéo (banc de rejeu) ------------------------------------------------------------
def evaluer_trace(t, cible, p_v2, p_modele, n_reseau=1, sys=None, bruit=None, px_par_degre=None):
    """Métriques d'une trace réelle image par image (vidéo rejouée par le tracker `:fusion`).

    t (K,), cible (K, 2) px, p_v2 et p_modele (K, 2) px (NaN : source absente). Le réseau de la trace
    est sous-échantillonné une image sur `n_reseau` (si la trace l'avait à chaque image). sys et
    bruit : ceux de la calibration de la passation (défaut : estimés sur la trace elle-même, ce qui
    avantage la fusion ; à éviter pour conclure). Retourne {méthode: erreurs moyennes x, y (px, et en
    degrés si px_par_degre), stabilité}."""
    t, cible = np.asarray(t, float), np.asarray(cible, float)
    p_v2, p_modele = np.asarray(p_v2, float), np.asarray(p_modele, float)
    if sys is None or bruit is None:
        sys = {"v2": np.nanstd(p_v2 - cible, axis=0), "modele": np.nanstd(p_modele - cible, axis=0)}
        bruit = {k: v / 3 for k, v in sys.items()}
    seq = {"t": t, "v2": p_v2, "modele": p_modele}
    res = {}
    for cle, filtre, sources in (
            ("v2 filtrée", fu.FiltreFusion({"v2": sys["v2"]}, {"v2": bruit["v2"]}), ("v2",)),
            ("modèle filtré", fu.FiltreFusion({"modele": sys["modele"]}, {"modele": bruit["modele"]}), ("modele",)),
            ("fusion", fu.FiltreFusion(sys, bruit), ("v2", "modele"))):
        out = np.full((len(t), 2), np.nan)
        for k, tt in enumerate(t):
            zv = p_v2[k] if "v2" in sources and np.all(np.isfinite(p_v2[k])) else None
            zm = p_modele[k] if ("modele" in sources and k % n_reseau == 0 and np.all(np.isfinite(p_modele[k]))) else None
            r = filtre.update(tt, zv, zm)
            if r is not None:
                out[k] = r
        e = np.abs(out - cible)
        m = np.all(np.isfinite(e), axis=1)
        r = {"x_px": float(e[m, 0].mean()) if m.any() else float("nan"),
             "y_px": float(e[m, 1].mean()) if m.any() else float("nan"), "images": int(m.sum())}
        if px_par_degre:
            r["h_deg"], r["v_deg"] = r["x_px"] / px_par_degre, r["y_px"] / px_par_degre
        res[cle] = r
    return res


# --- Compte rendu ---------------------------------------------------------------------------------
def _f(x, n=2):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{n}f}"


def rapport(statique, sequences, hybride, temps_reseau_ms, cout_us):
    lignes = ["**Images fixes, réseau à chaque image** (calibration courte, 9 points)", "",
              "| Méthode | H ° | V ° | total ° | x / y px |", "| --- | --- | --- | --- | --- |"]
    for nom, r in statique.items():
        lignes.append(f"| {nom} | {_f(r['h_deg'])} | {_f(r['v_deg'])} | {_f(r['tot_deg'])} | "
                      f"{_f(r['x_px'], 0)} / {_f(r['y_px'], 0)} |")
    tout = dict(sequences)
    tout.update(hybride)
    for derive in sorted({k[0] for k in tout}):
        lignes += ["", f"**Séquences construites, dérive de la v2 : {derive:g} °/min**", "",
                   "| Méthode | réseau 1 image sur | H ° | V ° | total ° | transition ° | stabilité x / y px "
                   "(moyenne ; médiane) | réseau ms/image |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for (d, nom, n), r in sorted(tout.items(), key=lambda kv: (kv[0][1], kv[0][2])):
            if d != derive:
                continue
            ms = 0.0 if nom.startswith("v2") else temps_reseau_ms / n
            lignes.append(f"| {nom} | {n if not nom.startswith('v2') else '–'} | {_f(r['h_deg'])} | {_f(r['v_deg'])} | "
                          f"{_f(r['tot_deg'])} | {_f(r['transition_deg'])} | {_f(r['stabilite_px'][0], 0)} / "
                          f"{_f(r['stabilite_px'][1], 0)} ; {_f(r['stabilite_mediane_px'][0], 0)} / "
                          f"{_f(r['stabilite_mediane_px'][1], 0)} | {_f(ms, 1)} |")
    lignes += ["", f"Réseau : {temps_reseau_ms:.1f} ms par image (2 fils) ; filtre de fusion : {cout_us:.0f} µs par image."]
    return "\n".join(lignes)
