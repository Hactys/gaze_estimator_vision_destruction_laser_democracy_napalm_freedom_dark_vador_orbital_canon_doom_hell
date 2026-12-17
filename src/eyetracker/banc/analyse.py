"""Analyse d'une passation du banc : calcule toutes les métriques à partir des mesures enregistrées.

Vocabulaire (usage courant en oculométrie, cf. Holmqvist et al., « Eye Tracking », 2011) :
  * exactitude (accuracy) : écart entre la position moyenne mesurée et la cible regardée ;
  * stabilité / précision (precision) : dispersion des mesures autour de leur propre moyenne
    (écart-type spatial, RMS échantillon à échantillon, aire de l'ellipse BCEA à 68 %) ;
  * perte de données : part des images sans mesure exploitable (visage perdu, clignement...).

Clignements : chaque coupure du regard est entourée d'images fausses (la paupière qui se ferme
avant que le clignement soit détecté, puis le filtre qui a absorbé cette image et met 300 à 400 ms
à revenir). Ces fenêtres sont repérées (ainsi que les pics brefs sans coupure : clignements non
détectés) et exclues des mesures d'exactitude, de stabilité, de réactivité et de tête ; elles sont
comptées à part. Les clics, eux, sont rejoués sur toutes les mesures, comme dans l'application.

Tout est calculé en pixels, puis converti en cm et en degrés d'angle visuel quand la taille de
l'écran et la distance de l'utilisateur sont connues.
"""
import copy
import csv
import inspect
import json
import math
from pathlib import Path

import numpy as np

from . import protocole
from .protocole import CENTRE, Essai, Phase, Unites

K_BCEA = -math.log(1 - 0.68)          # ellipse contenant 68 % des points (≈ 1 écart-type 2D)
FENETRE_DEPART = 0.5                  # s : position de départ d'un échelon = fin de l'essai précédent
AMPLITUDE_MIN = 0.08                  # échelons plus petits (fraction de min(w, h)) : ignorés
RETARDS = np.arange(-0.10, 0.801, 0.005)  # s : retards testés pour la poursuite
GRILLES = [(1, 2), (2, 2), (2, 3), (3, 3), (3, 4), (4, 4), (4, 5), (5, 6)]
BOOTSTRAP = 2000

# clignements (voir docs/analyse_banc_2026-12-09.md § 5.1)
CLIGNEMENT_AVANT = 0.1        # s avant une coupure : image(s) aberrante(s), paupière qui se ferme
CLIGNEMENT_APRES = 0.4        # s après le retour du regard : le filtre a absorbé l'image aberrante
PIC_SEUIL = 0.12              # écart (fraction de min(w, h)) d'une image à ses voisines : pic
PIC_VOISINS = 3               # images de chaque côté pour juger d'un pic
CADENCE_MIN = 20.0            # images/s : en dessous, la caméra est signalée comme trop lente
FIX_MIN_IMAGES = 6            # images propres minimum pour exploiter une fixation

# tête : en dessous de cette amplitude (5–95 %, en degrés) la pente est trop mal déterminée
TETE_AMPLITUDE_MIN = 8.0

# rejeu de la sélection avec recalibration au clic (approximation de ce que fait le tracker)
REJEU_PART_CENTRE = 0.5       # défaut de avance.recalibration_part_centre
REJEU_ECART_PLEIN, REJEU_ECART_MAX = 0.5, 0.9   # si main.poids_recalibration n'existe pas : écart au
#   centre de la case (fraction de la demi-case) jusqu'auquel le clic compte pleinement / au-delà duquel il est ignoré
SELECTION_ETABLISSEMENT = 0.9  # s : début d'un essai de sélection exclu de la dérive

# quantiles 97,5 % de la loi de Student (intervalle de confiance des pentes)
_STUDENT = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160,
            2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
            2.052, 2.048, 2.045, 2.042]


# --- Entrées / sorties --------------------------------------------------------------------------
# t_capture : prise de vue de l'image dont vient le regard ; t_sortie : regard disponible pour
# l'interface ; t_affiche : image affichée (absentes des passations antérieures à décembre 2026)
COLONNES = ["t", "phase", "essai", "valide", "gx", "gy", "rx", "ry", "yaw", "pitch", "dist",
            "t_capture", "t_sortie", "t_affiche"]
# diagnostics du tracker (absents des passations antérieures au 16/12/2026) : ouverture des yeux, iris par
# rapport aux paupières, blendshapes, luminosité, angles œil/tête de la v2, scores de paupières
COLONNES_DIAG = ["ap", "fl", "bv", "lum", "theta", "phi", "paupiere_g", "paupiere_d", "ox", "oy", "roll"]
COLONNES += COLONNES_DIAG


def _cellule(cle, v):
    """Valeur d'une cellule de mesures.csv : cellule vide pour un diagnostic indisponible."""
    if cle in COLONNES_DIAG and (v is None or isinstance(v, float) and not math.isfinite(v)):
        return ""
    return f"{v:.6f}" if isinstance(v, float) else v


def enregistrer(dossier, session, lignes):
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    with open(dossier / "mesures.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLONNES, extrasaction="ignore", restval="nan")
        w.writeheader()
        for li in lignes:
            w.writerow({k: _cellule(k, v) for k, v in li.items()})
    (dossier / "session.json").write_text(json.dumps(session, indent=2, ensure_ascii=False, default=_json))


def charger(dossier):
    dossier = Path(dossier)
    session = json.loads((dossier / "session.json").read_text())
    with open(dossier / "mesures.csv", newline="") as f:
        lignes = [{k: (v if k == "phase" else (int(v) if k in ("essai", "valide") else _flottant(v)))
                   for k, v in li.items() if k is not None} for li in csv.DictReader(f)]
    return session, lignes


def _flottant(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def phases_session(session):
    return [Phase(p["nom"], p["titre"], p["consigne"], [Essai.depuis_dict(e) for e in p["essais"]])
            for p in session["phases"]]


def _json(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# --- Outils statistiques ------------------------------------------------------------------------
def bootstrap_moyenne(valeurs, n=BOOTSTRAP, graine=0):
    """Intervalle de confiance à 95 % de la moyenne (bootstrap percentile)."""
    v = np.asarray([x for x in valeurs if np.isfinite(x)], dtype=float)
    if len(v) < 3:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(graine)
    moy = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return float(np.percentile(moy, 2.5)), float(np.percentile(moy, 97.5))


def wilson(k, n, z=1.96):
    """Intervalle de confiance à 95 % d'une proportion k / n (Wilson, correct pour n petit)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    d = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - d), min(1.0, c + d)


def student(ddl):
    """Quantile 97,5 % de la loi de Student à ddl degrés de liberté."""
    if ddl < 1:
        return float("nan")
    return _STUDENT[ddl - 1] if ddl <= len(_STUDENT) else 1.96 + 2.5 / ddl


def regression(x, y):
    """Moindres carrés y = x @ coef. Retourne (coef, demi-largeur de l'IC95 de chaque coefficient)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n, k = x.shape
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    if n <= k:
        return coef, np.full(k, float("nan"))
    res = y - x @ coef
    s2 = float(res @ res) / (n - k)
    cov = s2 * np.linalg.pinv(x.T @ x)
    return coef, student(n - k) * np.sqrt(np.maximum(np.diag(cov), 0))


def premier_passage(t, s, seuil):
    """Premier instant où s franchit seuil (vers le haut), interpolé linéairement ; nan sinon."""
    au_dessus = np.nonzero(s >= seuil)[0]
    if len(au_dessus) == 0:
        return float("nan")
    i = au_dessus[0]
    if i == 0:
        return float(t[0])
    s0, s1 = s[i - 1], s[i]
    return float(t[i - 1] + (seuil - s0) / (s1 - s0) * (t[i] - t[i - 1])) if s1 != s0 else float(t[i])


def rms_s2s(points):
    """RMS des écarts entre échantillons successifs (bruit haute fréquence)."""
    if len(points) < 3:
        return float("nan")
    d = np.diff(points, axis=0)
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


def bcea(points):
    """Aire (px²) de l'ellipse de dispersion contenant 68 % des points."""
    if len(points) < 5:
        return float("nan")
    sx, sy = points.std(axis=0)
    rho = np.corrcoef(points.T)[0, 1] if sx > 0 and sy > 0 else 0.0
    return float(2 * K_BCEA * math.pi * sx * sy * math.sqrt(max(0.0, 1 - rho * rho)))


def ajuster_affine(src, dst):
    """Transformation affine (moindres carrés) src -> dst, points (n, 2). Retourne une fonction."""
    a = np.hstack([src, np.ones((len(src), 1))])
    m, *_ = np.linalg.lstsq(a, dst, rcond=None)
    return lambda p: np.hstack([np.atleast_2d(p), np.ones((len(np.atleast_2d(p)), 1))]) @ m


def ellipse_covariance(points, k=math.sqrt(K_BCEA * 2)):
    """(demi-grand axe, demi-petit axe, angle en degrés) de l'ellipse BCEA 68 %."""
    if len(points) < 5:
        return None
    vals, vecs = np.linalg.eigh(np.cov(points.T))
    vals = np.maximum(vals, 0)
    angle = math.degrees(math.atan2(vecs[1, 1], vecs[0, 1]))
    return float(k * math.sqrt(vals[1])), float(k * math.sqrt(vals[0])), angle


# --- Données ------------------------------------------------------------------------------------
class Donnees:
    def __init__(self, lignes, w, h):
        self.t = np.array([li["t"] for li in lignes], dtype=float)
        self.phase = np.array([li["phase"] for li in lignes])
        self.essai = np.array([li["essai"] for li in lignes], dtype=int)
        self.valide = np.array([li["valide"] for li in lignes], dtype=bool)
        echelle = np.array([w, h], dtype=float)
        self.g = np.array([[li["gx"], li["gy"]] for li in lignes], dtype=float).reshape(-1, 2) * echelle
        self.r = np.array([[li["rx"], li["ry"]] for li in lignes], dtype=float).reshape(-1, 2) * echelle
        self.yaw = np.array([li["yaw"] for li in lignes], dtype=float)
        self.pitch = np.array([li["pitch"] for li in lignes], dtype=float)
        self.dist = np.array([li["dist"] for li in lignes], dtype=float)
        nan = float("nan")
        for k in ("t_capture", "t_sortie", "t_affiche", "ap", "fl", "lum"):  # absentes des anciennes passations
            setattr(self, k, np.array([li.get(k, nan) for li in lignes], dtype=float))
        self.valide &= np.all(np.isfinite(self.g), axis=1)
        self.brut_ok = self.valide & np.all(np.isfinite(self.r), axis=1)
        self.w, self.h = w, h
        self.evenements = detecter_clignements(self, w, h)
        self.fenetre = np.zeros(len(self.t), dtype=bool)   # image dans une fenêtre de clignement
        for ev in self.evenements:
            self.fenetre |= (self.t >= ev["debut"]) & (self.t <= ev["fin"])
        self.propre = self.valide & ~self.fenetre
        self.brut_propre = self.brut_ok & ~self.fenetre

    def masque(self, phase, essai=None):
        m = self.phase == phase
        return m if essai is None else m & (self.essai == essai)


def detecter_clignements(d, w, h):
    """Fenêtres de clignement : coupures du regard (avec CLIGNEMENT_AVANT avant et CLIGNEMENT_APRES
    après), et pics brefs sans coupure (clignements non détectés : une ou deux images loin de leurs
    voisines, qui, elles, sont d'accord entre elles). Les pics ne sont pas cherchés pendant la phase
    « tête », où l'erreur varie vite et légitimement avec la rotation : y exclure des images retirerait
    surtout les poses extrêmes, qui déterminent la pente. Retourne une liste triée d'évènements."""
    seuil = PIC_SEUIL * min(w, h)
    pos = np.where(np.isfinite(d.r).all(axis=1)[:, None], d.r, d.g)   # brut si possible
    evs = []
    n = len(d.t)
    i = 0
    while i < n:      # coupures : suites d'images sans regard, entre deux images valides
        if d.valide[i]:
            i += 1
            continue
        j = i
        while j < n and not d.valide[j]:
            j += 1
        if i > 0 and j < n and d.phase[i - 1] == d.phase[j]:
            avant = pos[i - 2:i] if i >= 2 else pos[:0]
            apres = pos[j:j + 2]
            evs.append(dict(type="coupure" if d.t[j] - d.t[i] < 1.0 else "perte", debut=float(d.t[i] - CLIGNEMENT_AVANT),
                            fin=float(d.t[j] + CLIGNEMENT_APRES), duree=float(d.t[j] - d.t[i]),
                            phase=str(d.phase[i]), essai=int(d.essai[i]),
                            saut_avant=float(np.linalg.norm(avant[1] - avant[0])) if len(avant) == 2 else float("nan"),
                            saut_apres=float(np.linalg.norm(apres[1] - apres[0])) if len(apres) == 2 else float("nan")))
        i = j
    idx = np.nonzero(d.valide)[0]       # pics : sur les images valides consécutives
    for k in range(PIC_VOISINS, len(idx) - PIC_VOISINS):
        i = idx[k]
        g, dr = idx[k - PIC_VOISINS:k], idx[k + 1:k + 1 + PIC_VOISINS]
        if d.t[dr[-1]] - d.t[g[0]] > 0.6 or d.phase[g[0]] != d.phase[dr[-1]] or d.phase[i] == "tete":
            continue
        mg, md = np.median(pos[g], axis=0), np.median(pos[dr], axis=0)
        if np.linalg.norm(mg - md) < 2 * seuil and np.linalg.norm(pos[i] - (mg + md) / 2) > seuil:
            evs.append(dict(type="pic", debut=float(d.t[i] - CLIGNEMENT_AVANT), fin=float(d.t[i] + CLIGNEMENT_APRES),
                            duree=0.0, phase=str(d.phase[i]), essai=int(d.essai[i]),
                            saut_avant=float(np.linalg.norm(pos[i] - mg)), saut_apres=float("nan")))
    evs.sort(key=lambda e: e["debut"])
    fusion = []           # fenêtres qui se chevauchent : un seul évènement (la coupure l'emporte sur le pic)
    for ev in evs:
        if fusion and ev["debut"] <= fusion[-1]["fin"]:
            prec = fusion[-1]
            if ev["type"] != "pic" and prec["type"] == "pic":
                fusion[-1] = dict(ev, debut=prec["debut"], fin=max(prec["fin"], ev["fin"]))
            else:
                prec["fin"] = max(prec["fin"], ev["fin"])
            continue
        fusion.append(ev)
    return fusion


# --- Analyses par phase -------------------------------------------------------------------------
def _stats_points(pts, brut, cible):
    """Exactitude et stabilité d'un nuage de mesures (px) autour d'une cible."""
    moy = pts.mean(axis=0)
    ev = pts - cible
    return dict(moyenne=moy.tolist(), biais=(moy - cible).tolist(), exactitude=float(np.linalg.norm(moy - cible)),
                erreur_mediane=float(np.median(np.linalg.norm(ev, axis=1))),
                r95=float(np.percentile(np.linalg.norm(ev, axis=1), 95)),
                sd=float(math.sqrt(pts.var(axis=0).sum())), sd_xy=pts.std(axis=0).tolist(),
                s2s=rms_s2s(pts), s2s_brut=rms_s2s(brut),
                sd_brut=float(math.sqrt(brut.var(axis=0).sum())) if len(brut) > 3 else float("nan"),
                bcea=bcea(pts), ellipse=ellipse_covariance(pts))


def _moy(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def _med(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else float("nan")


def analyser_fixations(d, essais, w, h, u):
    """Exactitude et stabilité par cible, calculées sans les fenêtres de clignement (« propres ») et,
    pour comparaison, avec (« avec clignements »). Moyennes et médianes sur les cibles."""
    ech = np.array([w, h], dtype=float)
    par_essai, erreurs_vec, erreurs_brutes, erreurs_avec = [], [], [], []
    for e in essais:
        m = d.masque("fixation", e.index)
        fen = m & (d.t >= e.debut + e.exclusion)
        ok, tout = fen & d.propre, fen & d.valide
        cible = np.array(e.cible) * ech
        res = dict(index=e.index, cible=list(e.cible), cible_px=cible.tolist(), debut=e.debut,
                   n=int(fen.sum()), n_valides=int(tout.sum()), n_clignement=int((tout & d.fenetre).sum()))
        res["perte"] = 1 - res["n_valides"] / res["n"] if res["n"] else 1.0
        res["clignement"] = res["n_clignement"] > 0
        if ok.sum() >= FIX_MIN_IMAGES:
            pts, brut = d.g[ok], d.r[ok & d.brut_ok]
            erreurs_vec.append(pts - cible)
            erreurs_brutes.append(np.linalg.norm(brut - cible, axis=1) if len(brut) else np.empty(0))
            res.update(_stats_points(pts, brut, cible))
            res["t_milieu"] = float(np.median(d.t[ok]))
            for k in ("ap", "fl", "lum"):
                v = getattr(d, k)[ok]
                v = v[np.isfinite(v)]
                if len(v):
                    res[k] = float(v.mean())
            if res["clignement"] and tout.sum() >= FIX_MIN_IMAGES:
                avec = _stats_points(d.g[tout], d.r[tout & d.brut_ok], cible)
                res["avec"] = {k: avec[k] for k in ("exactitude", "sd", "s2s", "r95")}
            erreurs_avec.append(d.g[tout] - cible)
        par_essai.append(res)

    ok = [r for r in par_essai if "exactitude" in r]
    out = dict(essais=par_essai, n_essais=len(par_essai), n_exploitables=len(ok),
               touchees=[r["index"] for r in par_essai if r["clignement"]])
    if not ok:
        return out
    exa = np.array([r["exactitude"] for r in ok])
    sd = np.array([r["sd"] for r in ok])

    def avec(r, k):
        return r.get("avec", r)[k]
    out.update(
        exactitude_moyenne=float(exa.mean()), exactitude_mediane=float(np.median(exa)),
        exactitude_max=float(exa.max()), exactitude_ic95=bootstrap_moyenne(exa),
        exactitude_x=float(np.mean([abs(r["biais"][0]) for r in ok])),
        exactitude_y=float(np.mean([abs(r["biais"][1]) for r in ok])),
        biais_global=np.mean([r["biais"] for r in ok], axis=0).tolist(),
        sd_moyenne=float(sd.mean()), sd_mediane=float(np.median(sd)), sd_ic95=bootstrap_moyenne(sd),
        s2s_moyen=_moy([r["s2s"] for r in ok]), s2s_median=_med([r["s2s"] for r in ok]),
        s2s_brut_moyen=_moy([r["s2s_brut"] for r in ok]),
        sd_brut_moyenne=_moy([r["sd_brut"] for r in ok]),
        bcea_moyenne=_moy([r["bcea"] for r in ok]),
        # mêmes indicateurs en gardant les images des fenêtres de clignement
        avec_clignements=dict(
            exactitude_moyenne=_moy([avec(r, "exactitude") for r in ok]),
            exactitude_mediane=_med([avec(r, "exactitude") for r in ok]),
            sd_moyenne=_moy([avec(r, "sd") for r in ok]), sd_mediane=_med([avec(r, "sd") for r in ok]),
            s2s_moyen=_moy([avec(r, "s2s") for r in ok]), s2s_median=_med([avec(r, "s2s") for r in ok])),
    )

    cor = _correlations_biais_y(ok)
    if cor:
        out["correlations_biais_y"] = cor

    # erreur selon la région de l'écran
    def region(c):
        bx, by = abs(c[0] - 0.5) > 0.3, abs(c[1] - 0.5) > 0.3
        if c == list(CENTRE):
            return "centre"
        if bx and by:
            return "coins"
        if bx or by:
            return "bords"
        return "intermédiaire"
    regions = {}
    for r in ok:
        regions.setdefault(region(r["cible"]), []).append(r["exactitude"])
    out["regions"] = {k: dict(n=len(v), exactitude=float(np.mean(v)), mediane=float(np.median(v)))
                      for k, v in regions.items()}

    # décomposition de l'erreur (validation croisée « un essai laissé de côté », cibles distinctes)
    cibles = np.array([r["cible_px"] for r in ok])
    moyennes = np.array([r["moyenne"] for r in ok])
    n = len(ok)
    sans_decalage, sans_affine = [], []
    for i in range(n):
        autres = np.array([j for j in range(n) if j != i], dtype=int)
        dec = (moyennes[autres] - cibles[autres]).mean(axis=0)
        sans_decalage.append(np.linalg.norm(moyennes[i] - dec - cibles[i]))
        if len({tuple(c) for c in cibles[autres]}) >= 4:
            f = ajuster_affine(moyennes[autres], cibles[autres])
            sans_affine.append(np.linalg.norm(f(moyennes[i])[0] - cibles[i]))
    dispersion = float(np.mean(np.concatenate([np.linalg.norm(
        d.g[d.masque("fixation", r["index"]) & (d.t >= r["debut"] + protocole_exclusion(essais, r["index"]))
            & d.propre] - np.array(r["moyenne"]), axis=1) for r in ok])))
    out["decomposition"] = dict(
        totale=float(exa.mean()), apres_recentrage=float(np.mean(sans_decalage)),
        apres_affine=float(np.mean(sans_affine)) if sans_affine else float("nan"),
        dispersion=dispersion)

    # taille de cible fiable : distribution de l'erreur de chaque échantillon (biais + bruit)
    ev = np.vstack(erreurs_vec)
    e = np.linalg.norm(ev, axis=1)
    out["rayons"] = {f"r{q}": float(np.percentile(e, q)) for q in (50, 68, 90, 95, 99)}
    ea = np.linalg.norm(np.vstack(erreurs_avec), axis=1)
    out["rayons_avec_clignements"] = {f"r{q}": float(np.percentile(ea, q)) for q in (95, 99)}
    out["rayon95_pire_cible"] = float(max(r["r95"] for r in ok))
    eb = np.concatenate(erreurs_brutes) if erreurs_brutes else np.empty(0)
    out["rayons_brut"] = {f"r{q}": float(np.percentile(eb, q)) for q in (50, 95)} if len(eb) else {}
    out["_erreurs_vec"] = ev          # pour les figures et la simulation de grilles (non sauvegardé)
    out["_erreurs_brutes"] = eb
    out["_erreurs_avec"] = ea

    # passages successifs au centre (information ; la dérive est estimée par régression, voir analyser_derive)
    centre = [r for r in ok if r["cible"] == list(CENTRE)]
    if len(centre) >= 2:
        out["passages_centre"] = [dict(t=(r["debut"] - centre[0]["debut"]), biais=r["biais"],
                                       exactitude=r["exactitude"]) for r in centre]

    # essais douteux : dispersion anormale même sans les clignements (regard probablement ailleurs)
    med_sd = float(np.median(sd))
    out["douteux"] = [r["index"] for r in ok if r["sd"] > 3 * med_sd and r["sd"] > 0.01 * u.diag]
    return out


def _correlations_biais_y(ok):
    """Corrélation (Pearson) entre le biais vertical des fixations et le temps, puis l'ouverture des yeux
    (ap), la position de l'iris dans les paupières (fl) et la luminosité (lum) quand elles sont enregistrées.
    {} sans colonnes de diagnostic (anciennes passations) ; sinon {grandeur: {r, n}} (r None si indéfini)."""
    if not any(k in r for r in ok for k in ("ap", "fl", "lum")):
        return {}
    out = {}
    for nom, cle in (("temps", "t_milieu"), ("ap", "ap"), ("fl", "fl"), ("lum", "lum")):
        paires = [(r[cle], r["biais"][1]) for r in ok if cle in r and "t_milieu" in r]
        if len(paires) < 4:
            continue
        x, y = np.array(paires, dtype=float).T
        r = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else None
        out[nom] = dict(r=r, n=len(paires))
    return out


def protocole_exclusion(essais, index):
    for e in essais:
        if e.index == index:
            return e.exclusion
    return protocole.FIX_ETABLISSEMENT


def analyser_derive(d, fix, sel_essais, w, h):
    """Dérive sur toutes les fixations, et pour information sur la seule phase de fixations."""
    out = _derive(d, fix, sel_essais, w, h)
    seule = _derive(d, fix, [], w, h)
    if out and seule:
        out["fixations_seules"] = {k: v for k, v in seule.items() if not k.startswith("_")}
    return out


def _derive(d, fix, sel_essais, w, h):
    """Dérive : régression du biais (x, y) de toutes les fixations (cibles fixes ET essais de sélection,
    hors début d'essai et fenêtres de clignement) sur le temps. Les termes de position de la cible
    absorbent une déformation linéaire de l'écran, pour ne pas la confondre avec le temps."""
    ech = np.array([w, h], dtype=float)
    pts = [(r["t_milieu"], np.array(r["biais"]), np.array(r["cible"]), "fixation")
           for r in fix.get("essais", []) if "biais" in r and "t_milieu" in r]
    for e in sel_essais:
        fin = e.fin if e.fin is not None else e.debut + e.duree
        m = d.masque("selection", e.index) & d.propre & (d.t >= e.debut + SELECTION_ETABLISSEMENT) & (d.t <= fin)
        if m.sum() >= FIX_MIN_IMAGES:
            pts.append((float(np.median(d.t[m])), d.g[m].mean(axis=0) - np.array(e.cible) * ech,
                        np.array(e.cible), "selection"))
    if len(pts) < 6:
        return {}
    pts.sort(key=lambda p: p[0])
    t0 = pts[0][0]
    t = np.array([(p[0] - t0) / 60 for p in pts])          # minutes
    biais = np.array([p[1] for p in pts])
    cib = np.array([p[2] for p in pts]) - 0.5
    x = np.column_stack([np.ones(len(t)), t, cib])
    if np.linalg.matrix_rank(x) < x.shape[1]:
        x = x[:, :2]
    pentes, ic, ajuste = [], [], np.empty_like(biais)
    for k in range(2):
        coef, demi = regression(x, biais[:, k])
        pentes.append(float(coef[1]))
        ic.append([float(coef[1] - demi[1]), float(coef[1] + demi[1])])
        ajuste[:, k] = biais[:, k] - x[:, 2:] @ coef[2:]     # biais ramené au centre de l'écran (figure)
    pente = np.array(pentes)
    duree = float(t[-1] - t[0])
    significative = any(lo > 0 or hi < 0 for lo, hi in ic)
    return dict(n=len(pts), n_selection=sum(p[3] == "selection" for p in pts), duree_min=duree,
                pente=pentes, pente_ic95=ic, vitesse_par_min=float(np.linalg.norm(pente)),
                deplacement=float(np.linalg.norm(pente) * duree), significative=significative,
                _t=t, _biais=ajuste, _type=[p[3] for p in pts])


def grilles(ev, w, h, largeur_bande, marge):
    """Part des échantillons qui tomberaient dans la bonne case pour différentes grilles (zone centrale
    = écran moins les bandes), en plaçant les erreurs mesurées au centre de chaque case."""
    lz = w - 2 * largeur_bande
    res = []
    for li, co in GRILLES:
        cw, ch = lz / co - marge, h / li - marge
        dedans = (np.abs(ev[:, 0]) <= cw / 2) & (np.abs(ev[:, 1]) <= ch / 2)
        res.append(dict(grille=f"{li}x{co}", case=[cw, ch], dans_la_case=float(dedans.mean())))
    return res


def analyser_echelons(d, essais, w, h):
    """Réponse à chaque changement de cible : latence, temps de montée, stabilisation, dépassement."""
    seuil_amp = AMPLITUDE_MIN * min(w, h)
    res, courbes = [], []
    grille_t = np.arange(-0.1, 1.6, 0.01)
    for prec, e in zip(essais, essais[1:]):
        r = dict(index=e.index)
        for nom, pts, ok in (("filtre", d.g, d.propre), ("brut", d.r, d.brut_propre)):
            m_prec = d.masque("fixation", prec.index) & ok & (d.t >= e.debut - FENETRE_DEPART)
            m_fin = d.masque("fixation", e.index) & ok & (d.t >= e.debut + e.exclusion)
            m_cur = (d.masque("fixation", e.index) | d.masque("fixation", prec.index)) & ok & (d.t >= e.debut - 0.1)
            if m_prec.sum() < 3 or m_fin.sum() < 5:
                break
            s0, s1 = pts[m_prec].mean(axis=0), pts[m_fin].mean(axis=0)
            amp = np.linalg.norm(s1 - s0)
            if amp < seuil_amp:
                break
            t = d.t[m_cur] - e.debut
            s = (pts[m_cur] - s0) @ (s1 - s0) / amp ** 2
            r[nom] = dict(amplitude=float(amp), t10=premier_passage(t, s, 0.1),
                          t50=premier_passage(t, s, 0.5), t90=premier_passage(t, s, 0.9))
            r[nom]["montee"] = r[nom]["t90"] - r[nom]["t10"]
            apres = t >= 0
            hors = np.nonzero(apres & (np.abs(s - 1) > 0.1))[0]
            r[nom]["stabilisation"] = float(t[hors[-1] + 1]) if len(hors) and hors[-1] + 1 < len(t) else \
                (float(t[apres][0]) if not len(hors) else float("nan"))
            r[nom]["depassement"] = float(max(0.0, s[apres & (t <= 1.2)].max() - 1)) if (apres & (t <= 1.2)).any() \
                else float("nan")
            if nom == "filtre":
                courbes.append(np.interp(grille_t, t, s, left=np.nan, right=np.nan))
            else:
                r.setdefault("_courbe_brut", np.interp(grille_t, t, s, left=np.nan, right=np.nan))
        if "filtre" in r:
            res.append(r)

    out = dict(echelons=[{k: v for k, v in r.items() if not k.startswith("_")} for r in res], n=len(res))
    if not res:
        return out

    def med(nom, cle):
        v = [r[nom][cle] for r in res if nom in r and np.isfinite(r[nom][cle])]
        return float(np.median(v)) if v else float("nan")
    for nom in ("filtre", "brut"):
        out[nom] = {cle: med(nom, cle) for cle in ("t10", "t50", "t90", "montee", "stabilisation", "depassement")}
    retards_filtre = [r["filtre"]["t50"] - r["brut"]["t50"] for r in res
                      if "brut" in r and np.isfinite(r["filtre"]["t50"]) and np.isfinite(r["brut"]["t50"])]
    out["retard_filtre"] = float(np.median(retards_filtre)) if retards_filtre else float("nan")
    out["_temps"] = grille_t
    out["_courbes"] = np.array(courbes)
    brutes = [r["_courbe_brut"] for r in res if "_courbe_brut" in r]
    out["_courbes_brut"] = np.array(brutes) if brutes else np.empty((0, len(grille_t)))
    return out


def _retard_optimal(t, pts, tr, debut, w, h):
    """Retard τ qui aligne au mieux la mesure sur la trajectoire (erreur résiduelle centrée minimale)."""
    ech = np.array([w, h])
    couts = []
    for tau in RETARDS:
        cib = np.array([protocole.position_trajectoire(tr, x - debut - tau) for x in t]) * ech
        res = pts - cib
        couts.append(np.mean(np.sum((res - res.mean(axis=0)) ** 2, axis=1)))
    i = int(np.argmin(couts))
    return float(RETARDS[i]), np.array(couts)


def analyser_poursuite(d, essais, w, h, u):
    ech = np.array([w, h])
    res = []
    for e in essais:
        tr = e.trajectoire
        m = d.masque("poursuite", e.index) & (d.t >= e.debut + e.exclusion)
        ok = m & d.propre
        r = dict(index=e.index, nom=tr["nom"], n=int(m.sum()), n_valides=int(ok.sum()))
        r["perte"] = 1 - r["n_valides"] / r["n"] if r["n"] else 1.0
        if ok.sum() < 20:
            res.append(r)
            continue
        t, pts = d.t[ok], d.g[ok]
        v = np.array([protocole.vitesse_trajectoire(tr, x - e.debut) for x in t]) * ech
        r["vitesse_moyenne"] = float(np.mean(np.linalg.norm(v, axis=1)))
        cible = np.array([e.position(x) for x in t]) * ech
        err = np.linalg.norm(pts - cible, axis=1)
        r["erreur_moyenne"] = float(err.mean())
        r["erreur_rms"] = float(np.sqrt(np.mean(err ** 2)))
        tau, couts = _retard_optimal(t, pts, tr, e.debut, w, h)
        r["retard"] = tau
        cib_tau = np.array([protocole.position_trajectoire(tr, x - e.debut - tau) for x in t]) * ech
        r["erreur_compensee"] = float(np.mean(np.linalg.norm(pts - cib_tau, axis=1)))
        gains = []
        for k in range(2):
            c = cib_tau[:, k] - cib_tau[:, k].mean()
            gains.append(float((c @ (pts[:, k] - pts[:, k].mean())) / (c @ c)) if c @ c > 1e-9 else float("nan"))
        r["gain"] = gains
        okb = ok & d.brut_propre
        if okb.sum() >= 20:
            r["retard_brut"], _ = _retard_optimal(d.t[okb], d.r[okb], tr, e.debut, w, h)
        r["_t"], r["_mesure"], r["_cible"] = t - e.debut, pts, cible
        r["_mesure_brute"] = (d.t[okb] - e.debut, d.r[okb]) if okb.sum() else None
        res.append(r)
    out = dict(essais=res)
    vals = [r for r in res if "retard" in r]
    if vals:
        out["retard"] = float(np.mean([r["retard"] for r in vals]))
        b = [r["retard_brut"] for r in vals if "retard_brut" in r]
        out["retard_brut"] = float(np.mean(b)) if b else float("nan")
        out["erreur_moyenne"] = float(np.mean([r["erreur_moyenne"] for r in vals]))
    return out


def analyser_tete(d, essais, w, h, fix, u):
    """Robustesse aux mouvements de tête : pente (px de déplacement du regard mesuré par degré de rotation),
    comparée à l'erreur qu'on aurait sans aucune compensation (1° de rotation ≈ 1° d'angle visuel)."""
    if not essais:
        return {}
    e = essais[0]
    m = d.masque("tete", e.index) & (d.t >= e.debut + e.exclusion)
    ok = m & d.propre
    out = dict(n=int(m.sum()), n_valides=int((m & d.valide).sum()), guidee=e.guide is not None)
    out["perte"] = 1 - out["n_valides"] / out["n"] if out["n"] else 1.0
    if ok.sum() < 20:
        return out
    cible = np.array(e.cible) * np.array([w, h])
    err = np.linalg.norm(d.g[ok] - cible, axis=1)
    out["erreur_moyenne"] = float(err.mean())
    out["erreur_p95"] = float(np.percentile(err, 95))
    out["exactitude"] = float(np.linalg.norm(d.g[ok].mean(axis=0) - cible))
    # référence : les fixations du centre, tête immobile (même mesure : erreur moyenne par échantillon)
    ref = []
    for r in fix.get("essais", []):
        if r["cible"] == list(CENTRE) and "moyenne" in r:
            mm = d.masque("fixation", r["index"]) & (d.t >= r["debut"] + protocole.FIX_ETABLISSEMENT) & d.propre
            ref.append(np.linalg.norm(d.g[mm] - np.array(r["cible_px"]), axis=1))
    if ref:
        out["erreur_reference"] = float(np.concatenate(ref).mean())
        out["rapport"] = out["erreur_moyenne"] / max(out["erreur_reference"], 1e-6)
    px_deg = u.px_depuis_deg(1.0)
    if px_deg:
        out["px_par_degre"] = float(px_deg)
    if e.guide is not None and u.angulaire:  # amplitude visée : nez pointé sur les bords de l'écran
        xs, ys = [k[1] for k in e.guide], [k[2] for k in e.guide]
        larg, haut = u.w / u.px_par_cm, u.h / u.px_par_cm
        out["amplitude_visee_yaw"] = math.degrees(math.atan((max(xs) - 0.5) * larg / u.distance_cm)
                                                  + math.atan((0.5 - min(xs)) * larg / u.distance_cm))
        out["amplitude_visee_pitch"] = math.degrees(math.atan((max(ys) - 0.5) * haut / u.distance_cm)
                                                    + math.atan((0.5 - min(ys)) * haut / u.distance_cm))
    yaw, pitch, dist = d.yaw[ok], d.pitch[ok], d.dist[ok]
    if np.isfinite(yaw).sum() > 10:
        fy = np.isfinite(yaw) & np.isfinite(pitch)
        out["amplitude_yaw"] = float(np.percentile(yaw[fy], 95) - np.percentile(yaw[fy], 5))
        out["amplitude_pitch"] = float(np.percentile(pitch[fy], 95) - np.percentile(pitch[fy], 5))
        # sensibilité : régression du vecteur d'erreur (x, y) sur les angles signés -> px de déplacement
        # du point mesuré par degré de rotation de la tête (norme du coefficient sur les deux axes)
        a = np.column_stack([np.ones(fy.sum()), yaw[fy] - np.median(yaw[fy]), pitch[fy] - np.median(pitch[fy])])
        coef, *_ = np.linalg.lstsq(a, d.g[ok][fy] - cible, rcond=None)
        out["pente_yaw"] = float(np.linalg.norm(coef[1]))
        out["pente_pitch"] = float(np.linalg.norm(coef[2]))
        res = d.g[ok][fy] - cible - a @ coef
        out["erreur_residuelle"] = float(np.mean(np.linalg.norm(res, axis=1)))  # ce que la tête n'explique pas
        fiables = {}
        for axe in ("yaw", "pitch"):
            fiables[axe] = out[f"amplitude_{axe}"] >= TETE_AMPLITUDE_MIN
            if px_deg:
                out[f"rapport_{axe}"] = out[f"pente_{axe}"] / px_deg   # 0 : compensé ; 1 : pas compensé
        out["axes_fiables"] = [k for k, v in fiables.items() if v]
        if px_deg and out["axes_fiables"]:
            out["rapport_pente"] = float(max(out[f"rapport_{k}"] for k in out["axes_fiables"]))
        fd = np.isfinite(dist)
        if fd.sum() > 10:
            out["amplitude_distance"] = float(np.percentile(dist[fd], 95) - np.percentile(dist[fd], 5))
        # pour la figure : résidu partiel (effet de l'autre angle retiré), projeté sur la direction du coefficient
        e0 = d.g[ok][fy] - cible - coef[0]
        for k, axe, autre in ((1, "yaw", 2), (2, "pitch", 1)):
            unite = coef[k] / max(np.linalg.norm(coef[k]), 1e-9)
            out[f"_proj_{axe}"] = (a[:, k], (e0 - np.outer(a[:, autre], coef[autre])) @ unite)
        out["_yaw"], out["_pitch"], out["_dist"] = yaw, pitch, dist
    out["_t"], out["_err"] = d.t[ok] - e.debut, err
    return out


DEFAUT_FIXATION = dict(methode="idt", vitesse=1.0, dispersion=0.1, duree_min=0.15)   # largeurs d'écran (main.Visee)


def _param_grace(cls):
    """Nom du paramètre « période de grâce » du constructeur du Selecteur, s'il existe : un paramètre dont
    le nom contient « grace », sinon l'unique paramètre optionnel. None si le constructeur n'en a pas."""
    try:
        params = [p for p in inspect.signature(cls).parameters.values()
                  if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    except (TypeError, ValueError):
        return None
    noms = [p.name for p in params if "grace" in p.name.lower() or "grâce" in p.name.lower()]
    if noms:
        return noms[0]
    if len(params) == 1 and params[0].default is not inspect.Parameter.empty:
        return params[0].name
    return None


def creer_fixation(params):
    """Détecteur de fixation d'après les paramètres enregistrés dans la session (dict : actif, methode,
    vitesse, dispersion, duree_min), ou None s'ils sont absents ou inactifs."""
    if not params or not params.get("actif"):
        return None
    from ..fixation import Fixation
    return Fixation(**{k: params[k] for k in ("methode", "vitesse", "dispersion", "duree_min") if k in params})


def creer_selecteur(grace=None):
    """main.Selecteur, avec la période de grâce de la configuration si le Selecteur en accepte une."""
    from ..main import Selecteur
    nom = _param_grace(Selecteur) if grace is not None else None
    return Selecteur(**{nom: grace}) if nom else Selecteur()


class SelectionDirecte:
    """Logique de sélection de l'application (main.py) pour un essai : regard -> zone visée (zone morte,
    perte du regard, mode safe) -> Selecteur. Sert au rejeu hors ligne ET à la passation (fin d'essai)."""

    def __init__(self, disp, duree_clic, delai_perte, grace=None, safe=None, fixation=None):
        from ..interface import DROITE, GAUCHE, MORTE
        from ..main import ModeSafe
        self.disp, self.duree_clic, self.delai = disp, duree_clic, delai_perte
        self.bandes, self.morte = (GAUCHE, DROITE), MORTE
        self.sel = creer_selecteur(grace)
        self.safe = ModeSafe() if safe and safe.get("actif") else None
        self.zone_safe = (safe or {}).get("zone", 110)
        self.delai_safe = (safe or {}).get("delai", 0.3)
        self.dernier_valide, self.regard = None, None
        from ..main import Visee
        self.visee = Visee(creer_fixation(fixation), disp.w, disp.h)

    def amorcer(self, t, regard):
        """Dernier regard valide avant le début de l'essai (le Selecteur repart de zéro)."""
        self.dernier_valide, self.regard = t, np.asarray(regard, dtype=float)

    def pas(self, t, valide, regard, brut=None):
        """regard : (x, y) normalisé (filtré). brut : regard brut (x, y) normalisé de cette image, pour la
        médiane de fixation (comme main.Visee) ; None : le regard filtré en tient lieu.
        Retourne (zone visée ou None, True si un clic se déclenche)."""
        if valide:
            self.dernier_valide, self.regard = t, np.asarray(regard, dtype=float)
        ok = self.dernier_valide is not None and t - self.dernier_valide <= self.delai
        hors = False
        if self.safe is not None and self.regard is not None:
            hors = self.safe.update(self.regard, t, self.zone_safe, self.delai_safe)
            if self.safe.actif:
                self.sel.reset()
                return None, False
        cible, duree = None, None
        if ok and not hors:
            echantillon = None if not valide else (t, brut if brut is not None else regard)
            gx, gy = self.visee.update(self.regard, echantillon)   # comme main.py
            cible = self.disp.zone_at(gx, gy)
            if cible != self.morte:
                duree = self.duree_clic
        return cible, bool(self.sel.update(cible, t, duree, repeter=cible in self.bandes))


def poids_recalibration(regard, case):
    """Poids (0 à 1) d'un clic pour la recalibration : celui de l'application (main.poids_recalibration)
    s'il existe, sinon une rampe sur l'écart au centre de la case (fraction de la demi-case)."""
    from .. import main
    f = getattr(main, "poids_recalibration", None)
    if f is not None:
        return float(f(regard, case))
    ecart = max(abs(regard[0] - case.centerx) / max(case.w / 2, 1), abs(regard[1] - case.centery) / max(case.h / 2, 1))
    return min(max((REJEU_ECART_MAX - ecart) / (REJEU_ECART_MAX - REJEU_ECART_PLEIN), 0.0), 1.0)


def params_selection(session):
    """(période de grâce, paramètres du mode safe) enregistrés dans la session (None si absents)."""
    sel = session.get("selection") or {}
    return sel.get("grace"), session.get("safe")


VARIANTES = {
    "sans": "tel qu'enregistré (sans correction)",
    "recentrage": "après un recentrage (Espace) au début",
    "recalibration": "avec recalibration au clic",
    "fixation": "avec la position médiane de la fixation",
}


def _rejouer(d, essais, w, h, session, disp, variante, decalage0=None, fixation=None):
    """Rejoue tous les essais dans l'ordre avec une variante de correction du regard :
    sans : regard enregistré ; recentrage : décalage constant decalage0 ;
    recalibration : décalage mis à jour à chaque clic sur une case (approximation de la recalibration
    au clic de l'application : on corrige la part `part_centre` de l'écart entre le regard au moment du
    clic et le centre de la case, sauf si ce regard est loin du centre de la case).
    `fixation` : paramètres du détecteur de fixation (voir creer_fixation) ; par défaut ceux de la session."""
    from ..interface import DROITE, GAUCHE
    duree_clic, delai = session["duree_clic"], session["delai_perte_regard"]
    grace, safe = params_selection(session)
    if fixation is None:
        fixation = session.get("fixation")
    recal = session.get("recalibration") or {}
    part = recal.get("recalibration_part_centre", REJEU_PART_CENTRE)
    fenetre = recal.get("recalibration_fenetre", 0.5)
    ech = np.array([w, h], dtype=float)
    decalage = np.zeros(2) if decalage0 is None else np.asarray(decalage0, dtype=float)
    res = []
    for e in essais:
        m = d.masque("selection", e.index)
        idx = np.nonzero(m)[0]
        sel = SelectionDirecte(disp, duree_clic, delai, grace, safe, fixation)
        avant = np.nonzero((d.t < e.debut) & d.valide)[0]
        if len(avant):
            sel.amorcer(d.t[avant[-1]], d.g[avant[-1]] / ech + decalage)
        declenche, dans_case, total, recents = None, 0, 0, []
        for i in idx:
            t = d.t[i]
            regard = d.g[i] / ech + decalage if d.valide[i] else None
            brut = d.r[i] / ech + decalage if d.valide[i] and np.isfinite(d.r[i]).all() else None
            if regard is not None:
                recents.append((t, regard))
            cible, clic = sel.pas(t, bool(d.valide[i]), regard, brut)
            if t - e.debut >= 0.5:
                total += 1
                dans_case += cible == e.zone
            if declenche is None and clic:
                declenche = (cible, t - e.debut)
                if variante == "recalibration" and cible not in (GAUCHE, DROITE, None):
                    vus = [g for ts, g in recents if t - fenetre <= ts <= t]
                    if len(vus) >= 3:
                        regard_clic = np.mean(vus, axis=0)
                        rc = disp.cartes[cible]
                        centre = np.array([rc.centerx, rc.centery]) / ech
                        poids = poids_recalibration(regard_clic * ech, rc)
                        decalage = decalage + poids * part * (centre - regard_clic)
        r = dict(index=e.index, zone=e.zone, debut=e.debut,
                 part_dans_case=dans_case / total if total else float("nan"))
        if declenche is None:
            fin = e.fin if e.fin is not None else e.debut + e.duree
            tronque = fin < e.debut + e.duree - 0.05      # essai arrêté tôt (clic en direct) : on ne sait pas
            r["resultat"] = "indéterminé" if tronque else "aucun"
            r["zone_declenchee"], r["temps"] = None, float("nan")
        else:
            r["zone_declenchee"], r["temps"] = declenche
            r["resultat"] = "réussi" if declenche[0] == e.zone else "erreur"
        r["decalage"] = (decalage * ech).tolist()
        res.append(r)
    return res


def _resume_selection(res, duree_clic):
    n = sum(r["resultat"] != "indéterminé" for r in res)
    k = sum(r["resultat"] == "réussi" for r in res)
    err = sum(r["resultat"] == "erreur" for r in res)
    aucun = sum(r["resultat"] == "aucun" for r in res)
    temps = [r["temps"] for r in res if r["resultat"] == "réussi"]
    return dict(n=n, reussis=k, erreurs=err, aucun=aucun,
                indetermines=sum(r["resultat"] == "indéterminé" for r in res),
                taux=k / n if n else float("nan"), ic95=wilson(k, n),
                taux_erreurs=err / n if n else float("nan"), ic95_erreurs=wilson(err, n),
                taux_aucun=aucun / n if n else float("nan"), ic95_aucun=wilson(aucun, n),
                temps_median=float(np.median(temps)) if temps else float("nan"),
                surcout=float(np.median(temps)) - duree_clic if temps else float("nan"))


def lire_disposition(texte):
    """Type de l'option --disposition : « grille=2x2,zone_morte=30x20[,bandes=12] » -> surcharges de
    session['disposition'] ({"grille": [l, c], "zone_morte": (largeur %, hauteur %), "bandes": %}).
    ValueError (message en français) si la syntaxe ou une valeur est invalide."""
    if isinstance(texte, dict):
        return texte
    res = {}
    for morceau in str(texte).split(","):
        if not morceau.strip():
            continue
        cle, sep, val = morceau.partition("=")
        cle, val = cle.strip().lower().replace("-", "_"), val.strip().lower()
        if not sep:
            raise ValueError(f"disposition « {morceau} » : attendu clé=valeur (grille, zone_morte, bandes)")
        try:
            if cle == "grille":
                l, c = (int(v) for v in val.split("x"))
                if l < 1 or c < 1:
                    raise ValueError
                res["grille"] = [l, c]
            elif cle == "zone_morte":
                lg, ht = (float(v) for v in val.split("x"))
                if not (0 <= lg <= 100 and 0 <= ht <= 100):
                    raise ValueError
                res["zone_morte"] = (lg, ht)
            elif cle in ("bandes", "largeur_bandes"):
                b = float(val)
                if not 0 <= b < 50:
                    raise ValueError
                res["bandes"] = b
            else:
                raise KeyError(cle)
        except KeyError:
            raise ValueError(f"disposition : clé inconnue « {cle} » (grille, zone_morte, bandes)") from None
        except ValueError:
            attendu = {"grille": "LxC, par exemple 2x2", "zone_morte": "LARGEURxHAUTEUR en %, par exemple 30x20",
                       "bandes": "un pourcentage de la largeur, par exemple 12"}.get(cle, "")
            raise ValueError(f"disposition : valeur invalide pour {cle} « {val} » (attendu : {attendu})") from None
    if not res:
        raise ValueError("disposition vide : exemple grille=2x2,zone_morte=30x20")
    return res


def disposition_variante(params, surcharges):
    """Copie de session['disposition'] avec les surcharges de lire_disposition."""
    p = copy.deepcopy(params)
    if "grille" in surcharges:
        p["grille"] = list(surcharges["grille"])
    if "zone_morte" in surcharges:
        p["zone_morte"]["largeur"], p["zone_morte"]["hauteur"] = surcharges["zone_morte"]
    if "bandes" in surcharges:
        p["largeur_bandes"] = surcharges["bandes"]
    return p


def _texte_disposition(p):
    zm = p["zone_morte"]
    return f"grille {p['grille'][0]}x{p['grille'][1]}, zone morte {zm['largeur']:g}x{zm['hauteur']:g} %"


def _rejouer_disposition(d, essais, w, h, session, fix, surcharges):
    """Rejoue la sélection avec une autre grille et/ou une autre zone morte. Le regard enregistré est celui
    de la passation (cibles au centre des cases d'origine) : la case à atteindre devient celle de la nouvelle
    disposition qui contient ce point ; si c'est la zone morte, l'essai est ignoré."""
    from ..interface import MORTE
    params = disposition_variante(session["disposition"], surcharges)
    disp = protocole.disposition(w, h, params)
    ech = np.array([w, h], dtype=float)
    gardes, ignores = [], 0
    for e in essais:
        px = np.array(e.cible) * ech
        zone = disp.zone_at(min(px[0], w - 1), min(px[1], h - 1))
        if zone == MORTE:
            ignores += 1
            continue
        e2 = copy.copy(e)
        e2.zone = zone
        gardes.append(e2)
    res = _resume_selection(_rejouer(d, gardes, w, h, session, disp, "sans"), session["duree_clic"]) \
        if gardes else dict(n=0, reussis=0, erreurs=0, aucun=0, indetermines=0, taux=float("nan"),
                            ic95=(float("nan"), float("nan")), taux_erreurs=float("nan"),
                            ic95_erreurs=(float("nan"), float("nan")), taux_aucun=float("nan"),
                            ic95_aucun=(float("nan"), float("nan")), temps_median=float("nan"),
                            surcout=float("nan"))
    res.update(libelle="autre disposition : " + _texte_disposition(params), parametres=params,
               ignores=ignores)
    return res


def analyser_selection(d, essais, w, h, session, fix=None, disposition=None):
    """Rejoue le regard enregistré dans la logique de sélection de l'application (Selecteur, zone morte,
    perte du regard, mode safe et période de grâce si la session les décrit), sans correction puis
    avec un recentrage initial et avec la recalibration au clic (approximée hors ligne)."""
    disp = protocole.disposition(w, h, session["disposition"])
    duree_clic = session["duree_clic"]
    base = _rejouer(d, essais, w, h, session, disp, "sans")
    out = dict(essais=base, duree_clic=duree_clic, **_resume_selection(base, duree_clic))
    out["part_dans_case"] = float(np.nanmean([r["part_dans_case"] for r in base])) if base else float("nan")
    grace, safe = params_selection(session)
    out["grace"] = getattr(creer_selecteur(grace), "grace", None)     # valeur réellement utilisée
    out["grace_source"] = "session" if grace is not None else "défaut du Selecteur"
    out["safe"] = bool(safe and safe.get("actif"))
    variantes = {"sans": {k: v for k, v in out.items() if k not in ("essais",)}}
    # recentrage : l'utilisateur regarde le centre au début (1re fixation) et appuie sur Espace
    premier = next((r for r in (fix or {}).get("essais", []) if r["cible"] == list(CENTRE) and "biais" in r), None)
    if premier is not None:
        dec = -np.array(premier["biais"]) / np.array([w, h])
        rec = _rejouer(d, essais, w, h, session, disp, "recentrage", dec)
        variantes["recentrage"] = _resume_selection(rec, duree_clic)
    # position médiane de la fixation à la place du regard filtré (réglages de la session, sinon défauts)
    params_fix = {**DEFAUT_FIXATION, **(session.get("fixation") or {}), "actif": True}
    fx = _rejouer(d, essais, w, h, session, disp, "sans", fixation=params_fix)
    variantes["fixation"] = _resume_selection(fx, duree_clic)
    rec = _rejouer(d, essais, w, h, session, disp, "recalibration")
    variantes["recalibration"] = _resume_selection(rec, duree_clic)
    variantes["recalibration"]["decalage_final"] = rec[-1]["decalage"] if rec else [0.0, 0.0]
    for r, rr in zip(base, rec):
        r["resultat_recalibration"] = rr["resultat"]
    if disposition:
        variantes["disposition"] = _rejouer_disposition(d, essais, w, h, session, fix, lire_disposition(disposition))
    out["variantes"] = variantes
    return out


def analyser_signal(d, phases):
    out = dict(perte_par_phase={})
    for ph in phases:
        m = d.phase == ph.nom
        if m.any():
            out["perte_par_phase"][ph.nom] = float(1 - d.valide[m].mean())
    out["perte_globale"] = float(1 - d.valide.mean()) if len(d.valide) else float("nan")
    dt = np.diff(d.t)
    dt = dt[(dt > 0) & (dt < 0.5)]
    if len(dt):
        med = float(np.median(dt))
        out.update(frequence=1 / med, intervalle_median=med, intervalle_p95=float(np.percentile(dt, 95)),
                   images_sautees=float(np.mean(dt > 1.8 * med)))
        out["_intervalles"] = dt
    # séquences de pertes (durée des « trous »)
    trous, debut = [], None
    precedent = phase_trou = None
    for t, v, ph in zip(d.t, d.valide, d.phase):
        if debut is not None and ph != phase_trou:   # la pause entre deux phases n'est pas enregistrée
            trous.append(precedent - debut)
            debut = None
        if not v and debut is None:
            debut, phase_trou = t, ph
        elif v and debut is not None:
            trous.append(t - debut)
            debut = None
        precedent = t
    out["nb_trous"] = len(trous)
    out["trou_max"] = float(max(trous)) if trous else 0.0

    # clignements : coupures brèves et pics sans coupure (fenêtres exclues des mesures de fixation)
    evs = d.evenements
    coupures = [e for e in evs if e["type"] == "coupure"]
    duree_min = sum(e.duree for ph in phases for e in ph.essais if e.debut is not None) / 60
    sauts = [e["saut_avant"] for e in coupures if np.isfinite(e["saut_avant"])]
    seuil = PIC_SEUIL * min(d.w, d.h)
    out["clignements"] = dict(
        coupures=len(coupures), pics=sum(e["type"] == "pic" for e in evs),
        pertes_longues=sum(e["type"] == "perte" for e in evs),
        par_minute=(len(coupures) + sum(e["type"] == "pic" for e in evs)) / duree_min if duree_min > 0 else float("nan"),
        part_images=float(d.fenetre.mean()) if len(d.fenetre) else 0.0,
        saut_avant_median=float(np.median(sauts)) if sauts else float("nan"),
        sauts_avant=sum(s > seuil for s in sauts),
        sauts_apres=sum(e["saut_apres"] > seuil for e in coupures if np.isfinite(e["saut_apres"])),
        seuil_saut=seuil)
    out["evenements"] = evs
    return out


def analyser_latence(d, ech, pou):
    """Latence mesurée directement : de la prise de vue (t_capture, fourni par le tracker) à la sortie
    du regard (t_sortie) et à l'affichage de l'image suivante (t_affiche), plus le retard du filtre
    (différence filtrée − brute sur les sauts de cible). Vide pour les anciennes passations."""
    out = {}
    ok = d.valide & np.isfinite(d.t_capture)
    if ok.sum() >= 10:
        tc = d.t_capture[ok]
        nouv = np.r_[True, np.abs(np.diff(tc)) > 1e-6]     # la même image n'est comptée qu'une fois
        for nom, col in (("pipeline", d.t_affiche), ("traitement", d.t_sortie)):
            v = (col[ok] - tc)[nouv]
            v = v[np.isfinite(v)]
            if len(v) >= 10:
                out[nom] = float(np.median(v))
                out[f"{nom}_p95"] = float(np.percentile(v, 95))
        out["n"] = int(nouv.sum())
    filtre = ech.get("retard_filtre", float("nan"))
    source = "sauts de cible (t50 filtré − brut)"
    if not np.isfinite(filtre) and np.isfinite(pou.get("retard_brut", float("nan"))):
        filtre, source = pou["retard"] - pou["retard_brut"], "poursuite (filtré − brut)"
    if np.isfinite(filtre):
        out["filtre"], out["source_filtre"] = float(max(filtre, 0.0)), source
    base = out.get("pipeline", out.get("traitement"))
    if base is not None and "filtre" in out:
        out["totale"] = base + out["filtre"]
    return out


# --- Synthèse -----------------------------------------------------------------------------------
NIVEAUX = ["excellent", "bon", "moyen", "insuffisant"]


def _niveau(valeur, seuils, inverse=False):
    if valeur is None or not np.isfinite(valeur):
        return None
    for i, s in enumerate(seuils):
        if (valeur >= s) if inverse else (valeur < s):
            return i
    return len(seuils)


def synthese(r, u):
    """Verdicts par critère et texte de conclusion sur la confiance à accorder au dispositif."""
    fix, ech, pou, tete, sel, sig, lat, der = (r.get(k, {}) for k in ("fixation", "echelons", "poursuite", "tete",
                                                                       "selection", "signal", "latence", "derive"))
    cl = sig.get("clignements", {})
    crit = []

    def ajoute(nom, valeur_txt, niveau, explication, critique=False):
        crit.append(dict(critere=nom, valeur=valeur_txt, niveau=niveau, critique=critique,
                         libelle=NIVEAUX[niveau] if niveau is not None else "non mesuré", explication=explication))

    if "exactitude_moyenne" in fix:
        e = fix["exactitude_moyenne"]
        if u.angulaire:
            niv = _niveau(u.deg(e), [1.0, 2.0, 3.5])
            ref = "réf. : oculomètres infrarouges du commerce 0,5–1°, webcams 2–4°"
        else:
            niv = _niveau(e / u.diag * 100, [2, 4, 7])
            ref = "en % de la diagonale : <2 % excellent, <4 % bon, <7 % moyen"
        ic = fix["exactitude_ic95"]
        ic_txt = f"  (IC95 {ic[0]:.0f}–{ic[1]:.0f} px)" if np.isfinite(ic).all() else ""
        ajoute("Exactitude (écart moyen à la cible)", f"{u.texte(e)}{ic_txt}", niv,
               f"médiane par cible {u.texte(fix['exactitude_mediane'])}, hors clignements ; {ref}", critique=True)
    if "sd_moyenne" in fix:
        s_ = fix["sd_moyenne"]
        niv = _niveau(u.deg(s_), [0.3, 0.7, 1.5]) if u.angulaire else _niveau(s_ / u.diag * 100, [0.5, 1.2, 2.5])
        av = fix.get("avec_clignements", {})
        ajoute("Stabilité en fixation (écart-type)", u.texte(s_), niv,
               f"hors fenêtres de clignement ; médiane par cible {u.texte(fix.get('sd_mediane'))}, "
               f"avec les clignements {u.texte(av.get('sd_moyenne'))} ; bruit brut (avant filtre) "
               f"{u.texte(fix.get('sd_brut_moyenne', float('nan')))}")
    if "totale" in lat:
        niv = _niveau(lat["totale"], [0.10, 0.15, 0.25])
        ajoute("Réactivité (latence mesurée)", f"{lat['totale'] * 1000:.0f} ms", niv,
               f"prise de vue → affichage {lat.get('pipeline', lat.get('traitement', float('nan'))) * 1000:.0f} ms "
               f"+ filtre {lat['filtre'] * 1000:.0f} ms"
               + (f" ; arrivée à 90 % d'un saut de cible {t90 * 1000:.0f} ms (latence saccadique humaine comprise)"
                  if math.isfinite(t90 := _flottant(ech.get("filtre", {}).get("t90"))) else ""))
    elif "retard" in pou:
        niv = _niveau(pou["retard"], [0.10, 0.20, 0.35])
        ajoute("Réactivité (estimée en poursuite)", f"{pou['retard'] * 1000:.0f} ms", niv,
               "latence non enregistrée par cette passation : estimation par la poursuite, qui mélange le "
               f"retard du système et celui de l'œil (peu fiable) ; dont filtre ≈ {lat.get('filtre', 0) * 1000:.0f} ms")
    if "rapport_pente" in tete:
        rp = tete["rapport_pente"]
        niv = _niveau(rp, [0.25, 0.5, 1.0])
        txt = " / ".join(f"{k} {tete[f'pente_{k}']:.0f} px/°" for k in ("yaw", "pitch"))
        expl = (f"sans compensation, 1° de rotation ≈ {tete['px_par_degre']:.0f} px : "
                + ", ".join(f"{k} ×{tete[f'rapport_{k}']:.1f}" for k in ("yaw", "pitch")) + " "
                + ("(<1 : compensé en partie, >1 : amplifié)" if rp < 1 else "(≥1 : mouvement de tête non compensé, voire amplifié)")
                + f" ; amplitude réalisée yaw {tete['amplitude_yaw']:.0f}°, pitch {tete['amplitude_pitch']:.0f}°")
        manque = [k for k in ("yaw", "pitch") if k not in tete["axes_fiables"]]
        if manque:
            expl += f" ({', '.join(manque)} : amplitude trop faible, non noté)"
        if "rapport" in tete:
            expl += f" ; erreur ×{tete['rapport']:.1f} par rapport à la tête immobile"
        ajoute("Robustesse aux mouvements de tête", txt, niv, expl)
    elif "rapport" in tete:
        amp = tete.get("amplitude_yaw")
        expl = f"erreur ×{tete['rapport']:.1f} par rapport à la tête immobile (taille d'écran ou distance inconnue : " \
               "pas de pente en px/° comparable)"
        if amp is not None and max(amp, tete.get("amplitude_pitch", 0)) < TETE_AMPLITUDE_MIN:
            expl += " — mouvement trop faible pour conclure"
        ajoute("Robustesse aux mouvements de tête", u.texte(tete["erreur_moyenne"]),
               _niveau(tete["rapport"], [1.3, 1.8, 2.5]), expl)
    if "perte_globale" in sig:
        p = sig["perte_globale"] * 100
        expl = (f"{sig.get('frequence', float('nan')):.0f} mesures/s, plus longue interruption "
                f"{sig.get('trou_max', 0) * 1000:.0f} ms")
        if cl:
            expl += (f" ; {cl['coupures']} clignement(s) détecté(s) et {cl['pics']} non détecté(s), "
                     f"{cl['part_images'] * 100:.0f} % des images dans une fenêtre de clignement")
        ajoute("Perte de données", f"{p:.1f} %", _niveau(p, [3, 8, 15]), expl)
    if sel.get("n"):
        n = sel["n"]
        # une mauvaise case déclenche une action non voulue : bien plus grave qu'une omission
        niv = _niveau(sel["taux_erreurs"], [1e-9, 0.02, 0.05])
        ic = sel["ic95_erreurs"]
        ajoute("Clics : mauvaise case (action non voulue)", f"{sel['erreurs']}/{n}", niv,
               f"IC95 {ic[0] * 100:.0f}–{ic[1] * 100:.0f} % ; 0 attendu, une seule est déjà gênante", critique=True)
        niv = _niveau(sel["taux_aucun"], [0.05, 0.10, 0.30])
        ic = sel["ic95_aucun"]
        expl = (f"IC95 {ic[0] * 100:.0f}–{ic[1] * 100:.0f} % ; sans conséquence, il faut refixer ; "
                f"{sel['reussis']}/{n} réussis, temps médian {sel['temps_median']:.2f} s "
                f"(durée de fixation {sel['duree_clic']:.1f} s)")
        if sel.get("indetermines"):
            expl += f" ; {sel['indetermines']} indéterminé(s)"
        ajoute("Clics : omissions (rien ne se déclenche)", f"{sel['aucun']}/{n}", niv, expl, critique=True)
    if "grilles" in r and r["grilles"]:
        actuelle = r.get("grille_actuelle")
        if actuelle is not None:
            niv = _niveau(actuelle["dans_la_case"], [0.99, 0.95, 0.85], inverse=True)
            ajoute(f"Marge de la grille actuelle ({actuelle['grille']})",
                   f"{actuelle['dans_la_case'] * 100:.1f} % des mesures dans la bonne case", niv,
                   "erreurs mesurées en fixation (hors clignements) replacées au centre de chaque case", critique=True)

    # --- texte de conclusion ---
    lignes = []
    if "rayons" in fix:
        r95 = fix["rayons"]["r95"]
        lignes.append(f"95 % des mesures tombent à moins de {u.texte(r95)} du point réellement regardé (hors "
                      f"clignements) : une cible doit mesurer au moins ≈ {u.texte(2 * r95)} de diamètre pour être "
                      f"visée de façon fiable (99 % : {u.texte(2 * fix['rayons']['r99'])}).")
    if r.get("grille_recommandee"):
        lignes.append(f"Grille la plus fine où ≥ 95 % des mesures restent dans la bonne case : "
                      f"{r['grille_recommandee']} (zone centrale, bandes de défilement exclues).")
    dec = fix.get("decomposition")
    if dec:
        part_dec = 1 - dec["apres_recentrage"] / dec["totale"] if dec["totale"] else 0
        part_aff = 1 - dec["apres_affine"] / dec["totale"] if dec["totale"] and np.isfinite(dec["apres_affine"]) else 0
        if part_dec > 0.3:
            lignes.append(f"Une grande partie de l'erreur est un décalage global ({part_dec * 100:.0f} % de l'erreur "
                          "disparaît en le retirant) : le recentrage (Espace) ou la recalibration au clic la corrigent.")
        elif part_aff > 0.3:
            lignes.append(f"L'erreur est surtout une déformation d'ensemble (échelle, cisaillement) : une correction "
                          f"affine en retirerait {part_aff * 100:.0f} % → la calibration est perfectible "
                          "(refaire C, bouger moins/plus la tête, vérifier l'éclairage).")
        else:
            lignes.append("L'erreur n'est ni un simple décalage ni une déformation d'ensemble : elle est locale "
                          "(non linéarités, bords de l'écran) ou due au bruit ; recentrer n'apporterait pas grand-chose.")
    if fix.get("regions"):
        reg = fix["regions"]
        if "coins" in reg and "centre" in reg and reg["coins"]["exactitude"] > 1.8 * reg["centre"]["exactitude"]:
            lignes.append(f"L'exactitude se dégrade nettement dans les coins ({u.texte(reg['coins']['exactitude'])} "
                          f"contre {u.texte(reg['centre']['exactitude'])} au centre) : éviter d'y placer des cibles petites.")
    av = fix.get("avec_clignements", {})
    if cl and fix.get("sd_moyenne") and av.get("sd_moyenne", 0) > 1.3 * fix["sd_moyenne"]:
        lignes.append(f"Les clignements dégradent nettement la stabilité : écart-type {u.texte(av['sd_moyenne'])} avec "
                      f"leurs fenêtres contre {u.texte(fix['sd_moyenne'])} sans ; {cl['sauts_avant']} coupure(s) sur "
                      f"{cl['coupures']} précédée(s) d'une image aberrante. Le tracker gagnerait à jeter l'image qui "
                      "précède un clignement et à réinitialiser son filtre après une coupure.")
    if der.get("significative") and der["deplacement"] > max(0.5 * fix.get("exactitude_moyenne", 0), 0.01 * u.diag):
        lignes.append(f"Dérive au cours de la séance : le biais se déplace de {u.texte(der['vitesse_par_min'])} par "
                      f"minute (régression sur {der['n']} fixations, pente non nulle à 95 %), soit "
                      f"{u.texte(der['deplacement'])} en {der['duree_min']:.1f} min — la recalibration au clic est utile.")
    if sel.get("n"):
        if sel["taux"] == 1:
            lignes.append(f"Tous les clics simulés ont réussi ; avec {sel['n']} essais, on peut seulement affirmer "
                          f"(à 95 %) que le taux réel dépasse {sel['ic95'][0] * 100:.0f} %.")
        else:
            lignes.append(f"Clics réussis : {sel['reussis']}/{sel['n']} ({sel['erreurs']} mauvaise(s) case(s), "
                          f"{sel['aucun']} omission(s)) ; le taux réel de réussite est, à 95 %, entre "
                          f"{sel['ic95'][0] * 100:.0f} et {sel['ic95'][1] * 100:.0f} %.")
        rc = sel.get("variantes", {}).get("recalibration")
        if rc and rc["n"]:
            lignes.append(f"Avec la recalibration au clic (rejouée hors ligne, approximation) : {rc['reussis']}/{rc['n']} "
                          f"réussis, {rc['erreurs']} mauvaise(s) case(s), {rc['aucun']} omission(s).")
    niveaux = [c["niveau"] for c in crit if c["niveau"] is not None]
    critiques = [c["niveau"] for c in crit if c["niveau"] is not None and c["critique"]]
    global_niv = max(critiques) if critiques else (max(niveaux) if niveaux else None)
    verdict = {0: "Confiance élevée : le dispositif est fiable pour cette interface et cet utilisateur.",
               1: "Confiance bonne : utilisable au quotidien, quelques erreurs ponctuelles possibles.",
               2: "Confiance limitée : utilisable avec de grandes cibles et une durée de fixation confortable ; "
                  "prévoir un moyen d'annuler.",
               3: "Confiance faible : trop d'erreurs pour un usage autonome dans ces conditions "
                  "(recalibrer, améliorer l'éclairage, agrandir les cibles)."}.get(global_niv, "Mesures insuffisantes.")

    # fiabilité de la mesure elle-même
    limites = ["Une seule passation d'un seul utilisateur, dans un éclairage et à un moment donnés : répéter la "
               "mesure (plusieurs passations, ordre des trackers alterné) avant de conclure à une différence."]
    src = r.get("unites", {}).get("source_distance") or ""
    if u.angulaire and not src.startswith("option"):
        limites.append(f"Distance œil–écran estimée par le tracker ({r['unites']['distance_cm']:.0f} cm, approximative) : "
                       "les valeurs en degrés et les pentes de tête en dépendent (option --distance-cm).")
    if fix.get("douteux"):
        limites.append(f"{len(fix['douteux'])} fixation(s) restent très dispersées même sans les clignements "
                       f"(n° {', '.join(map(str, fix['douteux']))}) : l'utilisateur a peut-être quitté la cible des "
                       "yeux ; elles sont gardées dans les calculs.")
    if tete and "amplitude_yaw" in tete and len(tete.get("axes_fiables", [])) < 2:
        limites.append(f"Mouvements de tête trop faibles sur un axe (< {TETE_AMPLITUDE_MIN:.0f}°) : la pente "
                       "correspondante n'est pas notée.")
    if tete and not tete.get("guidee", True):
        limites.append("Phase « tête » non guidée (ancienne passation) : l'amplitude des mouvements dépend de "
                       "l'utilisateur.")
    freq = sig.get("frequence")
    if freq is not None and np.isfinite(freq) and freq < CADENCE_MIN:
        limites.append(f"La caméra n'a fourni que {freq:.0f} images/s (30 attendues) : latence plus longue (une "
                       "image de retard) et moins de mesures par fixation. Causes habituelles : auto-exposition en "
                       "faible lumière (réglage cadence_fixe, ou exposition_camera), ou format non compressé en "
                       "haute résolution (la console affiche le format et la cadence à l'ouverture).")
    if r.get("graine") is None:
        limites.append("Ordre et rythme des cibles fixes (ancienne passation) : l'utilisateur a pu anticiper les sauts.")
    if not lat.get("pipeline") and not lat.get("traitement"):
        limites.append("Latence non mesurée directement (pas d'horodatage de capture) : la réactivité est estimée "
                       "par la poursuite, peu fiable.")
    if sig.get("perte_globale", 0) > 0.15:
        limites.append("Perte de données élevée : les moyennes reposent sur moins de mesures que prévu.")
    if sel.get("n") and sel["n"] < 15:
        limites.append(f"Seulement {sel['n']} essais de clic : intervalles de confiance très larges.")
    if r.get("interrompu"):
        limites.append("Passation interrompue avant la fin : certaines phases manquent.")
    if r.get("etapes"):
        limites.append(f"Passation partielle (étapes : {', '.join(r['etapes'])}) : le verdict ne porte que sur "
                       "les critères mesurés par ces étapes.")
    if not u.physique:
        limites.append("Taille physique de l'écran inconnue : résultats en pixels seulement (option --ecran-cm).")
    return dict(criteres=crit, conclusions=lignes, verdict=verdict, niveau_global=global_niv, limites=limites)


# --- Point d'entrée -----------------------------------------------------------------------------
def analyser(session, lignes, disposition=None):
    w, h = session["ecran"]["w"], session["ecran"]["h"]
    phases = phases_session(session)
    par_nom = {p.nom: [e for e in p.essais if e.debut is not None] for p in phases}
    d = Donnees(lignes, w, h)

    distance, source = session.get("distance_cm"), "option --distance-cm"
    if distance is None:
        dv = d.dist[d.valide & np.isfinite(d.dist)]
        if len(dv) > 10:
            distance, source = float(np.median(dv)), f"estimée par le tracker ({session.get('tracker')})"
    u = Unites(w, h, session["ecran"].get("largeur_cm"), distance)

    r = dict(tracker=session.get("tracker"), date=session.get("date"), interrompu=session.get("interrompu", False),
             graine=session.get("graine"), etapes=session.get("etapes"),
             unites=dict(px_par_cm=u.px_par_cm, distance_cm=distance, source_distance=source if distance else None,
                         largeur_cm=session["ecran"].get("largeur_cm"),
                         source_ecran=session["ecran"].get("source_largeur")))
    r["signal"] = analyser_signal(d, phases)
    r["fixation"] = analyser_fixations(d, par_nom.get("fixation", []), w, h, u)
    r["echelons"] = analyser_echelons(d, par_nom.get("fixation", []), w, h)
    r["poursuite"] = analyser_poursuite(d, par_nom.get("poursuite", []), w, h, u)
    r["tete"] = analyser_tete(d, par_nom.get("tete", []), w, h, r["fixation"], u)
    r["latence"] = analyser_latence(d, r["echelons"], r["poursuite"])
    r["derive"] = analyser_derive(d, r["fixation"], par_nom.get("selection", []), w, h)
    if par_nom.get("selection"):
        r["selection"] = analyser_selection(d, par_nom["selection"], w, h, session, r["fixation"],
                                         disposition)
    if "_erreurs_vec" in r["fixation"]:
        disp = protocole.disposition(w, h, session["disposition"])
        r["grilles"] = grilles(r["fixation"]["_erreurs_vec"], w, h, disp.bande, disp.marge)
        ok = [g for g in r["grilles"] if g["dans_la_case"] >= 0.95]
        r["grille_recommandee"] = max(ok, key=lambda g: int(g["grille"][0]) * int(g["grille"][2:]))["grille"] \
            if ok else None
        li, co = session["disposition"]["grille"]
        cw, ch = disp.cartes[0].width, disp.cartes[0].height
        ev = r["fixation"]["_erreurs_vec"]
        r["grille_actuelle"] = dict(grille=f"{li}x{co}", case=[cw, ch], dans_la_case=float(
            ((np.abs(ev[:, 0]) <= cw / 2) & (np.abs(ev[:, 1]) <= ch / 2)).mean()))
    r["synthese"] = synthese(r, u)
    return r, u


def sans_prives(o):
    """Copie sérialisable (sans les tableaux « _ » réservés aux figures)."""
    if isinstance(o, dict):
        return {k: sans_prives(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [sans_prives(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o
