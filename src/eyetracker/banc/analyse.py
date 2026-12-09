"""Analyse d'une passation du banc : calcule toutes les métriques à partir des mesures enregistrées.

Vocabulaire (usage courant en oculométrie, cf. Holmqvist et al., « Eye Tracking », 2011) :
  * exactitude (accuracy) : écart entre la position moyenne mesurée et la cible regardée ;
  * stabilité / précision (precision) : dispersion des mesures autour de leur propre moyenne
    (écart-type spatial, RMS échantillon à échantillon, aire de l'ellipse BCEA à 68 %) ;
  * perte de données : part des images sans mesure exploitable (visage perdu, clignement...).

Tout est calculé en pixels, puis converti en cm et en degrés d'angle visuel quand la taille de
l'écran et la distance de l'utilisateur sont connues.
"""
import csv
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


# --- Entrées / sorties --------------------------------------------------------------------------
COLONNES = ["t", "phase", "essai", "valide", "gx", "gy", "rx", "ry", "yaw", "pitch", "dist"]


def enregistrer(dossier, session, lignes):
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    with open(dossier / "mesures.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLONNES)
        w.writeheader()
        for li in lignes:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in li.items()})
    (dossier / "session.json").write_text(json.dumps(session, indent=2, ensure_ascii=False, default=_json))


def charger(dossier):
    dossier = Path(dossier)
    session = json.loads((dossier / "session.json").read_text())
    with open(dossier / "mesures.csv", newline="") as f:
        lignes = [{k: (v if k == "phase" else (int(v) if k in ("essai", "valide") else float(v)))
                   for k, v in li.items()} for li in csv.DictReader(f)]
    return session, lignes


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
        self.valide &= np.all(np.isfinite(self.g), axis=1)
        self.brut_ok = self.valide & np.all(np.isfinite(self.r), axis=1)

    def masque(self, phase, essai=None):
        m = self.phase == phase
        return m if essai is None else m & (self.essai == essai)


# --- Analyses par phase -------------------------------------------------------------------------
def analyser_fixations(d, essais, w, h, u):
    ech = np.array([w, h], dtype=float)
    par_essai, erreurs_vec, erreurs_brutes = [], [], []
    for e in essais:
        m = d.masque("fixation", e.index)
        fen = m & (d.t >= e.debut + e.exclusion)
        ok = fen & d.valide
        cible = np.array(e.cible) * ech
        res = dict(index=e.index, cible=list(e.cible), cible_px=cible.tolist(), debut=e.debut,
                   n=int(fen.sum()), n_valides=int(ok.sum()))
        res["perte"] = 1 - res["n_valides"] / res["n"] if res["n"] else 1.0
        if ok.sum() >= 8:
            pts, brut = d.g[ok], d.r[ok & d.brut_ok]
            moy = pts.mean(axis=0)
            ev = pts - cible
            erreurs_vec.append(ev)
            erreurs_brutes.append(np.linalg.norm(brut - cible, axis=1) if len(brut) else np.empty(0))
            res.update(
                moyenne=moy.tolist(), biais=(moy - cible).tolist(), exactitude=float(np.linalg.norm(moy - cible)),
                erreur_mediane=float(np.median(np.linalg.norm(ev, axis=1))),
                r95=float(np.percentile(np.linalg.norm(ev, axis=1), 95)),
                sd=float(math.sqrt(pts.var(axis=0).sum())), sd_xy=pts.std(axis=0).tolist(),
                s2s=rms_s2s(pts), s2s_brut=rms_s2s(brut), sd_brut=float(math.sqrt(brut.var(axis=0).sum()))
                if len(brut) > 3 else float("nan"),
                bcea=bcea(pts), ellipse=ellipse_covariance(pts))
        par_essai.append(res)

    ok = [r for r in par_essai if "exactitude" in r]
    out = dict(essais=par_essai, n_essais=len(par_essai), n_exploitables=len(ok))
    if not ok:
        return out
    exa = np.array([r["exactitude"] for r in ok])
    sd = np.array([r["sd"] for r in ok])
    out.update(
        exactitude_moyenne=float(exa.mean()), exactitude_mediane=float(np.median(exa)),
        exactitude_max=float(exa.max()), exactitude_ic95=bootstrap_moyenne(exa),
        exactitude_x=float(np.mean([abs(r["biais"][0]) for r in ok])),
        exactitude_y=float(np.mean([abs(r["biais"][1]) for r in ok])),
        biais_global=np.mean([r["biais"] for r in ok], axis=0).tolist(),
        sd_moyenne=float(sd.mean()), sd_ic95=bootstrap_moyenne(sd),
        s2s_moyen=float(np.nanmean([r["s2s"] for r in ok])),
        s2s_brut_moyen=float(np.nanmean([r["s2s_brut"] for r in ok])),
        sd_brut_moyenne=float(np.nanmean([r["sd_brut"] for r in ok])),
        bcea_moyenne=float(np.nanmean([r["bcea"] for r in ok])),
    )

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
    out["regions"] = {k: dict(n=len(v), exactitude=float(np.mean(v))) for k, v in regions.items()}

    # décomposition de l'erreur (validation croisée « un essai laissé de côté », cibles distinctes)
    cibles = np.array([r["cible_px"] for r in ok])
    moyennes = np.array([r["moyenne"] for r in ok])
    n = len(ok)
    sans_decalage, sans_affine = [], []
    for i in range(n):
        autres = np.array([j for j in range(n) if j != i])
        dec = (moyennes[autres] - cibles[autres]).mean(axis=0)
        sans_decalage.append(np.linalg.norm(moyennes[i] - dec - cibles[i]))
        if len({tuple(c) for c in cibles[autres]}) >= 4:
            f = ajuster_affine(moyennes[autres], cibles[autres])
            sans_affine.append(np.linalg.norm(f(moyennes[i])[0] - cibles[i]))
    dispersion = float(np.mean(np.concatenate([np.linalg.norm(d.g[(d.masque("fixation", r["index"]))
                                                                    & (d.t >= r["debut"] + protocole.FIX_ETABLISSEMENT)
                                                                    & d.valide] - np.array(r["moyenne"]), axis=1)
                                               for r in ok])))
    out["decomposition"] = dict(
        totale=float(exa.mean()), apres_recentrage=float(np.mean(sans_decalage)),
        apres_affine=float(np.mean(sans_affine)) if sans_affine else float("nan"),
        dispersion=dispersion)

    # taille de cible fiable : distribution de l'erreur de chaque échantillon (biais + bruit)
    ev = np.vstack(erreurs_vec)
    e = np.linalg.norm(ev, axis=1)
    out["rayons"] = {f"r{q}": float(np.percentile(e, q)) for q in (50, 68, 90, 95, 99)}
    out["rayon95_pire_cible"] = float(max(r["r95"] for r in ok))
    eb = np.concatenate(erreurs_brutes) if erreurs_brutes else np.empty(0)
    out["rayons_brut"] = {f"r{q}": float(np.percentile(eb, q)) for q in (50, 95)} if len(eb) else {}
    out["_erreurs_vec"] = ev          # pour les figures et la simulation de grilles (non sauvegardé)
    out["_erreurs_brutes"] = eb

    # dérive : passages successifs au centre
    centre = [r for r in ok if r["cible"] == list(CENTRE)]
    if len(centre) >= 2:
        b0, b1 = np.array(centre[0]["biais"]), np.array(centre[-1]["biais"])
        dt = (centre[-1]["debut"] - centre[0]["debut"]) / 60
        out["derive"] = dict(passages=[dict(t=(r["debut"] - centre[0]["debut"]), biais=r["biais"],
                                            exactitude=r["exactitude"]) for r in centre],
                             deplacement=float(np.linalg.norm(b1 - b0)),
                             vitesse_par_min=float(np.linalg.norm(b1 - b0) / dt) if dt > 0 else float("nan"))

    # essais douteux : dispersion anormale (l'utilisateur a peut-être quitté la cible des yeux)
    med_sd = float(np.median(sd))
    out["douteux"] = [r["index"] for r in ok if r["sd"] > 3 * med_sd and r["sd"] > 0.01 * u.diag]
    return out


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
        for nom, pts, ok in (("filtre", d.g, d.valide), ("brut", d.r, d.brut_ok)):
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
        ok = m & d.valide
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
        okb = ok & d.brut_ok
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


def analyser_tete(d, essais, w, h, fix):
    if not essais:
        return {}
    e = essais[0]
    m = d.masque("tete", e.index) & (d.t >= e.debut + e.exclusion)
    ok = m & d.valide
    out = dict(n=int(m.sum()), n_valides=int(ok.sum()))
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
            mm = d.masque("fixation", r["index"]) & (d.t >= r["debut"] + protocole.FIX_ETABLISSEMENT) & d.valide
            ref.append(np.linalg.norm(d.g[mm] - np.array(r["cible_px"]), axis=1))
    if ref:
        out["erreur_reference"] = float(np.concatenate(ref).mean())
        out["rapport"] = out["erreur_moyenne"] / max(out["erreur_reference"], 1e-6)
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
        fd = np.isfinite(dist)
        if fd.sum() > 10:
            out["amplitude_distance"] = float(np.percentile(dist[fd], 95) - np.percentile(dist[fd], 5))
        out["_yaw"], out["_pitch"], out["_dist"] = yaw, pitch, dist
    out["_t"], out["_err"] = d.t[ok] - e.debut, err
    return out


def analyser_selection(d, essais, w, h, session):
    """Rejoue le regard enregistré dans la logique de sélection de l'application (Selecteur)."""
    from ..interface import DROITE, GAUCHE, MORTE
    from ..main import Selecteur
    disp = protocole.disposition(w, h, session["disposition"])
    duree_clic = session["duree_clic"]
    delai = session["delai_perte_regard"]
    res = []
    for e in essais:
        m = d.masque("selection", e.index)
        idx = np.nonzero(m)[0]
        sel = Selecteur()
        dernier_valide, regard = None, None
        avant = np.nonzero((d.t < e.debut) & d.valide)[0]
        if len(avant):
            dernier_valide, regard = d.t[avant[-1]], d.g[avant[-1]]
        declenche, dans_case, total = None, 0, 0
        for i in idx:
            t = d.t[i]
            if d.valide[i]:
                dernier_valide, regard = t, d.g[i]
            ok = dernier_valide is not None and t - dernier_valide <= delai
            cible, duree = None, None
            if ok:
                gx = min(max(regard[0] / w, 0.0), 1.0) * (w - 1)
                gy = min(max(regard[1] / h, 0.0), 1.0) * (h - 1)
                cible = disp.zone_at(gx, gy)
                if cible != MORTE:
                    duree = duree_clic
                if t - e.debut >= 0.5:
                    total += 1
                    dans_case += cible == e.zone
            elif t - e.debut >= 0.5:
                total += 1
            if declenche is None and sel.update(cible, t, duree, repeter=cible in (GAUCHE, DROITE)):
                declenche = (cible, t - e.debut)
        r = dict(index=e.index, zone=e.zone, debut=e.debut,
                 part_dans_case=dans_case / total if total else float("nan"))
        if declenche is None:
            r["resultat"], r["zone_declenchee"], r["temps"] = "aucun", None, float("nan")
        else:
            r["zone_declenchee"], r["temps"] = declenche
            r["resultat"] = "réussi" if declenche[0] == e.zone else "erreur"
        res.append(r)
    n = len(res)
    k = sum(r["resultat"] == "réussi" for r in res)
    temps = [r["temps"] for r in res if r["resultat"] == "réussi"]
    return dict(essais=res, n=n, reussis=k, erreurs=sum(r["resultat"] == "erreur" for r in res),
                aucun=sum(r["resultat"] == "aucun" for r in res), taux=k / n if n else float("nan"),
                ic95=wilson(k, n), temps_median=float(np.median(temps)) if temps else float("nan"),
                surcout=float(np.median(temps)) - duree_clic if temps else float("nan"),
                duree_clic=duree_clic, part_dans_case=float(np.nanmean([r["part_dans_case"] for r in res]))
                if res else float("nan"))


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
    for t, v in zip(d.t, d.valide):
        if not v and debut is None:
            debut = t
        elif v and debut is not None:
            trous.append(t - debut)
            debut = None
    out["nb_trous"] = len(trous)
    out["trou_max"] = float(max(trous)) if trous else 0.0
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
    fix, ech, pou, tete, sel, sig = (r.get(k, {}) for k in ("fixation", "echelons", "poursuite", "tete",
                                                            "selection", "signal"))
    crit = []

    def ajoute(nom, valeur_txt, niveau, explication):
        crit.append(dict(critere=nom, valeur=valeur_txt, niveau=niveau,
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
        ajoute("Exactitude (écart moyen à la cible)", f"{u.texte(e)}  (IC95 {ic[0]:.0f}–{ic[1]:.0f} px)", niv, ref)
    if "sd_moyenne" in fix:
        s = fix["sd_moyenne"]
        niv = _niveau(u.deg(s), [0.3, 0.7, 1.5]) if u.angulaire else _niveau(s / u.diag * 100, [0.5, 1.2, 2.5])
        ajoute("Stabilité en fixation (écart-type)", u.texte(s), niv,
               f"bruit brut (avant filtre) : {u.texte(fix.get('sd_brut_moyenne', float('nan')))}")
    if "retard" in pou:
        niv = _niveau(pou["retard"], [0.10, 0.20, 0.35])
        ajoute("Réactivité (retard en poursuite)", f"{pou['retard'] * 1000:.0f} ms", niv,
               f"dont filtre ≈ {max(0, pou['retard'] - pou.get('retard_brut', 0)) * 1000:.0f} ms ; "
               f"temps pour atteindre 90 % d'un saut : {ech.get('filtre', {}).get('t90', float('nan')) * 1000:.0f} ms "
               "(latence saccadique humaine ≈ 200 ms comprise)")
    if "rapport" in tete:
        niv = _niveau(tete["rapport"], [1.3, 1.8, 2.5])
        amp = tete.get("amplitude_yaw")
        expl = f"erreur ×{tete['rapport']:.1f} par rapport à la tête immobile"
        if amp is not None:
            expl += f" (amplitude réalisée : yaw {amp:.0f}°, pitch {tete.get('amplitude_pitch', 0):.0f}°)"
            if amp < 8:
                expl += " — mouvement trop faible pour conclure"
        ajoute("Robustesse aux mouvements de tête", u.texte(tete["erreur_moyenne"]), niv, expl)
    if "perte_globale" in sig:
        p = sig["perte_globale"] * 100
        ajoute("Perte de données", f"{p:.1f} %", _niveau(p, [3, 8, 15]),
               f"{sig.get('frequence', float('nan')):.0f} mesures/s, plus longue interruption "
               f"{sig.get('trou_max', 0) * 1000:.0f} ms")
    if sel.get("n"):
        ic = sel["ic95"]
        niv = _niveau(sel["taux"], [0.99, 0.95, 0.85], inverse=True)
        if sel["erreurs"] and niv is not None:
            niv = max(niv, 1)
        ajoute("Clics par fixation réussis", f"{sel['reussis']}/{sel['n']} ({sel['taux'] * 100:.0f} %)", niv,
               f"IC95 {ic[0] * 100:.0f}–{ic[1] * 100:.0f} % ; {sel['erreurs']} mauvaise(s) case(s), "
               f"{sel['aucun']} non déclenché(s) ; temps médian {sel['temps_median']:.2f} s "
               f"(durée de fixation {sel['duree_clic']:.1f} s)")
    if "grilles" in r and r["grilles"]:
        actuelle = r.get("grille_actuelle")
        if actuelle is not None:
            niv = _niveau(actuelle["dans_la_case"], [0.99, 0.95, 0.85], inverse=True)
            ajoute(f"Marge de la grille actuelle ({actuelle['grille']})",
                   f"{actuelle['dans_la_case'] * 100:.1f} % des mesures dans la bonne case", niv,
                   "erreurs mesurées en fixation replacées au centre de chaque case")

    # --- texte de conclusion ---
    lignes = []
    if "rayons" in fix:
        r95 = fix["rayons"]["r95"]
        lignes.append(f"95 % des mesures tombent à moins de {u.texte(r95)} du point réellement regardé : "
                      f"une cible doit mesurer au moins ≈ {u.texte(2 * r95)} de diamètre pour être visée de façon "
                      f"fiable (99 % : {u.texte(2 * fix['rayons']['r99'])}).")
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
    if fix.get("derive") and np.isfinite(fix["derive"].get("vitesse_par_min", float("nan"))):
        dv = fix["derive"]
        if dv["deplacement"] > max(0.6 * fix.get("exactitude_moyenne", 0), 0.01 * u.diag):
            lignes.append(f"Dérive notable au cours de la séance : le centre s'est déplacé de {u.texte(dv['deplacement'])} "
                          f"en {dv['passages'][-1]['t'] / 60:.1f} min — la recalibration au clic est utile.")
    if sel.get("n"):
        lo = sel["ic95"][0]
        if sel["taux"] == 1:
            lignes.append(f"Tous les clics simulés ont réussi ; avec {sel['n']} essais, on peut seulement affirmer "
                          f"(à 95 %) que le taux réel dépasse {lo * 100:.0f} %.")
        else:
            lignes.append(f"Taux de clics réussis : {sel['taux'] * 100:.0f} % (le taux réel est, à 95 %, entre "
                          f"{sel['ic95'][0] * 100:.0f} et {sel['ic95'][1] * 100:.0f} %).")
    niveaux = [c["niveau"] for c in crit if c["niveau"] is not None]
    critiques = [c["niveau"] for c in crit if c["niveau"] is not None
                 and c["critere"].startswith(("Clics", "Marge", "Exactitude"))]
    global_niv = max(critiques) if critiques else (max(niveaux) if niveaux else None)
    verdict = {0: "Confiance élevée : le dispositif est fiable pour cette interface et cet utilisateur.",
               1: "Confiance bonne : utilisable au quotidien, quelques erreurs ponctuelles possibles.",
               2: "Confiance limitée : utilisable avec de grandes cibles et une durée de fixation confortable ; "
                  "prévoir un moyen d'annuler.",
               3: "Confiance faible : trop d'erreurs pour un usage autonome dans ces conditions "
                  "(recalibrer, améliorer l'éclairage, agrandir les cibles)."}.get(global_niv, "Mesures insuffisantes.")

    # fiabilité de la mesure elle-même
    limites = []
    if fix.get("douteux"):
        limites.append(f"{len(fix['douteux'])} fixation(s) à dispersion anormale (n° {', '.join(map(str, fix['douteux']))}) : "
                       "l'utilisateur a peut-être quitté la cible des yeux ; elles sont gardées dans les calculs.")
    if sig.get("perte_globale", 0) > 0.15:
        limites.append("Perte de données élevée : les moyennes reposent sur moins de mesures que prévu.")
    if r.get("interrompu"):
        limites.append("Passation interrompue avant la fin : certaines phases manquent.")
    if not u.physique:
        limites.append("Taille physique de l'écran inconnue : résultats en pixels seulement (option --ecran-cm).")
    return dict(criteres=crit, conclusions=lignes, verdict=verdict, niveau_global=global_niv, limites=limites)


# --- Point d'entrée -----------------------------------------------------------------------------
def analyser(session, lignes):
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
             graine=session.get("graine"),
             unites=dict(px_par_cm=u.px_par_cm, distance_cm=distance, source_distance=source if distance else None,
                         largeur_cm=session["ecran"].get("largeur_cm"),
                         source_ecran=session["ecran"].get("source_largeur")))
    r["signal"] = analyser_signal(d, phases)
    r["fixation"] = analyser_fixations(d, par_nom.get("fixation", []), w, h, u)
    r["echelons"] = analyser_echelons(d, par_nom.get("fixation", []), w, h)
    r["poursuite"] = analyser_poursuite(d, par_nom.get("poursuite", []), w, h, u)
    r["tete"] = analyser_tete(d, par_nom.get("tete", []), w, h, r["fixation"])
    if par_nom.get("selection"):
        r["selection"] = analyser_selection(d, par_nom["selection"], w, h, session)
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
