"""Rejeu hors ligne de filtres temporels sur les passations du banc.

`mesures.csv` enregistre le regard brut (rx, ry) et filtré (gx, gy) de chaque image : on rejoue un
filtre sur le brut réel, on remplace le filtré, puis on relance l'analyse du banc (fixations, sauts de
cible, poursuite, sélection avec `main.Selecteur`) pour comparer les filtres sur le même signal.

    python -m eyetracker.banc.filtres resultats_banc/2026-12-16_10h42_v2 ... [--filtres oneeuro saccade:seuil=0.08,min_cutoff=0.3 kalman]
"""
import argparse
import math
from pathlib import Path

import numpy as np

from ..filtre_regard import FiltreKalman, FiltreSaccade, OneEuro2D
from ..utils import COUPURE_RESET_S, ONE_EURO_D_CUTOFF
from . import analyse


def fabrique(nom, session, **surcharges):
    """Filtre de nom `nom` (oneeuro, saccade ou kalman), réglé comme la session sauf `surcharges`."""
    f = session.get("filtres") or {}
    if nom == "kalman":
        return FiltreKalman(**surcharges)
    kw = dict(min_cutoff=f.get("min_cutoff", 0.6), beta=f.get("beta", 3.0), d_cutoff=ONE_EURO_D_CUTOFF,
              min_cutoff_y=f.get("min_cutoff_y") or None)
    kw.update(surcharges)
    return (FiltreSaccade if nom == "saccade" else OneEuro2D)(**kw)


def rejouer_filtre(lignes, filtre, coupure=COUPURE_RESET_S):
    """Copie de `lignes` dont le regard filtré (gx, gy) est celui de `filtre` appliqué au brut (rx, ry).
    Le filtre repart de zéro après une image sans mesure ou un trou de plus de `coupure` secondes."""
    out, dernier = [], None
    for li in lignes:
        li = dict(li)
        if li["valide"] and math.isfinite(li.get("rx", math.nan)) and math.isfinite(li.get("ry", math.nan)):
            if dernier is None or li["t"] - dernier > coupure:
                filtre.reset()
            dernier = li["t"]
            li["gx"], li["gy"] = (float(v) for v in filtre(np.array([li["rx"], li["ry"]]), li["t"]))
        else:
            dernier = None
        out.append(li)
    return out


def _moy(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def metriques(session, lignes):
    """Chiffres de comparaison d'une passation (px et s)."""
    r, _ = analyse.analyser(session, lignes)
    fix = [e for e in r["fixation"]["essais"] if "sd_xy" in e]
    m = dict(sd_x=_moy(e["sd_xy"][0] for e in fix), sd_y=_moy(e["sd_xy"][1] for e in fix),
             s2s=r["fixation"].get("s2s_moyen", math.nan),
             exactitude=r["fixation"].get("exactitude_moyenne", math.nan),
             n_echelons=r["echelons"]["n"])
    ech = r["echelons"]
    if ech["n"]:
        m.update(montee=ech["filtre"]["montee"], montee_brut=ech["brut"]["montee"],
                 retard_saut=ech["retard_filtre"], depassement=ech["filtre"]["depassement"])
    pou = r["poursuite"]
    m["retard_poursuite"] = pou.get("retard", math.nan)
    m["retard_poursuite_brut"] = pou.get("retard_brut", math.nan)
    m["erreur_poursuite"] = pou.get("erreur_moyenne", math.nan)
    sel = r.get("selection")
    if sel:
        m.update(clics_n=sel["n"], reussis=sel["reussis"], erreurs=sel["erreurs"], aucun=sel["aucun"],
                 temps_clic=sel["temps_median"])
    return m


def comparer(dossiers, filtres, surcharges=None):
    """{dossier: {nom du filtre: métriques}}. `filtres` : {nom d'affichage: (type, surcharges)}."""
    res = {}
    for d in dossiers:
        session, lignes = analyse.charger(d)
        res[Path(d).name] = {nom: metriques(session, rejouer_filtre(lignes, fabrique(type_, session, **sur)))
                             for nom, (type_, sur) in filtres.items()}
    return res


COLONNES = [("sd_x", "sd x", "{:.0f}"), ("sd_y", "sd y", "{:.0f}"), ("s2s", "s2s", "{:.0f}"),
            ("montee", "montée", "{:.2f}"), ("retard_saut", "ret.saut", "{:.3f}"),
            ("retard_poursuite", "ret.pours", "{:.3f}"), ("reussis", "réussis", "{:.0f}"),
            ("erreurs", "erreurs", "{:.0f}"), ("aucun", "aucun", "{:.0f}")]


def tableau(res):
    lignes = []
    for dossier, par_filtre in res.items():
        lignes.append(f"\n{dossier}")
        lignes.append("| filtre | " + " | ".join(c[1] for c in COLONNES) + " |")
        lignes.append("|" + " --- |" * (len(COLONNES) + 1))
        for nom, m in par_filtre.items():
            lignes.append(f"| {nom} | " + " | ".join(
                fmt.format(m[k]) if k in m and m[k] == m[k] else "-" for k, _, fmt in COLONNES) + " |")
    return "\n".join(lignes)


def lire_filtre(texte):
    """« type » ou « type:cle=val,cle=val » -> (nom d'affichage, (type, surcharges))."""
    type_, _, reste = texte.partition(":")
    sur = {k: float(v) for k, v in (c.split("=") for c in reste.split(",") if c)}
    return texte, (type_, sur)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("dossiers", nargs="+")
    p.add_argument("--filtres", nargs="*", default=["oneeuro", "saccade", "kalman"],
                   help="type[:cle=val,...], type parmi oneeuro, saccade, kalman")
    a = p.parse_args(argv)
    print(tableau(comparer(a.dossiers, dict(lire_filtre(t) for t in a.filtres))))


if __name__ == "__main__":
    main()
