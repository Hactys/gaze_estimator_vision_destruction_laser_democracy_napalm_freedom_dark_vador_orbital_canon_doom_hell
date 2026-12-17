"""Évaluation hors ligne des sources d'apparence (vignettes des yeux) pour le regard vertical.

Il faut une passation faite avec `eyetracker-banc --v2 --enregistrer-yeux` : les vignettes de la
calibration sont dans `echantillons_calibration.npz`, celles des mesures dans `yeux.npz`.

Chaque source remplace φ' (angle vertical corrigé de l'œil dans la tête) dans le modèle 3D de la v2,
qui garde l'écran, la pose de la tête et l'horizontale (voir vertical.logo_source) :

1. **LOGO calibration** : une cible fixe laissée de côté à la fois ;
2. **transfert** : appris sur toute la calibration, appliqué aux fixations de la passation (avec la
   dérive réelle entre les deux) ; la v2 recalculée sur les mêmes images sert de référence ;
3. **coût** par image : extraction des vignettes dans une image 1280 × 720, caractéristiques et
   prédiction, une image à la fois.

    PYTHONPATH=src python -m eyetracker.banc.yeux resultats_banc/DOSSIER [--sans-cnn] [--json f]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from .. import apparence
from .. import utils_v2 as u2
from ..vignettes import vignettes_yeux
from . import analyse, vertical


def _cnn():
    return apparence.PetitCNN()


# nom -> (caractéristiques : (vignettes, signaux) -> x, fabrique du régresseur)
SOURCES = {
    "pixels (ridge sur ACP)": (lambda v, s: apparence.pixels(v), lambda: apparence.RidgeACP(20)),
    "profils d'intensité (ridge sur ACP)": (lambda v, s: apparence.profils(v), lambda: apparence.RidgeACP(20)),
    "φ + pixels (ridge sur ACP)": (lambda v, s: np.column_stack([s["phi"] * 100, apparence.pixels(v)]),
                                   lambda: apparence.RidgeACP(21)),
    "CNN (numpy)": (lambda v, s: v.reshape(len(v), -1), _cnn),
}


def sous_ensemble(cal, masque):
    """Calibration (dict de vertical.charger_calibration) restreinte à un masque d'échantillons."""
    out = {k: (v[masque] if isinstance(v, np.ndarray) and len(v) == len(masque) else v)
           for k, v in cal.items() if not k.startswith("_")}
    out["signaux"] = {k: v[masque] for k, v in cal["signaux"].items()}
    out["obs"] = u2.subset(cal["obs"], masque)
    return out


def charger_calibration(dossier):
    """vertical.charger_calibration, restreinte aux échantillons qui ont des vignettes (`vignettes`
    (n, 2, h, w) en plus), ou None sans vignettes."""
    cal = vertical.charger_calibration(dossier)
    if cal is None or "vignettes" not in cal:
        return None
    ok = cal.pop("vignettes_ok")
    return sous_ensemble(cal, ok)


def tete_de_calibration(dossier, taille_image):
    c = np.load(Path(dossier) / "calibration.npz")
    w, h = (int(v) for v in taille_image)
    return u2.HeadModel(c["pts"], c["eyes"], u2.Camera(w, h, float(c["f_ratio"]) * w))


def charger_fixations_yeux(dossier, tete):
    """Mesures de la phase de fixations qui ont des vignettes (yeux.npz) : obs (modèle de tête de la
    calibration), vignettes, cible, groupe ; ou None."""
    dossier = Path(dossier)
    if not (dossier / "yeux.npz").exists():
        return None
    y = np.load(dossier / "yeux.npz")
    session, lignes = analyse.charger(dossier)
    essais = {e["index"]: e for p in session["phases"] if p["nom"] == "fixation" for e in p["essais"]}
    obs, vign, cibles, groupes, bvs, aps = [], [], [], [], [], []
    for k, i in enumerate(y["ligne"]):
        li = lignes[int(i)]
        e = essais.get(li["essai"]) if li["phase"] == "fixation" else None
        if e is None or not li["valide"] or li["t"] < e["debut"] + e["exclusion"]:
            continue
        lmk = np.zeros((vertical.N_LANDMARKS, 3))
        lmk[y["indices"]] = y["landmarks"][k]
        o = tete.observe(lmk)
        bv, ap = li.get("bv", np.nan), li.get("ap", np.nan)
        if o is None or not (np.isfinite(bv) and np.isfinite(ap)):
            continue
        obs.append(o)
        vign.append(y["vignettes"][k])
        cibles.append(e["cible"])
        groupes.append(e["index"])
        bvs.append(bv)
        aps.append(ap)
    if not obs:
        return None
    o = u2.stack_obs(obs, bvs, aps)
    return {"obs": o, "vignettes": np.array(vign), "cible": np.array(cibles, dtype=float),
            "groupe": np.array(groupes), "signaux": {"phi": o["ang"][:, 1], "theta": o["ang"][:, 0]},
            "hauteur": float(session["ecran"]["h"])}


def transfert(cal, fix, x_cal, x_fix, fabrique, hauteur):
    """Modèle de la v2 appris sur toute la calibration ; φ' de la source appris sur toute la
    calibration ; tous deux appliqués aux fixations. (v2, source) : erreurs_par_cible."""
    poids = u2.group_weights(cal["groupe"], cal["type"])
    m = u2.GeoGazeModel().fit(cal["obs"], cal["cible"], poids)
    _, phi_vise = u2.GeoGazeModel.viser(m.p, cal["obs"], cal["cible"])
    reg = fabrique().fit(x_cal, phi_vise, poids)
    th, _ = u2.GeoGazeModel.corriger(m.p, fix["obs"], m.ap_ref)
    y_src = u2.GeoGazeModel.projeter(m.p, fix["obs"], th, reg.predict(x_fix))[:, 1]
    y_v2 = m.predict(fix["obs"])[:, 1]
    return (vertical.erreurs_par_cible(y_v2, fix["cible"][:, 1], fix["groupe"], hauteur),
            vertical.erreurs_par_cible(y_src, fix["cible"][:, 1], fix["groupe"], hauteur))


def cout_ms(extraire, fabrique, cal, x_cal, n=50):
    """Coût d'une image (ms) : vignettes dans une image 1280 × 720, caractéristiques, prédiction."""
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (720, 1280, 3)).astype(np.uint8)
    lmk = np.zeros((vertical.N_LANDMARKS, 3))
    lmk[:, :2] = rng.uniform(300, 900, (vertical.N_LANDMARKS, 2))
    reg = fabrique().fit(x_cal, cal["signaux"]["phi"])
    sig1 = {k: v[:1] for k, v in cal["signaux"].items()}
    t0 = time.perf_counter()
    for _ in range(n):
        vignettes_yeux(image, lmk)
        reg.predict(extraire(cal["vignettes"][:1], sig1))
    return (time.perf_counter() - t0) / n * 1000


def evaluer(dossier, sources=None, cnn=True):
    """Toutes les mesures d'une passation avec vignettes (dict sérialisable en JSON)."""
    cal = charger_calibration(dossier)
    if cal is None:
        raise ValueError(f"{dossier} : pas de vignettes dans la calibration (passation faite sans --enregistrer-yeux ?)")
    session, _ = analyse.charger(dossier)
    h = float(session["ecran"]["h"])
    sources = dict(SOURCES if sources is None else sources)
    if not cnn:
        sources = {k: v for k, v in sources.items() if "CNN" not in k}
    e = np.load(Path(dossier) / "echantillons_calibration.npz")
    fix = None
    if (Path(dossier) / "calibration.npz").exists():
        fix = charger_fixations_yeux(dossier, tete_de_calibration(dossier, e["taille_image"]))
    out = {"dossier": str(dossier), "n_calibration": int(len(cal["cible"])),
           "n_fixations": 0 if fix is None else int(len(fix["cible"])),
           "logo": {"v2": vertical.logo_v2(cal, h), "φ seul": vertical.logo_source(
               cal, vertical.colonnes_calibration(cal, ["phi"]), h)}, "transfert": {}, "cout_ms": {}}
    for nom, (extraire, fabrique) in sources.items():
        x_cal = extraire(cal["vignettes"], cal["signaux"])
        out["logo"][nom] = vertical.logo_source(cal, x_cal, h, fabrique)
        out["cout_ms"][nom] = cout_ms(extraire, fabrique, cal, x_cal)
        if fix is not None:
            ref, src = transfert(cal, fix, x_cal, extraire(fix["vignettes"], fix["signaux"]), fabrique, h)
            out["transfert"]["v2"] = ref
            out["transfert"][nom] = src
    return out


def texte(res):
    li = [f"## {res['dossier']}", "", f"{res['n_calibration']} images de calibration, "
          f"{res['n_fixations']} images de fixation avec vignettes.", "",
          "| Source de φ' | LOGO calibration : exactitude y / écart-type (px) | transfert → passation (px) | coût (ms/image) |",
          "| --- | --- | --- | --- |"]
    for nom, r in res["logo"].items():
        t = res["transfert"].get(nom)
        c = res["cout_ms"].get(nom)
        li.append(f"| {nom} | {r[0]:.0f} / {r[2]:.0f} | " + ("—" if t is None else f"{t[0]:.0f} / {t[2]:.0f}")
                  + " | " + ("—" if c is None else f"{c:.2f}") + " |")
    return "\n".join(li) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description="Sources d'apparence (vignettes des yeux) pour le regard vertical.")
    p.add_argument("dossiers", nargs="+", help="passations faites avec --enregistrer-yeux")
    p.add_argument("--sans-cnn", action="store_true", help="ne pas entraîner le CNN (plus rapide)")
    p.add_argument("--json", help="écrit aussi les résultats bruts dans ce fichier")
    a = p.parse_args(argv)
    res = [evaluer(d, cnn=not a.sans_cnn) for d in a.dossiers]
    for r in res:
        print(texte(r))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
