"""Rapport HTML autonome d'une passation (figures matplotlib intégrées en PNG), et comparaison de passations."""
import base64
import html
import io
import json
import math
import warnings
from pathlib import Path

import numpy as np

from . import analyse, protocole
from .protocole import Unites

# couleurs : mesure filtrée / mesure brute / cible (neutre) ; statuts des verdicts
BLEU, ORANGE, AQUA, GRIS, ENCRE = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919"
STATUTS = ["#1f8a3b", "#5aa02c", "#d98a00", "#d23b3b"]


def _esc(s):
    return html.escape(str(s))


def _f(x, fmt="{:.0f}", vide="—"):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return vide
    return fmt.format(x)


# --- Figures ------------------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": ENCRE,
                         "xtick.color": "#555555", "ytick.color": "#555555", "axes.grid": True,
                         "grid.color": "#eeeeee", "grid.linewidth": 0.8, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    return plt


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def fig_carte(r, d, w, h, session):
    """Cibles, nuage des mesures, position moyenne et ellipse de dispersion de chaque fixation."""
    plt = _plt()
    from matplotlib.patches import Ellipse, Rectangle
    fig, ax = plt.subplots(figsize=(8, 8 * h / w + 0.4))
    ax.add_patch(Rectangle((0, 0), w, h, fill=False, ec="#999999", lw=1))
    excl = {e.index: e.exclusion for p in analyse.phases_session(session) for e in p.essais if p.nom == "fixation"}
    for e in r["fixation"]["essais"]:
        if "moyenne" not in e:
            continue
        m = d.masque("fixation", e["index"]) & (d.t >= e["debut"] + excl.get(e["index"], protocole.FIX_ETABLISSEMENT))
        mc = m & d.valide & d.fenetre
        ax.scatter(d.g[mc, 0], d.g[mc, 1], s=5, color=GRIS, alpha=0.5, lw=0, marker="x")
        m &= d.propre
        ax.scatter(d.g[m, 0], d.g[m, 1], s=3, color=BLEU, alpha=0.18, lw=0)
        (cx, cy), (mx, my) = e["cible_px"], e["moyenne"]
        ax.annotate("", xy=(mx, my), xytext=(cx, cy), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.6))
        if e.get("ellipse"):
            a, b, ang = e["ellipse"]
            ax.add_patch(Ellipse((mx, my), 2 * a, 2 * b, angle=ang, fill=False, ec=BLEU, lw=1.2))
        ax.plot(cx, cy, marker="+", color=ENCRE, ms=12, mew=1.6)
        ax.plot(mx, my, "o", color=BLEU, ms=4, mec="white", mew=1)
    ax.set_xlim(-0.03 * w, 1.03 * w)
    ax.set_ylim(1.03 * h, -0.03 * h)
    ax.set_aspect("equal")
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")
    ax.plot([], [], "+", color=ENCRE, ms=10, label="cible")
    ax.plot([], [], "o", color=BLEU, ms=4, label="position moyenne mesurée (+ ellipse 68 %)")
    ax.plot([], [], color=ORANGE, label="biais (cible → moyenne)")
    ax.plot([], [], "x", color=GRIS, ms=4, label="images d'une fenêtre de clignement (exclues)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    return _png(fig)


def fig_repartition(r, u):
    """Fonction de répartition de l'erreur par échantillon : quelle taille de cible pour quel taux ?"""
    plt = _plt()
    fx = r["fixation"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for nom, e, c, ls in (("filtrée (ce que voit l'interface)", np.linalg.norm(fx["_erreurs_vec"], axis=1), BLEU, "-"),
                          ("brute (avant filtre One Euro)", fx.get("_erreurs_brutes", np.empty(0)), ORANGE, "-"),
                          ("filtrée, clignements compris", fx.get("_erreurs_avec", np.empty(0)), BLEU, ":")):
        if len(e):
            x = np.sort(e)
            ax.plot(x, np.arange(1, len(x) + 1) / len(x) * 100, color=c, lw=2, ls=ls, label=nom)
    r95 = fx["rayons"]["r95"]
    ax.axhline(95, color=GRIS, lw=1, ls="--")
    ax.axvline(r95, color=GRIS, lw=1, ls="--")
    ax.text(r95, 50, f"  95 % des mesures à moins de\n  {u.texte(r95)}", color=ENCRE, va="center")
    ax.set_xlabel("rayon autour du point regardé (px)")
    ax.set_ylabel("% des mesures à l'intérieur")
    ax.set_ylim(0, 101)
    ax.set_xlim(0, max(3 * r95, fx["rayons"]["r99"] * 1.1))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    return _png(fig)


def fig_echelons(r):
    plt = _plt()
    ech = r["echelons"]
    t = ech["_temps"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for courbes, c, nom in ((ech["_courbes_brut"], ORANGE, "brute"), (ech["_courbes"], BLEU, "filtrée")):
        if len(courbes):
            for s in courbes:
                ax.plot(t, s, color=c, lw=0.6, alpha=0.25)
            with warnings.catch_warnings():  # instants où aucun essai n'a de mesure
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(courbes, axis=0)
            ax.plot(t, med, color=c, lw=2.2, label=f"médiane, mesure {nom}")
    for y in (0.1, 0.5, 0.9):
        ax.axhline(y, color=GRIS, lw=0.8, ls=":")
    ax.axvline(0, color=ENCRE, lw=1)
    ax.text(0.01, 1.25, " apparition de la nouvelle cible", color=ENCRE, va="top")
    ax.set_ylim(-0.3, 1.35)
    ax.set_xlabel("temps depuis le changement de cible (s)")
    ax.set_ylabel("progression vers la nouvelle cible")
    ax.legend(loc="lower right")
    return _png(fig)


def fig_poursuite(r):
    plt = _plt()
    essais = [e for e in r["poursuite"]["essais"] if "_t" in e]
    if not essais:
        return None
    fig, axes = plt.subplots(len(essais), 2, figsize=(9, 2.6 * len(essais)), squeeze=False)
    for i, e in enumerate(essais):
        for k, nom in enumerate(("x", "y")):
            ax = axes[i, k]
            ax.plot(e["_t"], e["_cible"][:, k], color=GRIS, lw=2.5, label="cible")
            if e.get("_mesure_brute") is not None:
                tb, pb = e["_mesure_brute"]
                ax.plot(tb, pb[:, k], color=ORANGE, lw=1, alpha=0.8, label="brute")
            ax.plot(e["_t"], e["_mesure"][:, k], color=BLEU, lw=1.6, label="filtrée")
            ax.set_title(f"{e['nom']} — {nom} (retard {e['retard'] * 1000:.0f} ms)", fontsize=9, loc="left")
            ax.set_ylabel(f"{nom} (px)")
            if i == len(essais) - 1:
                ax.set_xlabel("temps (s)")
    fig.tight_layout()
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3)
    return _png(fig)


def fig_tete(r):
    """Erreur et pose au fil du temps, puis déplacement du regard en fonction de chaque angle de la tête :
    pente mesurée contre pente « sans compensation » (1° de rotation = 1° d'angle visuel)."""
    plt = _plt()
    te = r["tete"]
    if "_t" not in te:
        return None
    a_pose = "_yaw" in te and "_proj_yaw" in te
    if not a_pose:
        fig, ax = plt.subplots(figsize=(7, 2.6))
        ax.plot(te["_t"], te["_err"], color=BLEU, lw=1.5)
        ax.set_ylabel("erreur (px)")
        ax.set_xlabel("temps (s)")
        return _png(fig)
    fig = plt.figure(figsize=(9, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.45, wspace=0.28)
    ax = fig.add_subplot(gs[0, :])
    ax.plot(te["_t"], te["_err"], color=BLEU, lw=1.5, label="erreur (px)")
    if "erreur_reference" in te:
        ax.axhline(te["erreur_reference"], color=GRIS, ls="--", lw=1.2, label="référence tête immobile")
    ax.set_ylabel("erreur (px)")
    ax2 = ax.twinx()
    ax2.plot(te["_t"], te["_yaw"] - np.nanmedian(te["_yaw"]), color=ORANGE, lw=1.2, label="yaw (°)")
    ax2.plot(te["_t"], te["_pitch"] - np.nanmedian(te["_pitch"]), color=AQUA, lw=1.2, label="pitch (°)")
    ax2.set_ylabel("rotation de la tête (°)")
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4)
    ax.set_xlabel("temps (s)")
    ref = te.get("px_par_degre")
    for k, (axe, coul) in enumerate((("yaw", ORANGE), ("pitch", AQUA))):
        ax = fig.add_subplot(gs[1, k])
        x, y = te[f"_proj_{axe}"]
        ax.scatter(x, y, s=6, color=coul, alpha=0.5, lw=0)
        xx = np.array([np.nanmin(x), np.nanmax(x)])
        ax.plot(xx, te[f"pente_{axe}"] * xx, color=ENCRE, lw=1.8, label=f"mesuré : {te[f'pente_{axe}']:.0f} px/°")
        if ref:
            ax.plot(xx, ref * xx, color=GRIS, lw=1.2, ls="--", label=f"sans compensation : {ref:.0f} px/°")
        ax.set_xlabel(f"{axe} (° par rapport à la médiane)")
        if k == 0:
            ax.set_ylabel("déplacement du regard mesuré (px)")
        ax.legend(loc="upper left", fontsize=8)
    return _png(fig)


def fig_derive(r):
    """Biais de chaque fixation au fil du temps (ramené au centre de l'écran) et droite de régression."""
    der = r.get("derive") or {}
    if "_t" not in der:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), sharex=True)
    t, b = der["_t"], der["_biais"]
    sel = np.array([x == "selection" for x in der["_type"]])
    for k, nom in enumerate(("x", "y")):
        ax = axes[k]
        ax.scatter(t[~sel], b[~sel, k], s=14, color=BLEU, label="fixations")
        if sel.any():
            ax.scatter(t[sel], b[sel, k], s=14, color=ORANGE, marker="s", label="essais de sélection")
        a = np.polyfit(t, b[:, k], 1) if len(t) > 2 else None
        if a is not None:  # même pente que la régression complète ; ordonnée recalée pour l'affichage
            xx = np.array([t.min(), t.max()])
            y0 = np.mean(b[:, k]) - der["pente"][k] * np.mean(t)
            ax.plot(xx, y0 + der["pente"][k] * xx, color=ENCRE, lw=1.5)
        lo, hi = der["pente_ic95"][k]
        ax.set_title(f"biais {nom} : {der['pente'][k]:+.0f} px/min (IC95 {lo:+.0f} à {hi:+.0f})", fontsize=9, loc="left")
        ax.set_xlabel("temps (min)")
        ax.set_ylabel(f"biais {nom} (px)")
    axes[0].legend(loc="best", fontsize=8)
    fig.tight_layout()
    return _png(fig)


def fig_grilles(r):
    plt = _plt()
    g = r.get("grilles") or []
    if not g:
        return None
    fig, ax = plt.subplots(figsize=(7, 3))
    noms = [x["grille"] for x in g]
    vals = [x["dans_la_case"] * 100 for x in g]
    ax.bar(noms, vals, color=BLEU, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=ENCRE)
    ax.axhline(95, color=GRIS, ls="--", lw=1)
    ax.set_ylim(0, 108)
    ax.set_ylabel("% des mesures dans la bonne case")
    ax.set_xlabel("grille (lignes x colonnes)")
    return _png(fig)


# --- HTML ---------------------------------------------------------------------------------------
CSS = """
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#191919;max-width:1000px;margin:2em auto;
padding:0 1.2em;line-height:1.5;background:#fff}
h1{font-size:1.6em;margin-bottom:.1em} h2{margin-top:2em;border-bottom:1px solid #ddd;padding-bottom:.2em}
.sous{color:#666} table{border-collapse:collapse;margin:.8em 0;font-size:.92em}
td,th{border-bottom:1px solid #e4e4e4;padding:.3em .7em;text-align:left;vertical-align:top}
th{background:#f6f6f6} .num{text-align:right;font-variant-numeric:tabular-nums}
.badge{display:inline-block;padding:.05em .6em;border-radius:1em;color:#fff;font-size:.85em;font-weight:600;white-space:nowrap}
.verdict{font-size:1.15em;font-weight:600;padding:.8em 1em;border-left:5px solid;background:#fafafa;margin:1em 0}
.note{color:#555;font-size:.9em} img{max-width:100%} ul.concl li{margin:.35em 0}
.cadre{background:#f7f9fc;border:1px solid #e1e6ef;padding:.6em 1em;border-radius:6px}
"""


def _badge(niveau, libelle):
    coul = STATUTS[niveau] if niveau is not None else "#999999"
    return f'<span class="badge" style="background:{coul}">{_esc(libelle)}</span>'


def _img(b64, alt):
    return f'<p><img alt="{_esc(alt)}" src="data:image/png;base64,{b64}"></p>' if b64 else ""


def _table(entetes, lignes, num=()):
    t = ["<table><tr>" + "".join(f"<th>{_esc(e)}</th>" for e in entetes) + "</tr>"]
    for li in lignes:
        t.append("<tr>" + "".join(f'<td class="{"num" if i in num else ""}">{c}</td>' for i, c in enumerate(li))
                 + "</tr>")
    return "".join(t) + "</table>"


def generer(dossier, session, lignes, figures=True, disposition=None):
    """Analyse la passation, écrit resultats.json et rapport.html dans dossier ; retourne les résultats."""
    dossier = Path(dossier)
    r, u = analyse.analyser(session, lignes, disposition)
    (dossier / "resultats.json").write_text(json.dumps(analyse.sans_prives(r), indent=2, ensure_ascii=False))
    w, h = session["ecran"]["w"], session["ecran"]["h"]
    d = analyse.Donnees(lignes, w, h)
    figs = {}
    if figures:
        try:
            _plt()
        except ImportError:
            figures = False
            print("matplotlib absent : rapport sans figures (pip install -e \".[banc]\").")
    if figures:
        fx = r["fixation"]
        if "_erreurs_vec" in fx:
            figs["carte"] = fig_carte(r, d, w, h, session)
            figs["repartition"] = fig_repartition(r, u)
        if r["echelons"].get("n"):
            figs["echelons"] = fig_echelons(r)
        figs["poursuite"] = fig_poursuite(r)
        figs["tete"] = fig_tete(r)
        figs["derive"] = fig_derive(r)
        figs["grilles"] = fig_grilles(r)
    (dossier / "rapport.html").write_text(_html(r, u, session, figs))
    return r, u


def _ms(x, fmt="{:.0f} ms"):
    return _f(x * 1000 if x is not None and isinstance(x, (int, float)) else None, fmt)


def _pct(x, fmt="{:.0f} %"):
    return _f(x * 100 if x is not None and isinstance(x, (int, float)) else None, fmt)


def _html(r, u, session, figs):
    s = r["synthese"]
    fx, ech, pou, te, sel, sig, lat, der = (r.get(k, {}) for k in ("fixation", "echelons", "poursuite", "tete",
                                                                    "selection", "signal", "latence", "derive"))
    T = u.texte
    o = [f"<!DOCTYPE html><html lang='fr'><head><meta charset='utf-8'><title>Banc eye tracker — "
         f"{_esc(session.get('tracker'))} — {_esc(session.get('date'))}</title><style>{CSS}</style></head><body>"]
    o.append(f"<h1>Banc de mesure de l'eye tracker</h1><p class='sous'>Tracker <b>{_esc(session.get('tracker'))}</b> · "
             f"{_esc(session.get('date'))} · écran {session['ecran']['w']}×{session['ecran']['h']} px</p>")

    # 1. Synthèse
    coul = STATUTS[s["niveau_global"]] if s["niveau_global"] is not None else "#999"
    o.append(f"<h2>1. Synthèse</h2><div class='verdict' style='border-color:{coul}'>{_esc(s['verdict'])}</div>")
    o.append(_table(["Critère", "Mesure", "Verdict", "Détail"],
                    [[_esc(c["critere"]) + (" <span class='note'>*</span>" if c.get("critique") else ""),
                      _esc(c["valeur"]), _badge(c["niveau"], c["libelle"]), _esc(c["explication"])]
                     for c in s["criteres"]]))
    o.append("<p class='note'>* critère qui détermine le verdict global (le pire de ces critères) : exactitude, "
             "clics (mauvaises cases et omissions) et marge de la grille.</p>")
    if s["conclusions"]:
        o.append("<ul class='concl'>" + "".join(f"<li>{_esc(c)}</li>" for c in s["conclusions"]) + "</ul>")
    if s["limites"]:
        o.append("<div class='cadre'><b>Fiabilité de cette mesure</b><ul>"
                 + "".join(f"<li>{_esc(c)}</li>" for c in s["limites"]) + "</ul></div>")

    # 2. Conditions
    un = r["unites"]
    filt = session.get("filtres", {})
    safe = session.get("safe")
    o.append("<h2>2. Conditions de mesure</h2>")
    o.append(_table(["Paramètre", "Valeur"], [
        ["Tracker", _esc(session.get("tracker"))],
        ["Calibration", _esc(session.get("calibration") or "—")],
        ["Durée de la calibration", (f"{session['duree_calibration']:.1f} s" if session.get("duree_calibration") is not None
                                     else "non mesurée")
                                    + (f" (protocole {_esc(session['protocole_calibration'])})"
                                       if session.get("protocole_calibration") else "")],
        ["Écran", f"{session['ecran']['w']}×{session['ecran']['h']} px"
                  + (f", {un['largeur_cm']:.1f} cm de large ({_esc(un.get('source_ecran') or '')})"
                     if un.get("largeur_cm") else " (taille physique inconnue)")],
        ["Distance œil–écran", f"{un['distance_cm']:.0f} cm ({_esc(un['source_distance'])})"
                               if un.get("distance_cm") else "inconnue"],
        ["1° d'angle visuel", f"{u.px_depuis_deg(1):.0f} px" if u.angulaire else "—"],
        ["Mesures", f"{_f(sig.get('frequence'))} /s (intervalle p95 {_ms(sig.get('intervalle_p95'))}, "
                    f"{_pct(sig.get('images_sautees'), '{:.1f} %')} d'images sautées)"],
        ["Filtre One Euro", f"min_cutoff {filt.get('min_cutoff')} Hz, beta {filt.get('beta')}"],
        ["Durée de fixation (clic)", f"{session.get('duree_clic')} s"],
        ["Tolérance de sortie de case", _f(sel.get("grace"), "{:.2f} s") + (f" ({_esc(sel.get('grace_source'))})"
                                                                            if sel.get("grace_source") else "")],
        ["Mode safe", (f"zone {safe.get('zone')} %, délai {safe.get('delai')} s" if safe.get("actif") else "désactivé")
                      if safe else "non enregistré (non rejoué)"],
        ["Grille de l'interface", "x".join(map(str, session["disposition"]["grille"]))],
        ["Graine (ordre et rythme des cibles)", _esc(session.get("graine")) if session.get("graine") is not None
                                                else "aucune : ordre fixe (ancienne passation)"],
    ]))

    # 3. Exactitude
    if "exactitude_moyenne" in fx:
        av = fx.get("avec_clignements", {})
        excl = protocole.FIX_ETABLISSEMENT
        for p in session.get("phases", []):
            if p["nom"] == "fixation" and p["essais"]:
                excl = p["essais"][0].get("exclusion", excl)
        o.append("<h2>3. Exactitude spatiale (fixations)</h2>")
        o.append(f"<p>{fx['n_exploitables']} fixations exploitables sur {fx['n_essais']}. Les {excl:.1f} premières "
                 "secondes de chaque cible (saccade, convergence du filtre) et les fenêtres de clignement (voir § 4) "
                 "sont exclues.</p>")
        ic = fx["exactitude_ic95"]
        o.append(_table(["Indicateur", "Valeur"], [
            ["Exactitude moyenne", f"{T(fx['exactitude_moyenne'])}"
             + (f" (IC95 % : {ic[0]:.0f}–{ic[1]:.0f} px)" if np.isfinite(ic).all() else "")],
            ["Exactitude médiane / pire cible", f"{T(fx['exactitude_mediane'])} / {T(fx['exactitude_max'])}"],
            ["Erreur horizontale / verticale moyenne", f"{T(fx['exactitude_x'])} / {T(fx['exactitude_y'])}"],
            ["Biais global (x, y)", f"{fx['biais_global'][0]:+.0f} px, {fx['biais_global'][1]:+.0f} px"],
            ["Avec les clignements (moyenne / médiane)", f"{T(av.get('exactitude_moyenne'))} / "
                                                         f"{T(av.get('exactitude_mediane'))}"],
        ]))
        o.append(_img(figs.get("carte"), "Carte des fixations"))
        if fx.get("regions"):
            o.append("<p><b>Selon la région de l'écran</b> <span class='note'>(3 ou 4 cibles par région : "
                     "indicatif)</span></p>" + _table(
                ["Région", "Cibles", "Exactitude moyenne", "médiane"],
                [[k, v["n"], T(v["exactitude"]), T(v.get("mediane"))] for k, v in fx["regions"].items()], num=(1,)))
        dec = fx.get("decomposition")
        if dec:
            o.append("<p><b>D'où vient l'erreur ?</b> Erreur résiduelle si l'on corrigeait (correction apprise sur "
                     "les autres cibles, appliquée à chaque cible laissée de côté) :</p>")
            o.append(_table(["Correction", "Erreur restante", "Interprétation"], [
                ["aucune", T(dec["totale"]), "erreur réelle de l'interface"],
                ["décalage global retiré", T(dec["apres_recentrage"]), "ce qu'apporte un recentrage (Espace)"],
                ["correction affine", T(dec["apres_affine"]), "ce qu'apporterait une meilleure calibration"],
                ["(dispersion propre)", T(dec["dispersion"]), "plancher dû au bruit : rien ne peut descendre en dessous"],
            ]))
        o.append("<details><summary>Détail par cible</summary>" + _table(
            ["n°", "cible (x, y)", "biais (px)", "exactitude", "écart-type", "RMS-S2S", "perte", "clignement"],
            [[e["index"], f"{e['cible'][0]:.2f}, {e['cible'][1]:.2f}",
              f"{e['biais'][0]:+.0f}, {e['biais'][1]:+.0f}" if "biais" in e else "—",
              T(e.get("exactitude")), T(e.get("sd")), _f(e.get("s2s"), "{:.1f} px"), f"{e['perte'] * 100:.0f} %",
              (f"{e['n_clignement']} images exclues (écart-type avec : {_f(e['avec']['sd'])} px)" if e.get("avec")
               else (f"{e['n_clignement']} images exclues" if e.get("n_clignement") else ""))]
             for e in fx["essais"]], num=(0,)) + "</details>")

        # 4. Stabilité
        o.append("<h2>4. Stabilité (précision au sens oculométrique)</h2>")
        rapport_filtre = fx["s2s_brut_moyen"] / max(fx["s2s_moyen"], 1e-6)
        o.append("<p>Moyenne et médiane sur les cibles. La médiane résiste aux quelques cibles touchées par un "
                 "clignement ; la colonne « avec clignements » garde les images des fenêtres de clignement.</p>")
        o.append(_table(["Indicateur", "Filtrée : moyenne / médiane", "Avec clignements", "Brute", "Sens"], [
            ["Écart-type spatial", f"{T(fx['sd_moyenne'])} / {_f(fx.get('sd_mediane'))} px",
             f"{_f(av.get('sd_moyenne'))} / {_f(av.get('sd_mediane'))} px", T(fx.get("sd_brut_moyenne")),
             "tremblement du curseur pendant une fixation"],
            ["RMS échantillon à échantillon", f"{_f(fx['s2s_moyen'], '{:.1f}')} / {_f(fx.get('s2s_median'), '{:.1f}')} px",
             f"{_f(av.get('s2s_moyen'), '{:.1f}')} / {_f(av.get('s2s_median'), '{:.1f}')} px",
             _f(fx["s2s_brut_moyen"], "{:.1f} px"),
             f"bruit image par image ; le filtre le divise par {rapport_filtre:.1f}"],
            ["Aire BCEA 68 %", f"{fx['bcea_moyenne']:.0f} px²", "", "", "surface couverte par le regard en fixation"],
        ]))
        cl = sig.get("clignements")
        if cl:
            o.append("<p><b>Clignements.</b> Une coupure du regard est presque toujours précédée d'une image "
                     "aberrante (paupière qui se ferme sans atteindre le seuil de clignement), puis suivie de "
                     f"300 à 400 ms où le filtre revient de cette image. Les fenêtres de {protocole_ms(analyse.CLIGNEMENT_AVANT)} "
                     f"avant à {protocole_ms(analyse.CLIGNEMENT_APRES)} après chaque coupure, et autour des pics sans "
                     "coupure (clignements non détectés), sont exclues des fixations, de la poursuite et des sauts de "
                     "cible ; les clics, eux, sont rejoués avec.</p>")
            o.append(_table(["Indicateur", "Valeur"], [
                ["Clignements détectés (coupures brèves)", f"{cl['coupures']} ({_f(cl.get('par_minute'), '{:.1f}')} "
                                                           "évènements par minute, pics compris)"],
                ["Pics sans coupure (clignements non détectés)", cl["pics"]],
                ["Coupures précédées d'un saut > " + T(cl["seuil_saut"]), f"{cl['sauts_avant']} / {cl['coupures']} "
                 f"(saut médian {_f(cl.get('saut_avant_median'))} px)"],
                ["Coupures suivies d'un saut > " + T(cl["seuil_saut"]), f"{cl['sauts_apres']} / {cl['coupures']}"],
                ["Images dans une fenêtre de clignement", _pct(cl["part_images"], "{:.1f} %")],
                ["Fixations touchées", ", ".join(f"n° {i}" for i in fx.get("touchees", [])) or "aucune"],
            ]))
        if der:
            lo = [f"{a:+.0f} à {b:+.0f}" for a, b in der["pente_ic95"]]
            fs = der.get("fixations_seules")
            o.append(f"<p><b>Dérive</b> : régression du biais de {der['n']} fixations ({der['n'] - der['n_selection']} "
                     f"cibles fixes, {der['n_selection']} essais de sélection, sur {der['duree_min']:.1f} min) sur le "
                     "temps, la position de la cible en covariable. Pente "
                     f"x {der['pente'][0]:+.0f} px/min (IC95 {lo[0]}), y {der['pente'][1]:+.0f} px/min (IC95 {lo[1]}) : "
                     + (f"<b>dérive significative</b>, {T(der['deplacement'])} sur la séance."
                        if der["significative"] else "pas de dérive démontrée.")
                     + (f" Phase de fixations seule : {T(fs['vitesse_par_min'])} par minute"
                        + (" (significative)." if fs["significative"] else " (non significative).") if fs else "")
                     + " <span class='note'>Un changement de pose pendant la phase « tête » apparaît ici comme une "
                       "dérive.</span></p>")
            if fx.get("passages_centre"):
                o.append("<p class='note'>Passages au centre (information) : " + " → ".join(
                    f"{p['t']:.0f} s : {p['biais'][0]:+.0f}, {p['biais'][1]:+.0f} px" for p in fx["passages_centre"])
                    + ".</p>")
            o.append(_img(figs.get("derive"), "Dérive du biais au cours de la séance"))
        cor = fx.get("correlations_biais_y")
        if cor and any(k in cor for k in ("ap", "fl", "lum")):
            noms = {"temps": "temps", "ap": "ouverture des yeux (ap)", "fl": "iris / paupières (fl)",
                    "lum": "luminosité"}
            o.append("<p><b>Que suit le biais vertical ?</b> Corrélation entre le biais vertical des fixations et "
                     "chacune de ces grandeurs (une valeur proche de ±1 désigne une cause possible de la dérive ; "
                     "avec 15 fixations, en dessous de ±0,5 elle n'est pas significative).</p>")
            o.append(_table(["Grandeur", "Corrélation avec le biais vertical", "Fixations"],
                            [[noms[k], _f(cor[k]["r"], "{:+.2f}"), cor[k]["n"]] for k in noms if k in cor],
                            num=(1, 2)))

        # 5. Taille de cible
        o.append("<h2>5. Taille de cible fiable</h2>")
        rr = fx["rayons"]
        o.append(_table(["Part des mesures", "Rayon nécessaire", "Diamètre de cible"],
                        [[f"{q} %", T(rr[f'r{q}']), T(2 * rr[f'r{q}'])] for q in (50, 68, 90, 95, 99)]))
        ra = fx.get("rayons_avec_clignements", {})
        o.append(f"<p class='note'>Pire cible : 95 % de ses mesures dans {T(fx['rayon95_pire_cible'])}. "
                 "Le rayon inclut le biais et le bruit : c'est la distance réelle entre le curseur et le point regardé. "
                 f"Clignements compris, 95 % des mesures sont dans {T(ra.get('r95'))}.</p>")
        o.append(_img(figs.get("repartition"), "Répartition de l'erreur"))
        if r.get("grilles"):
            o.append("<p>Mesures de fixation replacées au centre de chaque case de grilles de plus en plus fines "
                     "(zone centrale de l'écran, bandes exclues) :</p>")
            o.append(_img(figs.get("grilles"), "Taux dans la bonne case selon la grille"))
            ga = r.get("grille_actuelle")
            if ga:
                o.append(f"<p>Grille actuelle <b>{ga['grille']}</b> (cases {ga['case'][0]:.0f}×{ga['case'][1]:.0f} px) : "
                         f"{ga['dans_la_case'] * 100:.1f} % des mesures dans la bonne case. Grille la plus fine à ≥ 95 % : "
                         f"<b>{_esc(r.get('grille_recommandee') or 'aucune')}</b>.</p>")

    # 6. Réactivité
    if lat or ech.get("n") or pou.get("essais"):
        o.append("<h2>6. Réactivité</h2>")
    if lat.get("pipeline") or lat.get("traitement"):
        o.append(f"<p><b>Latence mesurée directement</b> ({lat.get('n', 0)} images) : le tracker horodate la prise "
                 "de vue de chaque image ; le banc note quand le regard qui en est issu est disponible, puis quand "
                 "l'image suivante est affichée.</p>")
        o.append(_table(["Étape", "Médiane", "95e centile"], [
            ["Prise de vue → regard disponible", _ms(lat.get("traitement")), _ms(lat.get("traitement_p95"))],
            ["Prise de vue → affichage", _ms(lat.get("pipeline")), _ms(lat.get("pipeline_p95"))],
            ["Retard ajouté par le filtre", _ms(lat.get("filtre")), ""],
            ["<b>Latence totale</b> (affichage + filtre)", f"<b>{_ms(lat.get('totale'))}</b>", ""],
        ]))
        o.append(f"<p class='note'>Retard du filtre : {_esc(lat.get('source_filtre', ''))}. Une webcam ajoute aussi "
                 "un retard avant l'horodatage (exposition, tampon du pilote) que le banc ne voit pas.</p>")
    elif lat.get("filtre") is not None:
        o.append("<p><b>Latence</b> : non enregistrée par cette passation (pas d'horodatage de capture). Seul le "
                 f"retard ajouté par le filtre est mesurable : {_ms(lat['filtre'])}.</p>")
    if ech.get("n"):
        fi, br = ech["filtre"], ech["brut"]
        o.append(f"<p><b>Réponse à un saut de cible</b> ({ech['n']} sauts). Les temps incluent la latence "
                 "saccadique humaine (≈ 180–250 ms) : seule la différence filtrée/brute est purement due au logiciel.</p>")
        o.append(_table(["Médiane", "Filtrée", "Brute"], [
            ["Début du mouvement (10 %)", _ms(fi["t10"]), _ms(br["t10"])],
            ["Mi-parcours (50 %)", _ms(fi["t50"]), _ms(br["t50"])],
            ["Arrivée (90 %)", _ms(fi["t90"]), _ms(br["t90"])],
            ["Temps de montée 10→90 %", _ms(fi["montee"]), _ms(br["montee"])],
            ["Stabilisé à ±10 %", _ms(fi["stabilisation"]), _ms(br["stabilisation"])],
            ["Dépassement", _pct(fi["depassement"]), _pct(br["depassement"])],
            ["Retard ajouté par le filtre (50 %)", _ms(ech["retard_filtre"]), ""],
        ]))
        o.append(_img(figs.get("echelons"), "Réponse aux sauts de cible"))
    if pou.get("essais"):
        o.append("<p><b>Poursuite d'une cible mobile</b> (estimation, moins fiable). Le retard ci-dessous est le "
                 "décalage qui aligne au mieux la mesure sur la trajectoire. Il mélange le retard du système et celui "
                 "de l'œil, qui ne suit pas parfaitement une cible (gain &lt; 1, rattrapages) ; sur une trajectoire lente "
                 "la fenêtre couvre peu de périodes et l'estimation est mal conditionnée. La latence du système est "
                 "celle mesurée directement plus haut ; seule la différence filtrée − brute est fiable ici.</p>")
        o.append(_table(["Trajectoire", "Vitesse moy.", "Retard estimé filtré / brut", "Erreur ressentie",
                         "Erreur à retard compensé", "Gain x / y", "Perte"],
                        [[_esc(e["nom"]),
                          (f"{e['vitesse_moyenne']:.0f} px/s" + (f" ({u.deg(e['vitesse_moyenne']):.0f}°/s)" if u.angulaire else ""))
                          if "vitesse_moyenne" in e else "—",
                          f"{_f(e.get('retard', float('nan')) * 1000)} / {_f(e.get('retard_brut', float('nan')) * 1000)} ms",
                          T(e.get("erreur_moyenne")), T(e.get("erreur_compensee")),
                          f"{e['gain'][0]:.2f} / {e['gain'][1]:.2f}" if "gain" in e else "—", f"{e['perte'] * 100:.0f} %"]
                         for e in pou["essais"]]))
        o.append("<p class='note'>Gain &lt; 1 : le mouvement mesuré est « écrasé » (filtre, ou calibration qui compresse "
                 "les bords) ; &gt; 1 : amplifié.</p>")
        o.append(_img(figs.get("poursuite"), "Poursuite"))

    # 7. Tête
    if "erreur_moyenne" in te:
        o.append("<h2>7. Robustesse aux mouvements de tête</h2>")
        if te.get("guidee"):
            o.append("<p>Les yeux restent sur le point central pendant qu'un repère « nez » parcourt les bords de "
                     "l'écran (gauche-droite puis haut-bas) : l'utilisateur pointe le nez dessus, ce qui fixe "
                     "l'amplitude des rotations.</p>")
        o.append("<p>Mesure principale : de combien le regard mesuré se déplace quand la tête tourne d'un degré "
                 "(régression de l'erreur sur le yaw et le pitch). Un tracker qui ne compense pas du tout la tête "
                 "déplacerait le regard mesuré d'environ 1° d'angle visuel par degré de rotation : c'est la "
                 "référence « sans compensation ». La pente ne dépend pas de l'amplitude réalisée, contrairement à "
                 "l'erreur moyenne.</p>")
        rows = []
        if "pente_yaw" in te:
            ref = te.get("px_par_degre")
            for axe in ("yaw", "pitch"):
                txt = f"{te[f'pente_{axe}']:.0f} px/°"
                if ref:
                    rp = te[f"rapport_{axe}"]
                    txt += (f" = ×{rp:.2f} l'erreur sans compensation ("
                            + (f"compense {max(0, 1 - rp) * 100:.0f} %" if rp < 1 else "amplifie") + ")")
                    txt += f" ; pour 10° : {T(10 * te[f'pente_{axe}'])}"
                if axe not in te.get("axes_fiables", []):
                    txt += " — amplitude trop faible, peu fiable"
                rows.append([f"Pente {axe} ({'gauche-droite' if axe == 'yaw' else 'haut-bas'})", txt])
            if ref:
                rows.append(["Sans compensation (1° à cette distance)", f"{ref:.0f} px/°"])
            vise = ""
            if "amplitude_visee_yaw" in te:
                vise = f" (visée : yaw {te['amplitude_visee_yaw']:.0f}°, pitch {te['amplitude_visee_pitch']:.0f}°)"
            rows.append(["Amplitude réalisée (5–95 %)", f"yaw {te['amplitude_yaw']:.0f}°, pitch {te['amplitude_pitch']:.0f}°"
                         + (f", distance {te['amplitude_distance']:.0f} cm" if "amplitude_distance" in te else "") + vise])
            rows.append(["Erreur non expliquée par la tête", T(te.get("erreur_residuelle"))])
        rows += [["Erreur moyenne (tête en mouvement)", T(te["erreur_moyenne"])],
                 ["Référence (centre, tête immobile)", T(te.get("erreur_reference"))],
                 ["Rapport (information : dépend de l'amplitude et de l'erreur tête immobile)",
                  _f(te.get("rapport"), "×{:.2f}")],
                 ["95 % des mesures à moins de", T(te["erreur_p95"])]]
        o.append(_table(["Indicateur", "Valeur"], rows))
        o.append(_img(figs.get("tete"), "Erreur et pose de la tête"))

    # 8. Sélection
    if sel.get("n"):
        o.append("<h2>8. Fiabilité des clics (usage réel)</h2>")
        o.append(f"<p>Le regard enregistré pendant que l'utilisateur fixait le centre des vraies cases est rejoué dans "
                 f"la logique de sélection de l'application (même découpage, zone morte, durée de fixation "
                 f"{sel['duree_clic']:.1f} s, délai de perte du regard {session.get('delai_perte_regard')} s, "
                 f"tolérance de sortie {_f(sel.get('grace'), '{:.2f} s')}"
                 + (", mode safe" if sel.get("safe") else "") + "). Une <b>mauvaise case</b> déclenche une action "
                 "non voulue ; une <b>omission</b> oblige seulement à refixer : la première est bien plus grave.</p>")
        var = sel.get("variantes", {})
        noms = [k for k in ("sans", "recentrage", "recalibration", "fixation", "disposition") if k in var]

        def lig(titre, f):
            return [titre] + [f(var[k]) for k in noms]
        o.append(_table(["Rejeu"] + [var[k].get("libelle") or analyse.VARIANTES[k] for k in noms], [
            lig("Clics réussis", lambda v: f"{v['reussis']}/{v['n']} = {_pct(v['taux'])} (IC95 {_pct(v['ic95'][0])}–"
                                           f"{_pct(v['ic95'][1])})"),
            lig("Mauvaise case déclenchée", lambda v: f"<b>{v['erreurs']}</b>"),
            lig("Rien déclenché (omission)", lambda v: str(v["aucun"])),
            lig("Indéterminé (essai arrêté avant)", lambda v: str(v.get("indetermines", 0))),
            lig("Temps médian pour cliquer", lambda v: _f(v["temps_median"], "{:.2f} s")),
        ]))
        o.append(f"<p class='note'>Temps médian : dont {_f(sel['surcout'], '{:.2f}')} s au-delà de la durée de fixation "
                 f"(saccade, convergence du filtre). Part du temps passée dans la bonne case : "
                 f"{sel['part_dans_case'] * 100:.0f} %. Recentrage : décalage mesuré sur la première fixation du centre, "
                 "appliqué à tout le regard. Recalibration au clic (approximation hors ligne du tracker) : à chaque clic "
                 "sur une case, le décalage se rapproche du centre de la case d'une part « recalibration_part_centre » "
                 "de l'écart, avec un poids qui tombe à zéro quand le regard est loin du centre de la case (un clic "
                 "dans la mauvaise case ne doit pas renforcer l'erreur). Un essai arrêté peu après le clic en direct "
                 "peut ne pas contenir assez de mesures pour une variante qui cliquerait plus tard : il est alors "
                 "« indéterminé » et retiré du compte.</p>")
        o.append("<details><summary>Détail par essai</summary>" + _table(
            ["n°", "case visée", "résultat", "case déclenchée", "temps", "dans la case", "avec recalibration"],
            [[e["index"], _esc(e["zone"]), _esc(e["resultat"]), _esc(e["zone_declenchee"]),
              _f(e["temps"], "{:.2f} s"), _pct(e["part_dans_case"]), _esc(e.get("resultat_recalibration", ""))]
             for e in sel["essais"]], num=(0,)) + "</details>")

    # 9. Signal
    o.append("<h2>9. Qualité du signal</h2>")
    o.append(_table(["Phase", "Perte de données"],
                    [[k, f"{v * 100:.1f} %"] for k, v in sig.get("perte_par_phase", {}).items()]
                    + [["<b>toutes</b>", f"<b>{sig.get('perte_globale', float('nan')) * 100:.1f} %</b>"]]))
    o.append(f"<p>{sig.get('nb_trous', 0)} interruptions (clignements, visage perdu), la plus longue de "
             f"{sig.get('trou_max', 0) * 1000:.0f} ms.</p>")

    # 10. Méthode
    dist_txt = ("donnée par l'option --distance-cm" if (un.get("source_distance") or "").startswith("option")
                else "estimée par le tracker (approximative, ±20 % ; option --distance-cm pour la fixer)")
    o.append(f"""<h2>10. Méthode et limites</h2><ul class='note'>
<li><b>Un seul utilisateur, une seule passation</b> de moins de 2 minutes, dans un éclairage et à un moment donnés :
les résultats renseignent sur cette personne dans ces conditions. Pour comparer deux trackers, répéter chaque
condition 2 ou 3 fois dans un ordre alterné.</li>
<li><b>Hypothèse</b> : pendant la fenêtre de mesure, l'utilisateur regarde réellement la cible. Le début de chaque
essai et les fenêtres de clignement sont exclus ; les fixations encore anormalement dispersées sont signalées.</li>
<li><b>Exactitude</b> : distance entre la moyenne des mesures et la cible ; <b>stabilité</b> : dispersion autour de
cette moyenne (écart-type, RMS échantillon à échantillon, BCEA 68 %), selon les définitions usuelles en oculométrie.
Moyennes et médianes sont calculées sur les cibles.</li>
<li>Les cibles de fixation ne sont pas celles de la calibration : on mesure la généralisation du modèle. Leur ordre,
la durée de chaque fixation et le sens des poursuites sont tirés au hasard (graine enregistrée) pour empêcher
l'anticipation.</li>
<li>Les intervalles de confiance (bootstrap sur les cibles, Wilson pour les clics, Student pour les pentes de dérive)
traduisent le faible nombre d'essais ; les régions de l'écran reposent sur 3 ou 4 cibles chacune.</li>
<li>Distance œil–écran {dist_txt}. Les valeurs en degrés et la référence « sans compensation » des mouvements de
tête en dépendent.</li>
<li><b>Latence</b> : mesurée de la prise de vue (horodatage du tracker) à l'affichage, plus le retard du filtre ; le
retard interne de la webcam avant l'horodatage n'est pas vu. Les temps de réponse aux sauts incluent la latence
humaine, et le retard estimé en poursuite mélange système et œil.</li>
<li><b>Clics</b> : rejeu hors ligne de la logique de l'application sur le regard enregistré, sans retour visuel pour
l'utilisateur ; la recalibration au clic est approximée (décalage seulement).</li>
</ul></body></html>""")
    return "".join(o)


def protocole_ms(x):
    return f"{x * 1000:.0f} ms"


# --- Comparaison --------------------------------------------------------------------------------
def comparer(dossiers, sortie):
    """Tableau comparatif de plusieurs passations (ex. v1 contre v2) ; écrit sortie (HTML)."""
    cols = []
    for dos in dossiers:
        session, lignes = analyse.charger(dos)
        r, u = analyse.analyser(session, lignes)
        cols.append((Path(dos).name, session, r, u))

    def ligne(nom, f):
        vals = []
        for _, s, r, u in cols:
            try:
                vals.append(f(r, u))
            except (KeyError, TypeError, ValueError, IndexError):
                vals.append("—")
        return [nom] + vals
    T = lambda u, x: u.texte(x)  # noqa: E731

    def clics(v):
        return f"{v['reussis']}/{v['n']} ({v['erreurs']} mauvaise(s) case(s), {v['aucun']} omission(s))"

    def tete(r, u):
        te = r["tete"]
        txt = f"{te['pente_yaw']:.0f} / {te['pente_pitch']:.0f} px/°"
        if "rapport_yaw" in te:
            txt += f" (×{te['rapport_yaw']:.1f} / ×{te['rapport_pitch']:.1f})"
        return txt

    def derive(r, u):
        dv = r["derive"]
        return f"{T(u, dv['vitesse_par_min'])} /min" + (" (significative)" if dv["significative"] else " (non significative)")
    lignes = [
        ligne("Tracker", lambda r, u: _esc(r["tracker"])),
        ligne("Verdict", lambda r, u: _badge(r["synthese"]["niveau_global"],
                                             analyse.NIVEAUX[r["synthese"]["niveau_global"]])),
        ligne("Exactitude moyenne / médiane", lambda r, u: f"{T(u, r['fixation']['exactitude_moyenne'])} / "
                                                           f"{r['fixation']['exactitude_mediane']:.0f} px"),
        ligne("Exactitude coins", lambda r, u: T(u, r["fixation"]["regions"]["coins"]["exactitude"])),
        ligne("Écart-type en fixation (moyenne / médiane)", lambda r, u: f"{T(u, r['fixation']['sd_moyenne'])} / "
                                                                        f"{r['fixation']['sd_mediane']:.0f} px"),
        ligne("Écart-type, clignements compris", lambda r, u: T(u, r["fixation"]["avec_clignements"]["sd_moyenne"])),
        ligne("Rayon 95 %", lambda r, u: T(u, r["fixation"]["rayons"]["r95"])),
        ligne("Dérive", derive),
        ligne("Latence mesurée (affichage + filtre)", lambda r, u: _ms(r["latence"]["totale"])),
        ligne("Retard ajouté par le filtre", lambda r, u: _ms(r["latence"]["filtre"])),
        ligne("Retard estimé en poursuite", lambda r, u: f"{r['poursuite']['retard'] * 1000:.0f} ms"),
        ligne("Arrivée 90 % après un saut", lambda r, u: f"{r['echelons']['filtre']['t90'] * 1000:.0f} ms"),
        ligne("Pente tête yaw / pitch", tete),
        ligne("Amplitude tête yaw / pitch", lambda r, u: f"{r['tete']['amplitude_yaw']:.0f}° / "
                                                         f"{r['tete']['amplitude_pitch']:.0f}°"),
        ligne("Erreur tête en mouvement", lambda r, u: f"{T(u, r['tete']['erreur_moyenne'])} (×{r['tete']['rapport']:.1f})"),
        ligne("Perte de données", lambda r, u: f"{r['signal']['perte_globale'] * 100:.1f} %"),
        ligne("Clignements (coupures / pics)", lambda r, u: f"{r['signal']['clignements']['coupures']} / "
                                                            f"{r['signal']['clignements']['pics']}"),
        ligne("Clics", lambda r, u: clics(r["selection"])),
        ligne("Clics avec recalibration au clic", lambda r, u: clics(r["selection"]["variantes"]["recalibration"])),
        ligne("Grille max. à 95 %", lambda r, u: _esc(r.get("grille_recommandee") or "aucune")),
    ]
    doc = (f"<!DOCTYPE html><html lang='fr'><head><meta charset='utf-8'><title>Comparaison de passations</title>"
           f"<style>{CSS}</style></head><body><h1>Comparaison de passations du banc</h1>"
           + _table(["Indicateur"] + [c[0] for c in cols], lignes)
           + "<p class='note'>Comparer des passations faites par la même personne, au même endroit, à la même "
             "distance : sinon les différences mélangent tracker et conditions. Une seule passation par condition ne "
             "suffit pas à conclure : les écarts de clics sur 10 à 20 essais sont rarement significatifs.</p>"
             "</body></html>")
    Path(sortie).write_text(doc)
    return cols
