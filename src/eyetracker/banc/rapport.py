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


def fig_carte(r, d, w, h):
    """Cibles, nuage des mesures, position moyenne et ellipse de dispersion de chaque fixation."""
    plt = _plt()
    from matplotlib.patches import Ellipse, Rectangle
    fig, ax = plt.subplots(figsize=(8, 8 * h / w + 0.4))
    ax.add_patch(Rectangle((0, 0), w, h, fill=False, ec="#999999", lw=1))
    for e in r["fixation"]["essais"]:
        if "moyenne" not in e:
            continue
        m = d.masque("fixation", e["index"]) & (d.t >= e["debut"] + protocole.FIX_ETABLISSEMENT) & d.valide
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
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    return _png(fig)


def fig_repartition(r, u):
    """Fonction de répartition de l'erreur par échantillon : quelle taille de cible pour quel taux ?"""
    plt = _plt()
    fx = r["fixation"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for nom, e, c in (("filtrée (ce que voit l'interface)", np.linalg.norm(fx["_erreurs_vec"], axis=1), BLEU),
                      ("brute (avant filtre One Euro)", fx.get("_erreurs_brutes", np.empty(0)), ORANGE)):
        if len(e):
            x = np.sort(e)
            ax.plot(x, np.arange(1, len(x) + 1) / len(x) * 100, color=c, lw=2, label=nom)
    r95 = fx["rayons"]["r95"]
    ax.axhline(95, color=GRIS, lw=1, ls="--")
    ax.axvline(r95, color=GRIS, lw=1, ls="--")
    ax.text(r95, 50, f"  95 % des mesures à moins de\n  {u.texte(r95)}", color=ENCRE, va="center")
    ax.set_xlabel("rayon autour du point regardé (px)")
    ax.set_ylabel("% des mesures à l'intérieur")
    ax.set_ylim(0, 101)
    ax.set_xlim(left=0)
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
    plt = _plt()
    te = r["tete"]
    if "_t" not in te:
        return None
    a_pose = "_yaw" in te
    fig, axes = plt.subplots(2 if a_pose else 1, 1, figsize=(7, 4.6 if a_pose else 2.6), sharex=True, squeeze=False)
    ax = axes[0, 0]
    ax.plot(te["_t"], te["_err"], color=BLEU, lw=1.5, label="tête en mouvement")
    if "erreur_reference" in te:
        ax.axhline(te["erreur_reference"], color=GRIS, ls="--", lw=1.2, label="référence tête immobile")
    ax.set_ylabel("erreur (px)")
    ax.legend(loc="upper right")
    if a_pose:
        ax = axes[1, 0]
        ax.plot(te["_t"], te["_yaw"], color=ORANGE, lw=1.5, label="yaw (gauche-droite)")
        ax.plot(te["_t"], te["_pitch"], color=AQUA, lw=1.5, label="pitch (haut-bas)")
        ax.set_ylabel("rotation tête (°)")
        ax.legend(loc="upper right")
    axes[-1, 0].set_xlabel("temps (s)")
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


def generer(dossier, session, lignes, figures=True):
    """Analyse la passation, écrit resultats.json et rapport.html dans dossier ; retourne les résultats."""
    dossier = Path(dossier)
    r, u = analyse.analyser(session, lignes)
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
            figs["carte"] = fig_carte(r, d, w, h)
            figs["repartition"] = fig_repartition(r, u)
        if r["echelons"].get("n"):
            figs["echelons"] = fig_echelons(r)
        figs["poursuite"] = fig_poursuite(r)
        figs["tete"] = fig_tete(r)
        figs["grilles"] = fig_grilles(r)
    (dossier / "rapport.html").write_text(_html(r, u, session, figs))
    return r, u


def _html(r, u, session, figs):
    s = r["synthese"]
    fx, ech, pou, te, sel, sig = (r.get(k, {}) for k in ("fixation", "echelons", "poursuite", "tete",
                                                         "selection", "signal"))
    T = u.texte
    o = [f"<!DOCTYPE html><html lang='fr'><head><meta charset='utf-8'><title>Banc eye tracker — "
         f"{_esc(session.get('tracker'))} — {_esc(session.get('date'))}</title><style>{CSS}</style></head><body>"]
    o.append(f"<h1>Banc de mesure de l'eye tracker</h1><p class='sous'>Tracker <b>{_esc(session.get('tracker'))}</b> · "
             f"{_esc(session.get('date'))} · écran {session['ecran']['w']}×{session['ecran']['h']} px</p>")

    # 1. Synthèse
    coul = STATUTS[s["niveau_global"]] if s["niveau_global"] is not None else "#999"
    o.append(f"<h2>1. Synthèse</h2><div class='verdict' style='border-color:{coul}'>{_esc(s['verdict'])}</div>")
    o.append(_table(["Critère", "Mesure", "Verdict", "Détail"],
                    [[_esc(c["critere"]), _esc(c["valeur"]), _badge(c["niveau"], c["libelle"]), _esc(c["explication"])]
                     for c in s["criteres"]]))
    if s["conclusions"]:
        o.append("<ul class='concl'>" + "".join(f"<li>{_esc(c)}</li>" for c in s["conclusions"]) + "</ul>")
    if s["limites"]:
        o.append("<div class='cadre'><b>Fiabilité de cette mesure</b><ul>"
                 + "".join(f"<li>{_esc(c)}</li>" for c in s["limites"]) + "</ul></div>")

    # 2. Conditions
    un = r["unites"]
    filt = session.get("filtres", {})
    o.append("<h2>2. Conditions de mesure</h2>")
    o.append(_table(["Paramètre", "Valeur"], [
        ["Tracker", _esc(session.get("tracker"))],
        ["Calibration", _esc(session.get("calibration") or "—")],
        ["Écran", f"{session['ecran']['w']}×{session['ecran']['h']} px"
                  + (f", {un['largeur_cm']:.1f} cm de large ({_esc(un.get('source_ecran') or '')})"
                     if un.get("largeur_cm") else " (taille physique inconnue)")],
        ["Distance œil–écran", f"{un['distance_cm']:.0f} cm ({_esc(un['source_distance'])})"
                               if un.get("distance_cm") else "inconnue"],
        ["1° d'angle visuel", f"{u.px_depuis_deg(1):.0f} px" if u.angulaire else "—"],
        ["Mesures", f"{_f(sig.get('frequence'))} /s (intervalle p95 {_f(sig.get('intervalle_p95', float('nan')) * 1000)} ms, "
                    f"{_f(sig.get('images_sautees', float('nan')) * 100, '{:.1f}')} % d'images sautées)"],
        ["Filtre One Euro", f"min_cutoff {filt.get('min_cutoff')} Hz, beta {filt.get('beta')}"],
        ["Durée de fixation (clic)", f"{session.get('duree_clic')} s"],
        ["Grille de l'interface", "x".join(map(str, session["disposition"]["grille"]))],
        ["Graine (ordre et rythme des cibles)", _esc(session.get("graine")) if session.get("graine") is not None
                                                else "aucune : ordre fixe (ancienne passation)"],
    ]))

    # 3. Exactitude
    if "exactitude_moyenne" in fx:
        o.append("<h2>3. Exactitude spatiale (fixations)</h2>")
        o.append(f"<p>{fx['n_exploitables']} fixations exploitables sur {fx['n_essais']}. Chaque cible est fixée "
                 f"{protocole.FIX_ETABLISSEMENT + protocole.FIX_MESURE[0]:.1f} à "
                 f"{protocole.FIX_ETABLISSEMENT + protocole.FIX_MESURE[1]:.1f} s (durée tirée au hasard) ; "
                 f"les {protocole.FIX_ETABLISSEMENT:.1f} premières secondes (saccade, convergence du filtre) sont exclues.</p>")
        ic = fx["exactitude_ic95"]
        o.append(_table(["Indicateur", "Valeur"], [
            ["Exactitude moyenne", f"{T(fx['exactitude_moyenne'])} (IC95 % : {ic[0]:.0f}–{ic[1]:.0f} px)"],
            ["Exactitude médiane / pire cible", f"{T(fx['exactitude_mediane'])} / {T(fx['exactitude_max'])}"],
            ["Erreur horizontale / verticale moyenne", f"{T(fx['exactitude_x'])} / {T(fx['exactitude_y'])}"],
            ["Biais global (x, y)", f"{fx['biais_global'][0]:+.0f} px, {fx['biais_global'][1]:+.0f} px"],
        ]))
        o.append(_img(figs.get("carte"), "Carte des fixations"))
        if fx.get("regions"):
            o.append("<p><b>Selon la région de l'écran</b></p>" + _table(
                ["Région", "Cibles", "Exactitude"],
                [[k, v["n"], T(v["exactitude"])] for k, v in fx["regions"].items()], num=(1,)))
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
            ["n°", "cible (x, y)", "biais (px)", "exactitude", "écart-type", "RMS-S2S", "perte"],
            [[e["index"], f"{e['cible'][0]:.2f}, {e['cible'][1]:.2f}",
              f"{e['biais'][0]:+.0f}, {e['biais'][1]:+.0f}" if "biais" in e else "—",
              T(e.get("exactitude")), T(e.get("sd")), _f(e.get("s2s"), "{:.1f} px"), f"{e['perte'] * 100:.0f} %"]
             for e in fx["essais"]], num=(0,)) + "</details>")

        # 4. Stabilité
        o.append("<h2>4. Stabilité (précision au sens oculométrique)</h2>")
        o.append(_table(["Indicateur", "Filtrée", "Brute", "Sens"], [
            ["Écart-type spatial", T(fx["sd_moyenne"]), T(fx.get("sd_brut_moyenne")),
             "tremblement du curseur pendant une fixation"],
            ["RMS échantillon à échantillon", _f(fx["s2s_moyen"], "{:.1f} px"), _f(fx["s2s_brut_moyen"], "{:.1f} px"),
             "bruit image par image ; le filtre le divise par "
             f"{fx['s2s_brut_moyen'] / max(fx['s2s_moyen'], 1e-6):.0f}"],
            ["Aire BCEA 68 %", f"{fx['bcea_moyenne']:.0f} px²", "", "surface couverte par le regard en fixation"],
        ]))
        if fx.get("derive"):
            dv = fx["derive"]
            o.append("<p><b>Dérive</b> (passages au centre) : " + " → ".join(
                f"{p['t']:.0f} s : {p['biais'][0]:+.0f}, {p['biais'][1]:+.0f} px" for p in dv["passages"])
                + f" ; déplacement total {T(dv['deplacement'])}.</p>")

        # 5. Taille de cible
        o.append("<h2>5. Taille de cible fiable</h2>")
        rr = fx["rayons"]
        o.append(_table(["Part des mesures", "Rayon nécessaire", "Diamètre de cible"],
                        [[f"{q} %", T(rr[f'r{q}']), T(2 * rr[f'r{q}'])] for q in (50, 68, 90, 95, 99)]))
        o.append(f"<p class='note'>Pire cible : 95 % de ses mesures dans {T(fx['rayon95_pire_cible'])}. "
                 "Le rayon inclut le biais et le bruit : c'est la distance réelle entre le curseur et le point regardé.</p>")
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
    if ech.get("n") or pou.get("essais"):
        o.append("<h2>6. Réactivité</h2>")
    if ech.get("n"):
        fi, br = ech["filtre"], ech["brut"]
        o.append(f"<p><b>Réponse à un saut de cible</b> ({ech['n']} sauts). Les temps incluent la latence "
                 "saccadique humaine (≈ 180–250 ms) : seule la différence filtrée/brute est purement due au logiciel.</p>")
        o.append(_table(["Médiane", "Filtrée", "Brute"], [
            ["Début du mouvement (10 %)", _f(fi["t10"] * 1000, "{:.0f} ms"), _f(br["t10"] * 1000, "{:.0f} ms")],
            ["Mi-parcours (50 %)", _f(fi["t50"] * 1000, "{:.0f} ms"), _f(br["t50"] * 1000, "{:.0f} ms")],
            ["Arrivée (90 %)", _f(fi["t90"] * 1000, "{:.0f} ms"), _f(br["t90"] * 1000, "{:.0f} ms")],
            ["Temps de montée 10→90 %", _f(fi["montee"] * 1000, "{:.0f} ms"), _f(br["montee"] * 1000, "{:.0f} ms")],
            ["Stabilisé à ±10 %", _f(fi["stabilisation"] * 1000, "{:.0f} ms"), _f(br["stabilisation"] * 1000, "{:.0f} ms")],
            ["Dépassement", _f(fi["depassement"] * 100, "{:.0f} %"), _f(br["depassement"] * 100, "{:.0f} %")],
            ["Retard ajouté par le filtre (50 %)", _f(ech["retard_filtre"] * 1000, "{:.0f} ms"), ""],
        ]))
        o.append(_img(figs.get("echelons"), "Réponse aux sauts de cible"))
    if pou.get("essais"):
        o.append("<p><b>Poursuite d'une cible mobile.</b> L'œil suit une cible prévisible quasiment sans retard : "
                 "le retard mesuré ici est donc celui du système (caméra + traitement + filtre + affichage).</p>")
        o.append(_table(["Trajectoire", "Vitesse moy.", "Retard filtré / brut", "Erreur ressentie",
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
        rows = [["Erreur moyenne (tête en mouvement)", T(te["erreur_moyenne"])],
                ["Référence (centre, tête immobile)", T(te.get("erreur_reference"))],
                ["Rapport", _f(te.get("rapport"), "×{:.2f}")],
                ["95 % des mesures à moins de", T(te["erreur_p95"])]]
        if "amplitude_yaw" in te:
            rows += [["Amplitude réalisée (5–95 %)", f"yaw {te['amplitude_yaw']:.0f}°, pitch {te['amplitude_pitch']:.0f}°"
                      + (f", distance {te['amplitude_distance']:.0f} cm" if "amplitude_distance" in te else "")],
                     ["Erreur ajoutée par degré de rotation", f"yaw {te['pente_yaw']:.1f} px/°, pitch {te['pente_pitch']:.1f} px/°"]]
        o.append(_table(["Indicateur", "Valeur"], rows))
        o.append(_img(figs.get("tete"), "Erreur et pose de la tête"))

    # 8. Sélection
    if sel.get("n"):
        o.append("<h2>8. Fiabilité des clics (usage réel)</h2>")
        o.append(f"<p>Le regard enregistré pendant que l'utilisateur fixait le centre des vraies cases est rejoué dans "
                 f"la logique de sélection de l'application (même découpage, zone morte, durée de fixation "
                 f"{sel['duree_clic']:.1f} s, délai de perte du regard {session.get('delai_perte_regard')} s).</p>")
        ic = sel["ic95"]
        o.append(_table(["Indicateur", "Valeur"], [
            ["Clics réussis", f"{sel['reussis']}/{sel['n']} = {sel['taux'] * 100:.0f} % (IC95 {ic[0] * 100:.0f}–{ic[1] * 100:.0f} %)"],
            ["Mauvaise case déclenchée", sel["erreurs"]], ["Rien déclenché", sel["aucun"]],
            ["Temps médian pour cliquer", f"{_f(sel['temps_median'], '{:.2f}')} s (dont {_f(sel['surcout'], '{:.2f}')} s "
                                          "au-delà de la durée de fixation)"],
            ["Part du temps passée dans la bonne case", f"{sel['part_dans_case'] * 100:.0f} %"]]))
        o.append("<details><summary>Détail par essai</summary>" + _table(
            ["n°", "case visée", "résultat", "case déclenchée", "temps", "dans la case"],
            [[e["index"], _esc(e["zone"]), _esc(e["resultat"]), _esc(e["zone_declenchee"]),
              _f(e["temps"], "{:.2f} s"), _f(e["part_dans_case"] * 100, "{:.0f} %")] for e in sel["essais"]],
            num=(0,)) + "</details>")

    # 9. Signal
    o.append("<h2>9. Qualité du signal</h2>")
    o.append(_table(["Phase", "Perte de données"],
                    [[k, f"{v * 100:.1f} %"] for k, v in sig.get("perte_par_phase", {}).items()]
                    + [["<b>toutes</b>", f"<b>{sig.get('perte_globale', float('nan')) * 100:.1f} %</b>"]]))
    o.append(f"<p>{sig.get('nb_trous', 0)} interruptions (clignements, visage perdu), la plus longue de "
             f"{sig.get('trou_max', 0) * 1000:.0f} ms.</p>")

    # 10. Méthode
    o.append("""<h2>10. Méthode et limites</h2><ul class='note'>
<li><b>Hypothèse</b> : pendant la fenêtre de mesure, l'utilisateur regarde réellement la cible. Le début de chaque
essai est exclu et les fixations à dispersion anormale sont signalées, mais une distraction reste possible.</li>
<li><b>Exactitude</b> : distance entre la moyenne des mesures et la cible ; <b>stabilité</b> : dispersion autour de
cette moyenne (écart-type, RMS échantillon à échantillon, BCEA 68 %), selon les définitions usuelles en oculométrie.</li>
<li>Les cibles de fixation ne sont pas celles de la calibration : on mesure la généralisation du modèle.</li>
<li>Les intervalles de confiance (bootstrap sur les cibles, Wilson pour le taux de clics) traduisent le faible nombre
d'essais : une seule passation de ~2 minutes renseigne sur un utilisateur, dans un éclairage, à un moment donné.
Répéter la mesure (autres moments, autres personnes) pour généraliser.</li>
<li>La conversion en degrés suppose l'œil face au centre de l'écran à la distance indiquée ; la distance estimée par
le tracker v1 (taille du visage) est approximative (±20 %).</li>
<li>Les temps de réponse aux sauts incluent la latence humaine ; le retard en poursuite approche la latence du système.</li>
</ul></body></html>""")
    return "".join(o)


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
            except (KeyError, TypeError, ValueError):
                vals.append("—")
        return [nom] + vals
    T = lambda u, x: u.texte(x)  # noqa: E731
    lignes = [
        ligne("Tracker", lambda r, u: _esc(r["tracker"])),
        ligne("Verdict", lambda r, u: _badge(r["synthese"]["niveau_global"],
                                             analyse.NIVEAUX[r["synthese"]["niveau_global"]])),
        ligne("Exactitude moyenne", lambda r, u: T(u, r["fixation"]["exactitude_moyenne"])),
        ligne("Exactitude coins", lambda r, u: T(u, r["fixation"]["regions"]["coins"]["exactitude"])),
        ligne("Écart-type en fixation", lambda r, u: T(u, r["fixation"]["sd_moyenne"])),
        ligne("Rayon 95 %", lambda r, u: T(u, r["fixation"]["rayons"]["r95"])),
        ligne("Retard en poursuite", lambda r, u: f"{r['poursuite']['retard'] * 1000:.0f} ms"),
        ligne("Arrivée 90 % après un saut", lambda r, u: f"{r['echelons']['filtre']['t90'] * 1000:.0f} ms"),
        ligne("Erreur tête en mouvement", lambda r, u: f"{T(u, r['tete']['erreur_moyenne'])} (×{r['tete']['rapport']:.1f})"),
        ligne("Perte de données", lambda r, u: f"{r['signal']['perte_globale'] * 100:.1f} %"),
        ligne("Clics réussis", lambda r, u: f"{r['selection']['reussis']}/{r['selection']['n']}"),
        ligne("Grille max. à 95 %", lambda r, u: _esc(r.get("grille_recommandee") or "aucune")),
    ]
    doc = (f"<!DOCTYPE html><html lang='fr'><head><meta charset='utf-8'><title>Comparaison de passations</title>"
           f"<style>{CSS}</style></head><body><h1>Comparaison de passations du banc</h1>"
           + _table(["Indicateur"] + [_esc(c[0]) for c in cols], lignes)
           + "<p class='note'>Comparer des passations faites par la même personne, au même endroit, à la même "
             "distance : sinon les différences mélangent tracker et conditions.</p></body></html>")
    Path(sortie).write_text(doc)
    return cols
