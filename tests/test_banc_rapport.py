"""Banc de mesure, rapport : fichiers écrits (resultats.json strict, rapport.html), figures (matplotlib en
backend Agg), rapport sans matplotlib, passations partielles et comparaison de passations."""
import base64
import html
import json
import re

import numpy as np
import pytest

pytest.importorskip("pygame")
from eyetracker.banc import analyse, protocole, rapport  # noqa: E402
from eyetracker.banc import simulation as sim  # noqa: E402

W, H = 1920, 1080
DISP = {"grille": [2, 2], "largeur_bandes": 12, "zone_morte": {"largeur": 30, "hauteur": 40, "aplatissement_haut": 0}}
TETE = (0.0, 0.0, 0.0, 60.0)


def sans_images(texte):
    return re.sub(r'src="data:[^"]*"', "", texte)


def passation_partielle(n_fixations, largeur_cm=34.5):
    """Passation interrompue après n_fixations cibles fixes, regard exact à 20 px près (sans MediaPipe)."""
    ph = protocole.construire(W, H, DISP, 2.0, graine=1)
    lignes, t = [], 10.0
    for e in ph[0].essais[:n_fixations]:
        e.debut = t
        while t < e.debut + e.duree:
            c = (e.cible[0] + 20 / W, e.cible[1])
            lignes.append(sim.ligne(t, "fixation", e.index, True, c, c, TETE))
            t += 1 / 30
        e.fin = t
    session = protocole.nouvelle_session(ph, W, H, DISP, 2.0, 0.5, "v1", largeur_cm=largeur_cm, graine=1)
    session["interrompu"] = True
    return session, lignes


@pytest.fixture(scope="module")
def complete(tmp_path_factory):
    """Passation simulée complète (clignements compris), enregistrée dans un dossier temporaire."""
    pytest.importorskip("mediapipe")
    ph = protocole.construire(W, H, DISP, 2.0, graine=1)
    lignes = sim.simuler(ph, sim.ModeleSimule(graine=1))
    session = protocole.nouvelle_session(ph, W, H, DISP, 2.0, 0.5, "<v1>", largeur_cm=34.5, graine=1,
                                         date="2026-12-13 10:00", filtres=dict(min_cutoff=0.6, beta=3.0),
                                         selection={"grace": 0.2}, safe={"actif": True, "zone": 110, "delai": 0.3})
    dossier = tmp_path_factory.mktemp("complete")
    analyse.enregistrer(dossier, session, lignes)
    return dossier, session, lignes


# --- petits outils ------------------------------------------------------------------------------
def test_formatage_des_valeurs():
    assert rapport._f(None) == rapport._f(float("nan")) == rapport._f(float("inf")) == "—"
    assert rapport._f(3.14159, "{:.2f}") == "3.14" and rapport._f(7) == "7"
    assert rapport._ms(0.1234) == "123 ms" and rapport._ms(None) == "—" and rapport._ms("x") == "—"
    assert rapport._pct(0.256) == "26 %" and rapport._pct(np.float64(0.5)) == "50 %"
    assert rapport._pct(float("nan")) == "—"
    assert rapport.protocole_ms(0.4) == "400 ms"


def test_html_echappe_et_tableaux():
    assert rapport._esc("<b>&") == "&lt;b&gt;&amp;"
    assert "#999999" in rapport._badge(None, "non mesuré")
    assert rapport.STATUTS[3] in rapport._badge(3, "<insuffisant>") and "&lt;insuffisant&gt;" in rapport._badge(3, "<insuffisant>")
    t = rapport._table(["a", "<b>"], [[1, 2]], num=(1,))
    assert t.startswith("<table>") and "<th>&lt;b&gt;</th>" in t
    assert '<td class="">1</td><td class="num">2</td>' in t
    assert rapport._img(None, "x") == "" and 'src="data:image/png;base64,QUJD"' in rapport._img("QUJD", "x")


# --- rapport complet ----------------------------------------------------------------------------
def test_rapport_sans_figures(complete, tmp_path):
    dossier, session, lignes = complete
    r, u = rapport.generer(tmp_path, session, lignes, figures=False)
    texte = (tmp_path / "rapport.html").read_text()
    assert "data:image/png" not in texte
    for n, titre in enumerate(["Synthèse", "Conditions de mesure", "Exactitude spatiale", "Stabilité",
                               "Taille de cible fiable", "Réactivité", "Robustesse aux mouvements de tête",
                               "Fiabilité des clics", "Qualité du signal", "Méthode et limites"], 1):
        assert f"<h2>{n}. {titre}" in texte
    assert "&lt;v1&gt;" in texte and "<v1>" not in texte                    # nom du tracker échappé
    assert "zone 110 %, délai 0.3 s" in texte and "0.20 s (session)" in texte
    assert not re.search(r"\bnan\b", texte)
    # resultats.json : JSON strict (aucun NaN), mêmes valeurs que l'analyse, sans tableaux privés
    res = json.loads((tmp_path / "resultats.json").read_text(),
                     parse_constant=lambda c: pytest.fail(f"valeur non JSON : {c}"))
    assert res["fixation"]["exactitude_moyenne"] == pytest.approx(r["fixation"]["exactitude_moyenne"])
    assert "_erreurs_vec" not in res["fixation"] and res["selection"]["n"] == r["selection"]["n"]


def test_rapport_avec_figures(complete, tmp_path):
    pytest.importorskip("matplotlib")
    _, session, lignes = complete
    rapport.generer(tmp_path, session, lignes, figures=True)
    images = re.findall(r'<img alt="([^"]*)" src="data:image/png;base64,([^"]+)"', (tmp_path / "rapport.html").read_text())
    alts = {html.unescape(a) for a, _ in images}
    assert {"Carte des fixations", "Répartition de l'erreur", "Réponse aux sauts de cible", "Poursuite",
            "Erreur et pose de la tête", "Dérive du biais au cours de la séance",
            "Taux dans la bonne case selon la grille"} <= alts
    assert all(base64.b64decode(b)[:8] == b"\x89PNG\r\n\x1a\n" for _, b in images)


def test_rapport_sans_matplotlib(complete, tmp_path, monkeypatch, capsys):
    _, session, lignes = complete

    def absent():
        raise ImportError("matplotlib")
    monkeypatch.setattr(rapport, "_plt", absent)
    rapport.generer(tmp_path, session, lignes, figures=True)
    assert "matplotlib absent" in capsys.readouterr().out
    assert "data:image/png" not in (tmp_path / "rapport.html").read_text()


def test_figures_absentes_quand_les_donnees_manquent():
    pytest.importorskip("matplotlib")
    assert rapport.fig_poursuite({"poursuite": {"essais": [{"index": 0}]}}) is None
    assert rapport.fig_tete({"tete": {}}) is None
    assert rapport.fig_derive({}) is None and rapport.fig_derive({"derive": {}}) is None
    assert rapport.fig_grilles({}) is None and rapport.fig_grilles({"grilles": []}) is None


def test_figure_tete_sans_pose():
    """Ancienne passation sans angles de tête : seule l'erreur au fil du temps est tracée."""
    pytest.importorskip("matplotlib")
    t = np.linspace(0, 10, 50)
    b64 = rapport.fig_tete({"tete": {"_t": t, "_err": 20 + np.sin(t)}})
    assert base64.b64decode(b64)[:4] == b"\x89PNG"


# --- passations partielles ----------------------------------------------------------------------
def test_rapport_passation_interrompue(tmp_path):
    session, lignes = passation_partielle(6, largeur_cm=None)
    session["safe"] = None
    session["graine"] = None
    r, _ = rapport.generer(tmp_path, session, lignes, figures=False)
    texte = (tmp_path / "rapport.html").read_text()
    assert "Fiabilité des clics" not in texte and "Robustesse aux mouvements de tête" not in texte
    assert "non enregistré (non rejoué)" in texte and "aucune : ordre fixe" in texte
    assert "(taille physique inconnue)" in texte and "Passation interrompue" in texte
    assert r["fixation"]["n_exploitables"] == 6


def test_rapport_sans_aucune_mesure(tmp_path):
    session, _ = passation_partielle(0)
    rapport.generer(tmp_path, session, [], figures=False)
    texte = (tmp_path / "rapport.html").read_text()
    assert "Mesures insuffisantes." in texte and "Exactitude spatiale" not in texte


@pytest.mark.xfail(strict=True, reason="bug: analyse.py:955 et rapport.py:383 — avec moins de 3 fixations "
                   "exploitables l'intervalle bootstrap vaut (nan, nan) et le rapport affiche « IC95 nan–nan px »")
def test_rapport_deux_fixations_sans_nan(tmp_path):
    session, lignes = passation_partielle(2)
    rapport.generer(tmp_path, session, lignes, figures=False)
    assert not re.search(r"\bnan\b", (tmp_path / "rapport.html").read_text())


# --- comparaison --------------------------------------------------------------------------------
def test_comparer_passation_complete_et_partielle(complete, tmp_path):
    dossier, _, _ = complete
    partielle = tmp_path / "partielle"
    analyse.enregistrer(partielle, *passation_partielle(6))
    cols = rapport.comparer([dossier, partielle], tmp_path / "comparaison.html")
    assert [c[0] for c in cols] == [dossier.name, "partielle"]
    texte = (tmp_path / "comparaison.html").read_text()
    lignes = re.findall(r"<tr>(.*?)</tr>", texte)
    clics = next(li for li in lignes if li.startswith("<td class=\"\">Clics</td>"))
    cellules = re.findall(r"<td[^>]*>(.*?)</td>", clics)
    assert "/20" in cellules[1] and cellules[2] == "—"           # pas de phase de sélection : « — »
    assert texte.count("<th>") == 3


# --- diagnostics et disposition dans le rapport ------------------------------------------------------------
def test_rapport_correlations_et_disposition(tmp_path):
    from test_banc_analyse import passation as passation_synthetique
    from test_banc_analyse import passation_derivante
    session, lignes = passation_derivante()
    rapport.generer(tmp_path, session, lignes, figures=False)
    texte = sans_images((tmp_path / "rapport.html").read_text())
    assert "Que suit le biais vertical" in texte and "ouverture des yeux (ap)" in texte
    session, lignes = passation_synthetique(actives=("fixation", "selection"))
    dossier = tmp_path / "autre"
    dossier.mkdir()
    rapport.generer(dossier, session, lignes, figures=False, disposition="grille=1x2,zone_morte=30x20")
    texte = sans_images((dossier / "rapport.html").read_text())
    assert "Que suit le biais vertical" not in texte          # pas de diagnostics enregistrés
    assert "autre disposition : grille 1x2" in texte
    res = json.loads((dossier / "resultats.json").read_text())
    assert res["selection"]["variantes"]["disposition"]["parametres"]["grille"] == [1, 2]
