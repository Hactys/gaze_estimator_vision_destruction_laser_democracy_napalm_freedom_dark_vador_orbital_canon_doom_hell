"""Banc de mesure : protocole, outils statistiques, et analyse validée sur un tracker simulé dont on
connaît les défauts (biais, retard, sensibilité à la tête...)."""
import math

import numpy as np
import pytest

pytest.importorskip("pygame")
from eyetracker.banc import analyse, protocole  # noqa: E402
from eyetracker.banc.protocole import CENTRE, Unites  # noqa: E402

W, H = 1920, 1080
DISP = {"grille": [2, 2], "largeur_bandes": 12, "zone_morte": {"largeur": 30, "hauteur": 40, "aplatissement_haut": 0}}


def phases(graine=1):
    return protocole.construire(W, H, DISP, 2.0, graine=graine)


# --- protocole ----------------------------------------------------------------------------------
def test_protocole_court():
    ph = phases()
    assert [p.nom for p in ph] == ["fixation", "poursuite", "selection", "tete"]
    # durée attendue + calibration v2 (≈ 65 s) : moins de 3 minutes ; au pire ≈ 3 min 15
    assert protocole.duree_totale(ph, 2.0) + 65 <= 180
    assert protocole.duree_max(ph) <= 130


def test_fixations_centre_debut_milieu_fin_et_hors_grille_de_calibration():
    fix = phases()[0].essais
    assert [e.cible for e in fix].count(CENTRE) == 3
    assert fix[0].cible == fix[-1].cible == CENTRE
    calib = {0.05, 0.35, 0.65, 0.95}
    assert all(e.cible[0] not in calib and e.cible[1] not in calib for e in fix)


def test_selection_vise_les_vraies_cases_sans_repetition():
    sel = phases()[2].essais
    zones = [e.zone for e in sel]
    assert len(zones) == protocole.SELECTION_ESSAIS == 20
    assert sorted(z for z in zones if isinstance(z, int)) == [0] * 4 + [1] * 4 + [2] * 4 + [3] * 4
    assert zones.count("gauche") == zones.count("droite") == 2
    assert all(a != b for a, b in zip(zones, zones[1:]))


def test_ordre_et_rythme_tires_au_hasard_mais_reproductibles():
    assert [e.cible for e in phases(3)[0].essais] == [e.cible for e in phases(3)[0].essais]
    ordres = {tuple(e.cible for e in phases(g)[0].essais) for g in range(5)}
    assert len(ordres) > 1
    durees = [e.duree for e in phases()[0].essais]
    assert len(set(durees)) > 5 and all(e.exclusion == protocole.FIX_ETABLISSEMENT for e in phases()[0].essais)
    # graine tirée au hasard par défaut, enregistrée dans la session
    session = protocole.nouvelle_session(phases(7), W, H, DISP, 2.0, 0.5, "x", graine=7)
    assert session["graine"] == 7


def test_guide_tete_parcourt_les_bords():
    e = phases()[3].essais[0]
    assert protocole.position_guide(e.guide, 0.0) == (0.5, 0.5)
    xs = [protocole.position_guide(e.guide, t / 10)[0] for t in range(0, int(e.duree * 10) + 1)]
    assert max(xs) > 0.95 and min(xs) < 0.05


def test_ancienne_session_relue():
    d = dict(phase="fixation", index=0, duree=2.6, cible=[0.5, 0.5], trajectoire=None, zone=None,
             exclusion=1.1, debut=3.0)
    e = protocole.Essai.depuis_dict(d)
    assert e.guide is None and e.fin is None and e.cible == (0.5, 0.5)
    assert protocole.Essai.depuis_dict(dict(d, champ_futur=1)).debut == 3.0


def test_trajectoire_immobile_puis_mouvement():
    tr = phases()[1].essais[0].trajectoire
    assert protocole.position_trajectoire(tr, 0.0) == protocole.position_trajectoire(tr, tr["depart"])
    assert protocole.position_trajectoire(tr, tr["depart"] + 1) != protocole.position_trajectoire(tr, 0.0)


# --- unités et statistiques ---------------------------------------------------------------------
def test_unites():
    u = Unites(1920, 1080, largeur_cm=34.56, distance_cm=60)
    assert u.cm(1920) == pytest.approx(34.56)
    assert u.deg(u.px_depuis_deg(2.0)) == pytest.approx(2.0)
    assert u.deg(55.56 * 60 * math.tan(math.radians(0.5)) * 2) == pytest.approx(1.0, rel=1e-3)
    assert Unites(100, 100).texte(12.0) == "12 px"


def test_wilson():
    lo, hi = analyse.wilson(10, 10)
    assert hi == 1.0 and 0.65 < lo < 0.75
    assert analyse.wilson(0, 0)[0] != analyse.wilson(0, 0)[0]  # nan


def test_premier_passage_interpole():
    t = np.array([0.0, 1.0, 2.0])
    s = np.array([0.0, 0.0, 1.0])
    assert analyse.premier_passage(t, s, 0.5) == pytest.approx(1.5)
    assert math.isnan(analyse.premier_passage(t, s, 2.0))


def test_regression_ic():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 2, 30)
    y = 3 + 50 * t + rng.normal(0, 5, 30)
    coef, demi = analyse.regression(np.column_stack([np.ones(30), t]), y)
    assert coef[1] == pytest.approx(50, abs=3 * demi[1])
    assert 0 < demi[1] < 10
    assert analyse.student(10) == pytest.approx(2.228)


def test_periode_de_grace_passee_au_selecteur():
    class Ancien:
        def __init__(self):
            pass

    class Nouveau:
        def __init__(self, tolerance=0.1):
            self.grace = tolerance

    class Nomme:
        def __init__(self, a=1, grace=0.2):
            pass
    assert analyse._param_grace(Ancien) is None
    assert analyse._param_grace(Nouveau) == "tolerance"
    assert analyse._param_grace(Nomme) == "grace"
    from eyetracker.main import Selecteur
    sel = analyse.creer_selecteur(0.35)
    if analyse._param_grace(Selecteur):
        assert getattr(sel, "grace", 0.35) == 0.35


def test_bcea_cercle():
    rng = np.random.default_rng(0)
    pts = rng.normal(0, 10, (20000, 2))
    # BCEA = 2 k π σx σy avec k = -ln(0.32)
    assert analyse.bcea(pts) == pytest.approx(2 * analyse.K_BCEA * math.pi * 100, rel=0.05)


# --- analyse sur tracker simulé -----------------------------------------------------------------
@pytest.fixture(scope="module")
def simulation():
    pytest.importorskip("mediapipe")
    from eyetracker.banc import simulation as sim
    return sim


def passer(sim, graine=1, **params):
    ph = phases()
    modele = sim.ModeleSimule(graine=graine, **params)
    lignes = sim.simuler(ph, modele)
    session = protocole.nouvelle_session(ph, W, H, DISP, 2.0, 0.5, "simulation", largeur_cm=34.5, graine=1)
    r, u = analyse.analyser(session, lignes)
    r["_modele"] = modele
    return r, u, session, lignes


def pendant_un_essai(session, t, marge=0.5):
    """Instant t pendant un essai (loin de ses bords) : les clignements des pauses ne sont pas enregistrés."""
    return any(e["debut"] + marge <= t <= e["debut"] + e["duree"] - marge
               for p in session["phases"] for e in p["essais"] if e["debut"] is not None)


SANS_DEFAUT = dict(biais=(0, 0), gain=(0, 0), courbure=0, bruit=(0.0005, 0.0005), bruit_lent=0,
                   taux_clignement=0, erreur_tete=0)


def test_biais_connu_retrouve(simulation):
    params = dict(SANS_DEFAUT, biais=(0.02, -0.01))
    r, *_ = passer(simulation, **params)
    attendu = math.hypot(0.02 * W, 0.01 * H)
    fx = r["fixation"]
    assert fx["exactitude_moyenne"] == pytest.approx(attendu, rel=0.15)
    assert fx["biais_global"][0] == pytest.approx(0.02 * W, rel=0.15)
    # un pur décalage disparaît quand on le retire
    assert fx["decomposition"]["apres_recentrage"] < 0.25 * fx["decomposition"]["totale"]


def test_retard_connu_retrouve(simulation):
    r, *_ = passer(simulation, **dict(SANS_DEFAUT, latence=0.15))
    # retard brut = latence injectée (+ ~ une demi-image de quantification)
    assert r["poursuite"]["retard_brut"] == pytest.approx(0.15, abs=0.04)
    assert r["poursuite"]["retard"] >= r["poursuite"]["retard_brut"]  # le filtre ajoute du retard
    assert r["echelons"]["filtre"]["t50"] > r["echelons"]["brut"]["t50"]


def test_sensibilite_tete_retrouvee(simulation):
    r, u, *_ = passer(simulation, **dict(SANS_DEFAUT, erreur_tete=0.002))
    te = r["tete"]
    assert te["pente_yaw"] == pytest.approx(0.002 * W, rel=0.3)
    assert te["rapport"] > 2
    assert te["amplitude_yaw"] > 20
    # notée en px/° rapportés à l'erreur sans compensation (1° d'angle visuel à la distance mesurée)
    assert te["px_par_degre"] == pytest.approx(u.px_depuis_deg(1.0))
    assert te["rapport_yaw"] == pytest.approx(te["pente_yaw"] / te["px_par_degre"])
    crit = {c["critere"]: c for c in r["synthese"]["criteres"]}
    assert crit["Robustesse aux mouvements de tête"]["niveau"] == analyse._niveau(te["rapport_pente"], [0.25, 0.5, 1.0])


def test_tete_compensee_excellente(simulation):
    r, *_ = passer(simulation, **SANS_DEFAUT)
    assert r["tete"]["rapport_pente"] < 0.1
    crit = {c["critere"]: c for c in r["synthese"]["criteres"]}
    assert crit["Robustesse aux mouvements de tête"]["niveau"] == 0


def test_clignements_reperes_et_exclus(simulation):
    """Image aberrante juste avant chaque coupure : les fenêtres sont retrouvées, et la stabilité sans
    elles redevient celle d'un tracker sans clignement."""
    base = dict(SANS_DEFAUT, bruit=(0.003, 0.003))
    propre, *_ = passer(simulation, **base)
    r, _, session, _ = passer(simulation, **dict(base, taux_clignement=0.6, aberration=0.3))
    vrais = [c for c in r["_modele"].clignements if c[1] and pendant_un_essai(session, c[0])]
    cl = r["signal"]["clignements"]
    assert cl["coupures"] == pytest.approx(len(vrais), abs=max(2, 0.15 * len(vrais)))
    assert cl["sauts_avant"] >= 0.8 * cl["coupures"]          # l'image aberrante précède la coupure
    fx, fx0 = r["fixation"], propre["fixation"]
    assert fx["touchees"]
    assert fx["sd_moyenne"] == pytest.approx(fx0["sd_moyenne"], rel=0.35)
    assert fx["avec_clignements"]["sd_moyenne"] > 2 * fx["sd_moyenne"]
    assert not fx["douteux"]                                   # plus de « fixations douteuses »
    assert fx["exactitude_moyenne"] < 2 * fx0["exactitude_moyenne"] + 5


def test_clignements_non_detectes_vus_comme_pics(simulation):
    r, _, session, _ = passer(simulation, **dict(SANS_DEFAUT, bruit=(0.003, 0.003), taux_clignement=0.4,
                                                  aberration=0.3, non_detectes=1.0))
    vrais = [c for c in r["_modele"].clignements if pendant_un_essai(session, c[0])]
    cl = r["signal"]["clignements"]
    assert cl["coupures"] == 0 and len(vrais) > 10
    hors_tete = len(vrais) * 0.8           # pas de recherche de pics pendant la phase tête
    assert cl["pics"] >= 0.6 * hors_tete
    assert r["fixation"]["avec_clignements"]["sd_moyenne"] > 2 * r["fixation"]["sd_moyenne"]


def test_latence_pipeline_mesuree(simulation):
    r, *_ = passer(simulation, **dict(SANS_DEFAUT, latence=0.1, latence_affichage=0.02))
    lat = r["latence"]
    assert lat["traitement"] == pytest.approx(0.1, abs=0.005)
    assert lat["pipeline"] == pytest.approx(0.12, abs=0.005)
    assert lat["totale"] == pytest.approx(0.12 + lat["filtre"])
    crit = [c["critere"] for c in r["synthese"]["criteres"]]
    assert "Réactivité (latence mesurée)" in crit


def test_derive_par_regression(simulation):
    r, *_ = passer(simulation, **dict(SANS_DEFAUT, bruit=(0.003, 0.003), derive=(0.0, 0.06)))
    dv = r["derive"]
    assert dv["significative"]
    lo, hi = dv["pente_ic95"][1]
    assert lo <= 0.06 * H <= hi or dv["pente"][1] == pytest.approx(0.06 * H, rel=0.25)
    assert dv["n_selection"] > 10
    r0, *_ = passer(simulation, **dict(SANS_DEFAUT, bruit=(0.003, 0.003)))
    assert abs(r0["derive"]["pente"][1]) < 0.2 * 0.06 * H


def test_clics_omissions_et_mauvaises_cases_separees(simulation):
    r, *_ = passer(simulation, **dict(SANS_DEFAUT, biais=(0.3, 0.0)))
    sel = r["selection"]
    assert sel["erreurs"] > 0
    crit = {c["critere"].split(" (")[0]: c for c in r["synthese"]["criteres"]}
    assert crit["Clics : mauvaise case"]["niveau"] == 3
    assert sel["erreurs"] + sel["aucun"] + sel["reussis"] == sel["n"] == 20


def test_rejeu_avec_recalibration(simulation):
    """Un décalage constant modéré : la recalibration au clic l'apprend (décalage final ≈ −biais)."""
    r, *_ = passer(simulation, **dict(SANS_DEFAUT, biais=(0.04, 0.05)))
    var = r["selection"]["variantes"]
    assert set(var) == {"sans", "recentrage", "recalibration", "fixation"}
    dec = np.array(var["recalibration"]["decalage_final"])
    assert dec == pytest.approx([-0.04 * W, -0.05 * H], rel=0.35)
    assert var["recentrage"]["reussis"] >= var["sans"]["reussis"]


def test_ancienne_passation_sans_horodatage(simulation, tmp_path):
    from eyetracker.banc import rapport
    _, _, session, lignes = passer(simulation)
    anciennes = [{k: v for k, v in li.items() if k not in ("t_capture", "t_sortie", "t_affiche")} for li in lignes]
    session = dict(session, graine=None, selection={}, safe=None, recalibration={})
    analyse.enregistrer(tmp_path, session, anciennes)
    r, _ = rapport.generer(tmp_path, *analyse.charger(tmp_path), figures=False)
    assert "pipeline" not in r["latence"] and "filtre" in r["latence"]
    assert any("poursuite" in c["critere"] for c in r["synthese"]["criteres"])


def test_tracker_parfait_tout_reussi(simulation):
    r, *_ = passer(simulation, **SANS_DEFAUT)
    assert r["selection"]["taux"] == 1.0 and r["selection"]["erreurs"] == 0
    assert r["fixation"]["exactitude_moyenne"] < 10
    assert r["signal"]["perte_globale"] < 0.01
    assert r["synthese"]["niveau_global"] == 0


def test_gros_biais_fait_echouer_les_clics(simulation):
    r, *_ = passer(simulation, **dict(SANS_DEFAUT, biais=(0.3, 0.0)))
    assert r["selection"]["taux"] < 0.7
    assert r["synthese"]["niveau_global"] == 3
    assert r["grille_actuelle"]["dans_la_case"] < 0.5


def test_enregistrement_et_rapport(simulation, tmp_path):
    from eyetracker.banc import rapport
    r, _, session, lignes = passer(simulation)
    analyse.enregistrer(tmp_path, session, lignes)
    session2, lignes2 = analyse.charger(tmp_path)
    r2, _ = rapport.generer(tmp_path, session2, lignes2, figures=True)
    assert (tmp_path / "rapport.html").exists() and (tmp_path / "resultats.json").exists()
    assert r2["fixation"]["exactitude_moyenne"] == pytest.approx(r["fixation"]["exactitude_moyenne"], rel=1e-4)
    assert r2["latence"]["pipeline"] == pytest.approx(r["latence"]["pipeline"], abs=1e-4)
    texte = (tmp_path / "rapport.html").read_text()
    assert "le filtre le divise par" in texte
    import re
    assert not re.search(r"\bnan\b", re.sub(r'src="data:[^"]*"', "", texte))  # pas de valeur non calculée affichée
    rapport.comparer([tmp_path, tmp_path], tmp_path / "comparaison.html")
    assert "recalibration" in (tmp_path / "comparaison.html").read_text()
