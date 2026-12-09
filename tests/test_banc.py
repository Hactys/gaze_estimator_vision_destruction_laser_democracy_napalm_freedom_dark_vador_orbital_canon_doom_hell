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
    assert [p.nom for p in ph] == ["fixation", "poursuite", "tete", "selection"]
    assert protocole.duree_totale(ph) <= 120  # + calibration : moins de 3 minutes


def test_fixations_centre_debut_milieu_fin_et_hors_grille_de_calibration():
    fix = phases()[0].essais
    assert [e.cible for e in fix].count(CENTRE) == 3
    assert fix[0].cible == fix[-1].cible == CENTRE
    calib = {0.05, 0.35, 0.65, 0.95}
    assert all(e.cible[0] not in calib and e.cible[1] not in calib for e in fix)


def test_selection_vise_les_vraies_cases_sans_repetition():
    sel = phases()[3].essais
    zones = [e.zone for e in sel]
    assert sorted(z for z in zones if isinstance(z, int)) == [0, 0, 1, 1, 2, 2, 3, 3]
    assert {"gauche", "droite"} <= set(zones)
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


def passer(sim, **params):
    ph = phases()
    modele = sim.ModeleSimule(graine=1, **params)
    lignes = sim.simuler(ph, modele)
    session = protocole.nouvelle_session(ph, W, H, DISP, 2.0, 0.5, "simulation", largeur_cm=34.5)
    r, u = analyse.analyser(session, lignes)
    return r, u, session, lignes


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
    r, *_ = passer(simulation, **dict(SANS_DEFAUT, erreur_tete=0.002))
    te = r["tete"]
    assert te["pente_yaw"] == pytest.approx(0.002 * W, rel=0.3)
    assert te["rapport"] > 2
    assert te["amplitude_yaw"] > 20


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
    r2, _ = rapport.generer(tmp_path, session2, lignes2, figures=False)
    assert (tmp_path / "rapport.html").exists() and (tmp_path / "resultats.json").exists()
    assert r2["fixation"]["exactitude_moyenne"] == pytest.approx(r["fixation"]["exactitude_moyenne"], rel=1e-4)
