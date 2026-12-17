"""Banc de mesure, analyse : outils statistiques, détection des clignements et métriques de chaque phase
vérifiées sur des données synthétiques exactes (on sait ce que l'analyse doit retrouver), cas limites
(données vides, NaN, une seule cible) et synthèse des verdicts."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pygame")
from eyetracker.banc import analyse, protocole  # noqa: E402
from eyetracker.banc import simulation as sim  # noqa: E402  (ligne() n'a pas besoin de MediaPipe)
from eyetracker.banc.protocole import CENTRE, Essai, Phase, Unites  # noqa: E402

W, H = 1920, 1080
DISP = {"grille": [2, 2], "largeur_bandes": 12, "zone_morte": {"largeur": 30, "hauteur": 40, "aplatissement_haut": 0}}
FPS = 30.0
TETE = (0.0, 0.0, 0.0, 60.0)


def regard_exact(t, ph, e):
    """Le regard mesuré (filtré et brut) est exactement sur la cible."""
    p = e.position(t)
    return True, p, p, TETE


def passation(regard=regard_exact, actives=("fixation",), graine=1, arrets=None, **kw_session):
    """Passation synthétique : seules les phases `actives` sont jouées (les autres restent sans début).
    regard(t, phase, essai) -> (valide, (gx, gy), (rx, ry), (yaw, pitch, roll, dist)), normalisés.
    arrets : {(phase, index): durée réelle} pour un essai arrêté avant sa durée prévue."""
    phases = protocole.construire(W, H, DISP, 2.0, graine=graine)
    lignes, t = [], 10.0
    for ph in phases:
        if ph.nom not in actives:
            continue
        t += 2.0                                    # pause entre deux phases : rien n'est enregistré
        for e in ph.essais:
            e.debut = t
            duree = (arrets or {}).get((ph.nom, e.index), e.duree)
            while t < e.debut + duree:
                ok, g, r, tete = regard(t, ph, e)
                lignes.append(sim.ligne(t, ph.nom, e.index, ok, g, r, tete, t_capture=t - 0.05 if ok else None,
                                        t_sortie=t, t_affiche=t + 0.01))
                t += 1 / FPS
            e.fin = t
    session = protocole.nouvelle_session(phases, W, H, DISP, 2.0, 0.5, "synthétique", graine=graine, **kw_session)
    return session, lignes


def donnees(points, phase="fixation", t0=0.0, dt=1 / FPS, essai=0):
    """Donnees à partir d'une liste de regards normalisés (None : image sans regard)."""
    lignes = [sim.ligne(t0 + i * dt, phase if isinstance(phase, str) else phase[i], essai, p is not None, p, p, TETE)
              for i, p in enumerate(points)]
    return analyse.Donnees(lignes, W, H)


# --- outils statistiques ------------------------------------------------------------------------
def test_bootstrap_moyenne_encadre_la_moyenne_et_ignore_les_nan():
    v = [10.0, 12.0, 11.0, 9.0, 13.0, float("nan"), float("inf")]
    lo, hi = analyse.bootstrap_moyenne(v)
    assert lo <= 11.0 <= hi and 9.0 <= lo and hi <= 13.0
    assert analyse.bootstrap_moyenne(v) == (lo, hi)                 # graine fixe : reproductible
    assert all(math.isnan(x) for x in analyse.bootstrap_moyenne([1.0, 2.0, float("nan")]))  # < 3 valeurs


def test_student_et_regression_sous_determinee():
    assert math.isnan(analyse.student(0))
    assert analyse.student(1) == pytest.approx(12.706)
    assert analyse.student(100) == pytest.approx(1.96 + 2.5 / 100)  # approximation au-delà de la table
    coef, demi = analyse.regression(np.array([[1.0, 0.0], [1.0, 1.0]]), np.array([2.0, 5.0]))
    assert coef == pytest.approx([2.0, 3.0])
    assert np.isnan(demi).all()                                      # n <= k : pas d'intervalle


def test_regression_exacte_intervalle_nul():
    t = np.arange(10.0)
    coef, demi = analyse.regression(np.column_stack([np.ones(10), t]), 1 + 2 * t)
    assert coef == pytest.approx([1.0, 2.0])
    assert demi == pytest.approx([0.0, 0.0], abs=1e-9)


def test_premier_passage_des_le_premier_echantillon():
    t, s = np.array([0.2, 0.3]), np.array([0.8, 1.0])
    assert analyse.premier_passage(t, s, 0.5) == pytest.approx(0.2)


def test_rms_s2s():
    pts = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]])
    assert analyse.rms_s2s(pts) == pytest.approx(5.0)
    assert math.isnan(analyse.rms_s2s(pts[:2]))


def test_bcea_cas_limites():
    assert math.isnan(analyse.bcea(np.zeros((4, 2))))
    ligne = np.column_stack([np.arange(10.0), np.zeros(10)])        # aucune dispersion en y : aire nulle
    assert analyse.bcea(ligne) == 0.0
    diag = np.column_stack([np.arange(10.0), np.arange(10.0)])      # points alignés (corrélation 1)
    assert analyse.bcea(diag) < 1e-4 * analyse.bcea(np.column_stack([np.arange(10.0), np.arange(10.0)[::-1] % 3]))


def test_ellipse_covariance_orientee_selon_la_dispersion():
    assert analyse.ellipse_covariance(np.zeros((4, 2))) is None
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.normal(0, 20, 5000), rng.normal(0, 5, 5000)])
    a, b, angle = analyse.ellipse_covariance(pts)
    k = math.sqrt(2 * analyse.K_BCEA)
    assert a == pytest.approx(k * 20, rel=0.05) and b == pytest.approx(k * 5, rel=0.05)
    assert min(abs(angle), abs(abs(angle) - 180)) < 3               # grand axe horizontal


def test_ajuster_affine_retrouve_la_transformation():
    rng = np.random.default_rng(1)
    src = rng.uniform(0, 1000, (10, 2))
    m = np.array([[1.1, 0.2], [-0.1, 0.9]])
    dst = src @ m + np.array([5.0, -7.0])
    f = ajuster = analyse.ajuster_affine(src, dst)
    assert f(src) == pytest.approx(dst)
    assert ajuster(np.array([0.0, 0.0]))[0] == pytest.approx([5.0, -7.0])


def test_niveau_seuils_et_sens():
    assert analyse._niveau(0.5, [1, 2, 3]) == 0
    assert analyse._niveau(1.0, [1, 2, 3]) == 1                     # le seuil appartient au niveau suivant
    assert analyse._niveau(10, [1, 2, 3]) == 3
    assert analyse._niveau(0.999, [0.99, 0.95, 0.85], inverse=True) == 0   # plus c'est grand, mieux c'est
    assert analyse._niveau(0.9, [0.99, 0.95, 0.85], inverse=True) == 2
    assert analyse._niveau(0.5, [0.99, 0.95, 0.85], inverse=True) == 3
    assert analyse._niveau(None, [1]) is None and analyse._niveau(float("nan"), [1]) is None


def test_grilles_part_dans_la_case():
    assert all(g["dans_la_case"] == 1.0 for g in analyse.grilles(np.zeros((50, 2)), W, H, 230, 13))
    loin = analyse.grilles(np.full((50, 2), 2000.0), W, H, 230, 13)
    assert all(g["dans_la_case"] == 0.0 for g in loin)
    g = {x["grille"]: x for x in analyse.grilles(np.zeros((1, 2)), W, H, 230, 13)}
    assert [x["grille"] for x in analyse.grilles(np.zeros((1, 2)), W, H, 230, 13)] == \
        [f"{li}x{co}" for li, co in analyse.GRILLES]
    assert g["2x2"]["case"] == pytest.approx([(W - 2 * 230) / 2 - 13, H / 2 - 13])
    # erreur horizontale de 200 px : tient dans les cases larges, pas dans les étroites
    ev = np.array([[200.0, 0.0]])
    g = {x["grille"]: x["dans_la_case"] for x in analyse.grilles(ev, W, H, 230, 13)}
    assert g["1x2"] == 1.0 and g["5x6"] == 0.0


def test_sans_prives_serialisable_strictement():
    r = {"a": np.float64(1.5), "_tableau": np.zeros(3), "b": [float("nan"), np.int64(2), (float("inf"),)],
         "c": {"_x": 1, "y": None}}
    s = analyse.sans_prives(r)
    assert s == {"a": 1.5, "b": [None, 2, [None]], "c": {"y": None}}
    json.dumps(s, allow_nan=False)


# --- entrées / sorties --------------------------------------------------------------------------
def test_enregistrer_charger_aller_retour(tmp_path):
    lignes = [sim.ligne(10.0, "fixation", 0, True, (0.25, 0.75), (0.2, 0.7), (1.0, -2.0, 0.0, 55.0), t_capture=9.95),
              sim.ligne(10.033, "fixation", 0, False, None, None, None),
              dict(t=10.066, phase="poursuite", essai=1, valide=1, gx=0.5, gy=0.5, inconnu="ignoré")]
    session = {"tracker": "v2", "tableau": np.array([1, 2]), "nombre": np.float32(0.5), "entier": np.int64(3)}
    analyse.enregistrer(tmp_path / "sous" / "dossier", session, lignes)
    s2, l2 = analyse.charger(tmp_path / "sous" / "dossier")
    assert s2 == {"tracker": "v2", "tableau": [1, 2], "nombre": 0.5, "entier": 3}
    assert l2[0]["phase"] == "fixation" and l2[0]["essai"] == 0 and l2[0]["valide"] == 1
    assert l2[0]["gx"] == pytest.approx(0.25) and l2[0]["t_capture"] == pytest.approx(9.95)
    assert l2[1]["valide"] == 0 and math.isnan(l2[1]["gx"]) and math.isnan(l2[1]["dist"])
    assert math.isnan(l2[2]["rx"]) and "inconnu" not in l2[2]          # colonnes absentes : nan


def test_enregistrer_refuse_un_objet_non_serialisable(tmp_path):
    with pytest.raises(TypeError):
        analyse.enregistrer(tmp_path, {"x": object()}, [])


def test_flottant_tolerant():
    assert analyse._flottant("1.5") == 1.5
    assert math.isnan(analyse._flottant("")) and math.isnan(analyse._flottant(None))


def test_phases_session_et_exclusion_par_defaut():
    session, _ = passation(actives=())
    phases = analyse.phases_session(session)
    assert [p.nom for p in phases] == ["fixation", "poursuite", "selection", "tete"]
    assert all(isinstance(e, Essai) for p in phases for e in p.essais)
    assert analyse.protocole_exclusion(phases[0].essais, 0) == protocole.FIX_ETABLISSEMENT
    assert analyse.protocole_exclusion([], 99) == protocole.FIX_ETABLISSEMENT
    assert analyse.protocole_exclusion([Essai("fixation", 3, 1.0, exclusion=0.2)], 3) == 0.2


# --- données et clignements ---------------------------------------------------------------------
def test_donnees_regard_nan_rend_l_image_invalide():
    lignes = [sim.ligne(0.0, "fixation", 0, True, (0.5, 0.5), (0.5, 0.5), TETE),
              dict(sim.ligne(0.033, "fixation", 0, True, (0.5, 0.5), (0.5, 0.5), TETE), gx=float("nan")),
              dict(sim.ligne(0.066, "fixation", 0, True, (0.5, 0.5), (0.5, 0.5), TETE), rx=float("nan"))]
    for li in lignes:                              # ancienne passation : pas d'horodatage de capture
        for k in ("t_capture", "t_sortie", "t_affiche"):
            li.pop(k)
    d = analyse.Donnees(lignes, W, H)
    assert d.valide.tolist() == [True, False, True]
    assert d.brut_ok.tolist() == [True, False, False]
    assert d.g[0] == pytest.approx([W / 2, H / 2])
    assert np.isnan(d.t_capture).all() and len(d.t_affiche) == 3
    assert d.masque("fixation", 0).all() and not d.masque("fixation", 1).any()


def test_donnees_vides():
    d = analyse.Donnees([], W, H)
    assert d.g.shape == (0, 2) and d.evenements == [] and len(d.propre) == 0


def test_coupure_breve_reperee_avec_ses_fenetres():
    pts = [(0.5, 0.5)] * 30 + [None] * 6 + [(0.5, 0.5)] * 30      # 0,2 s sans regard
    d = donnees(pts)
    (ev,) = d.evenements
    assert ev["type"] == "coupure"
    assert ev["debut"] == pytest.approx(30 / FPS - analyse.CLIGNEMENT_AVANT)
    assert ev["fin"] == pytest.approx(36 / FPS + analyse.CLIGNEMENT_APRES)
    assert ev["duree"] == pytest.approx(6 / FPS)
    assert ev["saut_avant"] == 0.0 and ev["saut_apres"] == 0.0
    # images exclues : 0,1 s avant, la coupure, 0,4 s après
    assert d.fenetre.sum() == pytest.approx(3 + 6 + 13, abs=1)
    assert not (d.propre & d.fenetre).any()


def test_perte_longue_et_coupures_non_comptees():
    longue = donnees([(0.5, 0.5)] * 10 + [None] * 40 + [(0.5, 0.5)] * 10)       # 1,3 s
    assert [e["type"] for e in longue.evenements] == ["perte"]
    debut = donnees([None] * 5 + [(0.5, 0.5)] * 20)                            # pas d'image avant
    assert debut.evenements == []
    fin = donnees([(0.5, 0.5)] * 20 + [None] * 5)                              # pas d'image après
    assert fin.evenements == []
    phases = ["fixation"] * 15 + ["poursuite"] * 15                            # trou à cheval sur deux phases
    pts = [(0.5, 0.5)] * 12 + [None] * 6 + [(0.5, 0.5)] * 12
    assert donnees(pts, phase=phases).evenements == []


def test_image_aberrante_avant_la_coupure_mesuree():
    pts = [(0.5, 0.5)] * 20 + [(0.5, 0.8)] + [None] * 5 + [(0.5, 0.5)] * 20
    (ev,) = donnees(pts).evenements
    assert ev["type"] == "coupure" and ev["saut_avant"] == pytest.approx(0.3 * H)


def test_pic_sans_coupure_et_pas_pendant_la_tete():
    pts = [(0.5, 0.5)] * 20 + [(0.5, 0.75)] + [(0.5, 0.5)] * 20
    (ev,) = donnees(pts).evenements
    assert ev["type"] == "pic" and ev["saut_avant"] == pytest.approx(0.25 * H)
    assert ev["debut"] == pytest.approx(20 / FPS - analyse.CLIGNEMENT_AVANT)
    assert donnees(pts, phase="tete").evenements == []
    petit = [(0.5, 0.5)] * 20 + [(0.5, 0.55)] + [(0.5, 0.5)] * 20          # sous le seuil : pas un pic
    assert donnees(petit).evenements == []


def test_pic_et_coupure_qui_se_chevauchent_fusionnes():
    pts = [(0.5, 0.5)] * 20 + [(0.5, 0.75)] + [(0.5, 0.5)] * 4 + [None] * 5 + [(0.5, 0.5)] * 20
    (ev,) = donnees(pts).evenements
    assert ev["type"] == "coupure"                          # la coupure l'emporte sur le pic
    assert ev["debut"] == pytest.approx(20 / FPS - analyse.CLIGNEMENT_AVANT)   # mais la fenêtre part du pic
    assert ev["fin"] == pytest.approx(30 / FPS + analyse.CLIGNEMENT_APRES)


# --- fixations ----------------------------------------------------------------------------------
BIAIS = (30.0, -20.0)    # px


def regard_biaise(t, ph, e):
    c = np.array(e.position(t)) + np.array(BIAIS) / [W, H]
    return True, tuple(c), tuple(c), TETE


@pytest.fixture(scope="module")
def fixations_biaisees():
    session, lignes = passation(regard_biaise, largeur_cm=34.5, distance_cm=60.0)
    return analyse.analyser(session, lignes)


def test_fixations_biais_constant_exact(fixations_biaisees):
    r, u = fixations_biaisees
    fx = r["fixation"]
    e = math.hypot(*BIAIS)
    assert fx["n_essais"] == fx["n_exploitables"] == 15
    assert fx["exactitude_moyenne"] == pytest.approx(e) and fx["exactitude_max"] == pytest.approx(e)
    assert fx["biais_global"] == pytest.approx(list(BIAIS))
    assert fx["exactitude_x"] == pytest.approx(30.0) and fx["exactitude_y"] == pytest.approx(20.0)
    assert fx["exactitude_ic95"] == pytest.approx((e, e))
    assert fx["sd_moyenne"] == pytest.approx(0.0, abs=1e-6) and fx["bcea_moyenne"] == pytest.approx(0.0, abs=1e-6)
    assert all(v == pytest.approx(e) for v in fx["rayons"].values())
    assert fx["rayon95_pire_cible"] == pytest.approx(e)
    # un décalage pur : le retirer (ou corriger en affine) annule l'erreur
    dec = fx["decomposition"]
    assert dec["totale"] == pytest.approx(e)
    assert dec["apres_recentrage"] == pytest.approx(0.0, abs=1e-6)
    assert dec["apres_affine"] == pytest.approx(0.0, abs=1e-6)
    assert dec["dispersion"] == pytest.approx(0.0, abs=1e-6)
    assert fx["touchees"] == [] and fx["douteux"] == []
    assert fx["avec_clignements"]["exactitude_moyenne"] == pytest.approx(e)


def test_fixations_regions_et_passages_au_centre(fixations_biaisees):
    fx = fixations_biaisees[0]["fixation"]
    assert {k: v["n"] for k, v in fx["regions"].items()} == {"centre": 3, "coins": 4, "bords": 4, "intermédiaire": 4}
    pc = fx["passages_centre"]
    assert len(pc) == 3 and pc[0]["t"] == 0 and pc[1]["t"] > 0 and pc[2]["t"] > pc[1]["t"]
    assert pc[0]["biais"] == pytest.approx(list(BIAIS))


def test_decalage_global_conclusion_et_recentrage_parfait(fixations_biaisees):
    r, u = fixations_biaisees
    assert any("décalage global" in c for c in r["synthese"]["conclusions"])
    assert r["grille_actuelle"]["dans_la_case"] == 1.0
    assert r["grille_recommandee"] == "5x6"                   # erreur de 36 px : toutes les grilles tiennent


def test_fixations_debut_d_essai_exclu():
    """Le regard ailleurs pendant la saccade (début de l'essai) n'entre pas dans l'exactitude."""
    def regard(t, ph, e):
        if t < e.debut + 0.5:
            return True, (0.95, 0.05), (0.95, 0.05), TETE
        return regard_exact(t, ph, e)
    fx = analyse.analyser(*passation(regard))[0]["fixation"]
    assert fx["exactitude_moyenne"] == pytest.approx(0.0, abs=1e-6)


def test_fixations_bruit_connu():
    rng = np.random.default_rng(3)
    sigma = 4.0

    def regard(t, ph, e):
        c = np.array(e.position(t)) + rng.normal(0, sigma, 2) / [W, H]
        return True, tuple(c), tuple(c), TETE
    fx = analyse.analyser(*passation(regard))[0]["fixation"]
    assert fx["sd_moyenne"] == pytest.approx(sigma * math.sqrt(2), rel=0.2)
    assert fx["s2s_moyen"] == pytest.approx(2 * sigma, rel=0.2)            # écarts successifs : 2σ² par axe
    assert fx["bcea_moyenne"] == pytest.approx(2 * analyse.K_BCEA * math.pi * sigma ** 2, rel=0.35)
    assert fx["sd_brut_moyenne"] == pytest.approx(fx["sd_moyenne"])        # brut = filtré ici
    assert fx["exactitude_moyenne"] < 3 * sigma
    lo, hi = fx["sd_ic95"]
    assert lo <= fx["sd_moyenne"] <= hi


def test_fixations_perte_douteuse_et_coins():
    """Une cible perdue, une cible très dispersée (regard ailleurs), un biais seulement dans les coins."""
    cibles = [tuple(e["cible"]) for e in passation(actives=())[0]["phases"][0]["essais"]]
    def coin(c):
        return abs(c[0] - 0.5) > 0.3 and abs(c[1] - 0.5) > 0.3
    perdue, oscille = [i for i, c in enumerate(cibles) if not coin(c) and c != CENTRE][:2]

    def regard(t, ph, e):
        c = np.array(e.position(t))
        if e.index == perdue:
            return False, None, None, TETE
        if e.index == oscille:                            # regard qui oscille de ± 60 px
            c = c + np.array([60.0 if round(t * FPS) % 2 else -60.0, 0.0]) / [W, H]
        elif coin(c):
            c = c + np.array([80.0, 0.0]) / [W, H]
        return True, tuple(c), tuple(c), TETE
    r, u = analyse.analyser(*passation(regard))
    fx = r["fixation"]
    p = fx["essais"][perdue]
    assert p["n_valides"] == 0 and p["perte"] == 1.0 and "exactitude" not in p
    assert fx["n_exploitables"] == 14
    assert fx["douteux"] == [oscille]
    assert fx["regions"]["coins"]["exactitude"] == pytest.approx(80.0)
    assert fx["regions"]["centre"]["exactitude"] == pytest.approx(0.0, abs=1e-6)
    s = r["synthese"]
    assert any("coins" in c for c in s["conclusions"])
    assert any("très dispersées" in c and f"n° {oscille}" in c for c in s["limites"])


def test_fixations_trop_peu_d_images_propres():
    """Moins de FIX_MIN_IMAGES images propres après l'établissement : cible non exploitée."""
    def regard(t, ph, e):
        if t >= e.debut + protocole.FIX_ETABLISSEMENT + 3 / FPS:
            return False, None, None, TETE
        return regard_exact(t, ph, e)
    fx = analyse.analyser(*passation(regard))[0]["fixation"]
    assert fx["n_exploitables"] == 0 and "exactitude_moyenne" not in fx
    assert all(e["perte"] > 0.5 for e in fx["essais"])


def test_une_seule_fixation_exploitable():
    session, lignes = passation()
    fin = session["phases"][0]["essais"][0]
    fin = fin["debut"] + fin["duree"]
    for e in session["phases"][0]["essais"][1:]:
        e["debut"] = None
    lignes = [li for li in lignes if li["t"] < fin]
    session["interrompu"] = True
    r, _ = analyse.analyser(session, lignes)
    assert r["fixation"]["n_exploitables"] == 1


def test_deux_fixations_exploitables_sans_intervalle():
    session, lignes = passation()
    garde = session["phases"][0]["essais"][1]
    fin = garde["debut"] + garde["duree"]
    for e in session["phases"][0]["essais"][2:]:
        e["debut"] = None
    r, _ = analyse.analyser(session, [li for li in lignes if li["t"] < fin])
    fx = r["fixation"]
    assert fx["n_exploitables"] == 2
    assert all(math.isnan(x) for x in fx["exactitude_ic95"])    # bootstrap : 3 cibles au moins
    assert "derive" in r and r["derive"] == {}                   # moins de 6 fixations : pas de régression


# --- échelons, poursuite, tête --------------------------------------------------------------------
def test_echelons_retard_connu():
    """Regard filtré qui saute vers la nouvelle cible 150 ms après son apparition, brut après 50 ms."""
    def regard(t, ph, e):
        prec = ph.essais[e.index - 1] if e.index else e
        g = e.cible if t >= e.debut + 0.15 else prec.cible
        r = e.cible if t >= e.debut + 0.05 else prec.cible
        return True, g, r, TETE
    ech = analyse.analyser(*passation(regard))[0]["echelons"]
    assert ech["n"] == 14
    assert ech["filtre"]["t50"] == pytest.approx(0.15, abs=1.5 / FPS)
    assert ech["brut"]["t50"] == pytest.approx(0.05, abs=1.5 / FPS)
    assert ech["retard_filtre"] == pytest.approx(0.10, abs=1 / FPS)
    assert ech["filtre"]["montee"] < 1.5 / FPS                 # saut franc : montée en moins d'une image
    assert ech["filtre"]["depassement"] == pytest.approx(0.0, abs=1e-9)
    assert ech["filtre"]["stabilisation"] == pytest.approx(0.15, abs=1.5 / FPS)
    e0 = ech["echelons"][0]
    assert e0["filtre"]["amplitude"] > analyse.AMPLITUDE_MIN * H
    assert ech["_courbes"].shape == (14, len(ech["_temps"]))


def test_echelons_trop_petits_ignores():
    ess = [Essai("fixation", i, 2.0, cible=(0.5, 0.5 + 0.01 * i), exclusion=0.9, debut=10.0 + 2 * i) for i in range(3)]
    lignes = [sim.ligne(t, "fixation", int((t - 10) // 2), True, ess[int((t - 10) // 2)].cible,
                        ess[int((t - 10) // 2)].cible, TETE) for t in np.arange(10.0, 15.99, 1 / FPS)]
    d = analyse.Donnees(lignes, W, H)
    out = analyse.analyser_echelons(d, ess, W, H)
    assert out == {"echelons": [], "n": 0}


def test_poursuite_retard_et_gain():
    """Regard qui suit la trajectoire exactement, avec 100 ms de retard."""
    def regard(t, ph, e):
        p = protocole.position_trajectoire(e.trajectoire, t - e.debut - 0.1)
        return True, p, p, TETE
    pou = analyse.analyser(*passation(regard, actives=("poursuite",)))[0]["poursuite"]
    assert pou["retard"] == pytest.approx(0.1, abs=0.006)
    assert pou["retard_brut"] == pytest.approx(0.1, abs=0.006)
    for e in pou["essais"]:
        assert e["erreur_compensee"] == pytest.approx(0.0, abs=2.0)
        assert e["gain"] == pytest.approx([1.0, 1.0], abs=0.02)
        assert e["erreur_moyenne"] > 10 * e["erreur_compensee"]
        assert e["perte"] == 0.0 and e["vitesse_moyenne"] > 0


def test_poursuite_sans_mesures():
    pou = analyse.analyser(*passation(lambda t, ph, e: (False, None, None, TETE), actives=("poursuite",)))[0]
    assert pou["poursuite"]["essais"][0]["perte"] == 1.0 and "retard" not in pou["poursuite"]


def regard_tete(px_par_degre, amp_yaw=15.0, amp_pitch=8.0):
    def regard(t, ph, e):
        if ph.nom != "tete":
            return regard_exact(t, ph, e)
        u = t - e.debut
        yaw, pitch = amp_yaw * math.sin(2 * math.pi * 0.2 * u), amp_pitch * math.sin(2 * math.pi * 0.13 * u + 1)
        c = np.array(e.position(t)) + np.array([px_par_degre * yaw, 0.0]) / [W, H]
        return True, tuple(c), tuple(c), (yaw, pitch, 0.0, 60.0)
    return regard


def test_tete_pente_connue():
    r, u = analyse.analyser(*passation(regard_tete(10.0), actives=("fixation", "tete"),
                                       largeur_cm=34.5, distance_cm=60.0))
    te = r["tete"]
    assert te["pente_yaw"] == pytest.approx(10.0, rel=1e-3)
    assert te["pente_pitch"] == pytest.approx(0.0, abs=1e-3)
    assert te["erreur_residuelle"] == pytest.approx(0.0, abs=1e-3)
    assert te["axes_fiables"] == ["yaw", "pitch"]
    assert te["rapport_pente"] == pytest.approx(10.0 / u.px_depuis_deg(1.0))
    assert te["guidee"] and te["amplitude_visee_yaw"] > te["amplitude_visee_pitch"] > 0
    assert te["erreur_reference"] == pytest.approx(0.0, abs=1e-6)       # fixations du centre exactes
    assert te["perte"] == 0.0


def test_tete_amplitude_trop_faible_non_notee():
    r, u = analyse.analyser(*passation(regard_tete(10.0, amp_yaw=3.0, amp_pitch=2.0), actives=("fixation", "tete"),
                                       largeur_cm=34.5, distance_cm=60.0))
    te = r["tete"]
    assert te["axes_fiables"] == [] and "rapport_pente" not in te
    crit = {c["critere"]: c for c in r["synthese"]["criteres"]}
    assert "trop faible pour conclure" in crit["Robustesse aux mouvements de tête"]["explication"]
    assert any("Mouvements de tête trop faibles" in li for li in r["synthese"]["limites"])


def test_tete_sans_phase_ni_mesures():
    assert analyse.analyser_tete(None, [], W, H, {}, Unites(W, H)) == {}
    r, _ = analyse.analyser(*passation(lambda t, ph, e: (False, None, None, TETE), actives=("tete",)))
    assert r["tete"]["perte"] == 1.0 and "erreur_moyenne" not in r["tete"]


# --- signal et latence --------------------------------------------------------------------------
def phase_unique(nom, duree, debut=0.0):
    return Phase(nom, nom, [], [Essai(nom, 0, duree, debut=debut)])


def test_signal_pertes_trous_et_frequence():
    pts = [(0.5, 0.5)] * 30 + [None] * 3 + [(0.5, 0.5)] * 30 + [None] * 9 + [(0.5, 0.5)] * 30
    d = donnees(pts)
    sig = analyse.analyser_signal(d, [phase_unique("fixation", len(pts) / FPS)])
    assert sig["perte_globale"] == pytest.approx(12 / len(pts))
    assert sig["perte_par_phase"] == {"fixation": pytest.approx(12 / len(pts))}
    assert sig["nb_trous"] == 2 and sig["trou_max"] == pytest.approx(9 / FPS)
    assert sig["frequence"] == pytest.approx(FPS) and sig["images_sautees"] == 0.0
    cl = sig["clignements"]
    assert cl["coupures"] == 2 and cl["pics"] == 0 and cl["pertes_longues"] == 0
    assert cl["par_minute"] == pytest.approx(2 / (len(pts) / FPS / 60))
    assert 0 < cl["part_images"] < 1


def test_signal_images_sautees():
    t = list(np.arange(0, 1, 1 / FPS)) + list(np.arange(1 + 2 / FPS, 2, 1 / FPS))   # une image manquante
    lignes = [sim.ligne(x, "fixation", 0, True, (0.5, 0.5), (0.5, 0.5), TETE) for x in t]
    sig = analyse.analyser_signal(analyse.Donnees(lignes, W, H), [phase_unique("fixation", 2.0)])
    assert sig["images_sautees"] == pytest.approx(1 / (len(t) - 1))


def test_signal_sans_mesures():
    sig = analyse.analyser_signal(analyse.Donnees([], W, H), [])
    assert math.isnan(sig["perte_globale"]) and "frequence" not in sig
    assert sig["nb_trous"] == 0 and math.isnan(sig["clignements"]["par_minute"])


def test_signal_trou_ne_traverse_pas_les_pauses():
    lignes = [sim.ligne(i / FPS, "fixation", 0, i < 25, (0.5, 0.5), (0.5, 0.5), TETE) for i in range(30)]
    lignes += [sim.ligne(30.0 + i / FPS, "poursuite", 0, True, (0.5, 0.5), (0.5, 0.5), TETE) for i in range(30)]
    sig = analyse.analyser_signal(analyse.Donnees(lignes, W, H),
                                  [phase_unique("fixation", 1.0), phase_unique("poursuite", 1.0, 30.0)])
    assert sig["trou_max"] < 1.0


def latence_donnees(n=30, doublons=False, affiche=True):
    t = np.arange(n) / FPS
    tc = t - 0.05
    if doublons:                                    # chaque image est vue deux fois
        tc = np.repeat(tc[::2], 2)[:n]
    return SimpleNamespace(valide=np.ones(n, bool), t_capture=tc, t_sortie=t,
                           t_affiche=t + 0.02 if affiche else np.full(n, np.nan))


def test_latence_mediane_et_images_comptees_une_fois():
    lat = analyse.analyser_latence(latence_donnees(), {"retard_filtre": 0.08}, {})
    assert lat["traitement"] == pytest.approx(0.05) and lat["pipeline"] == pytest.approx(0.07)
    assert lat["n"] == 30 and lat["filtre"] == pytest.approx(0.08)
    assert lat["totale"] == pytest.approx(0.15)
    assert lat["source_filtre"].startswith("sauts")
    assert analyse.analyser_latence(latence_donnees(doublons=True), {}, {})["n"] == 15


def test_latence_sans_affichage_ni_horodatage():
    lat = analyse.analyser_latence(latence_donnees(affiche=False), {"retard_filtre": 0.08}, {})
    assert "pipeline" not in lat and lat["totale"] == pytest.approx(0.05 + 0.08)
    peu = analyse.analyser_latence(latence_donnees(n=5), {}, {})
    assert peu == {}                                 # moins de 10 images : rien de mesuré


def test_latence_filtre_par_la_poursuite_et_borne_a_zero():
    lat = analyse.analyser_latence(latence_donnees(), {"retard_filtre": float("nan")},
                                   {"retard": 0.2, "retard_brut": 0.12})
    assert lat["filtre"] == pytest.approx(0.08) and lat["source_filtre"].startswith("poursuite")
    neg = analyse.analyser_latence(latence_donnees(), {"retard_filtre": -0.02}, {})
    assert neg["filtre"] == 0.0


# --- dérive -------------------------------------------------------------------------------------
def fix_derive(n=10, pente_x=30.0, cibles=None):
    """Résultats de fixations dont le biais x croît de pente_x px par minute."""
    essais = []
    for i in range(n):
        c = cibles[i % len(cibles)] if cibles else (0.2 + 0.06 * i, 0.3 + 0.04 * (i % 3))
        essais.append(dict(t_milieu=10.0 + 6.0 * i, biais=[pente_x * i / 10, 5.0], cible=list(c)))
    return {"essais": essais}


def test_derive_pente_retrouvee_et_significative():
    d = analyse.Donnees([], W, H)
    der = analyse.analyser_derive(d, fix_derive(), [], W, H)
    assert der["pente"] == pytest.approx([30.0, 0.0], abs=1e-6)
    assert der["significative"] and der["n"] == 10 and der["n_selection"] == 0
    assert der["duree_min"] == pytest.approx(0.9)
    assert der["deplacement"] == pytest.approx(27.0)
    assert der["fixations_seules"]["pente"] == pytest.approx([30.0, 0.0], abs=1e-6)


def test_derive_meme_cible_partout_et_trop_peu_de_points():
    d = analyse.Donnees([], W, H)
    der = analyse.analyser_derive(d, fix_derive(cibles=[CENTRE]), [], W, H)   # covariables colinéaires
    assert der["pente"][0] == pytest.approx(30.0)
    assert analyse.analyser_derive(d, fix_derive(n=5), [], W, H) == {}


def test_derive_absente_non_significative():
    rng = np.random.default_rng(0)
    fix = fix_derive(pente_x=0.0)
    for e in fix["essais"]:
        e["biais"] = list(rng.normal(0, 5, 2))
    der = analyse.analyser_derive(analyse.Donnees([], W, H), fix, [], W, H)
    assert all(lo <= p <= hi for p, (lo, hi) in zip(der["pente"], der["pente_ic95"]))


# --- sélection ----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def disp():
    return protocole.disposition(W, H, DISP)


def centre_case(disp, zone):
    rc = disp.cartes[zone] if isinstance(zone, int) else disp.bandes[zone]
    return rc.centerx / W, rc.centery / H


def derouler(sd, regard, duree=3.0, t0=0.0, valide=lambda t: True):
    """Fait tourner SelectionDirecte ; retourne la liste des (instant, zone) de clic et la dernière zone."""
    clics, zone = [], None
    for i in range(int(duree * FPS)):
        t = t0 + i / FPS
        zone, clic = sd.pas(t, valide(t), regard(t) if valide(t) else None)
        if clic:
            clics.append((t, zone))
    return clics, zone


def test_selection_directe_clic_apres_la_duree_de_fixation(disp):
    sd = analyse.SelectionDirecte(disp, 2.0, 0.5)
    clics, zone = derouler(sd, lambda t: centre_case(disp, 1))
    assert len(clics) == 1 and clics[0][1] == 1 and zone == 1
    assert clics[0][0] == pytest.approx(2.0, abs=1.5 / FPS)


def test_selection_directe_zone_morte_et_bandes(disp):
    sd = analyse.SelectionDirecte(disp, 2.0, 0.5)
    clics, zone = derouler(sd, lambda t: (0.5, 0.5))
    assert clics == [] and zone == "morte"
    sd = analyse.SelectionDirecte(disp, 1.0, 0.5)
    clics, _ = derouler(sd, lambda t: centre_case(disp, "gauche"), duree=3.5)
    assert [z for _, z in clics] == ["gauche"] * 3        # bandes : le clic se répète


def test_selection_directe_fixation_sur_le_regard_brut(disp):
    """Avec la médiane de fixation, le banc vise d'après le regard brut (comme main.Visee) : un regard
    filtré resté au centre (zone morte) n'empêche pas le clic sur la case où est le brut."""
    fix = dict(actif=True, methode="idt", vitesse=1.0, dispersion=0.05, duree_min=0.15)
    sd = analyse.SelectionDirecte(disp, 1.0, 0.5, fixation=fix)
    clics = []
    for i in range(int(2.0 * FPS)):
        t = i / FPS
        zone, clic = sd.pas(t, True, (0.5, 0.5), brut=centre_case(disp, 1))
        if clic:
            clics.append(zone)
    assert clics == [1]


def test_selection_directe_perte_du_regard(disp):
    sd = analyse.SelectionDirecte(disp, 2.0, 0.5)
    sd.amorcer(-0.1, centre_case(disp, 0))
    clics, zone = derouler(sd, lambda t: centre_case(disp, 0), valide=lambda t: t < 0.3)
    assert clics == [] and zone is None
    # regard perdu moins longtemps que le délai : la case reste visée
    sd = analyse.SelectionDirecte(disp, 2.0, 0.5)
    clics, _ = derouler(sd, lambda t: centre_case(disp, 0), valide=lambda t: not (1.0 <= t < 1.3))
    assert [z for _, z in clics] == [0]


def test_selection_directe_mode_safe(disp):
    safe = {"actif": True, "zone": 110, "delai": 0.3}
    sd = analyse.SelectionDirecte(disp, 0.5, 0.5, safe=safe)
    clics, zone = derouler(sd, lambda t: (1.5, 0.5), duree=1.0)   # regard hors de l'écran
    assert clics == [] and zone is None and sd.safe.actif
    sd = analyse.SelectionDirecte(disp, 0.5, 0.5, safe={"actif": False})
    assert sd.safe is None


def test_poids_recalibration_rampe_de_secours(monkeypatch, disp):
    from eyetracker import main
    rc = disp.cartes[0]
    centre = (rc.centerx, rc.centery)
    assert analyse.poids_recalibration(centre, rc) == main.poids_recalibration(centre, rc) == 1.0
    monkeypatch.delattr(main, "poids_recalibration")
    assert analyse.poids_recalibration(centre, rc) == 1.0
    a_mi_chemin = (rc.centerx + 0.7 * rc.w / 2, rc.centery)      # entre ÉCART_PLEIN (0,5) et ÉCART_MAX (0,9)
    assert analyse.poids_recalibration(a_mi_chemin, rc) == pytest.approx(0.5)
    assert analyse.poids_recalibration((rc.right, rc.centery), rc) == 0.0


def test_resume_selection_comptes_et_intervalles():
    res = ([dict(resultat="réussi", temps=2.2)] * 6 + [dict(resultat="erreur", temps=2.1)]
           + [dict(resultat="aucun", temps=float("nan"))] * 2 + [dict(resultat="indéterminé", temps=float("nan"))])
    s = analyse._resume_selection(res, 2.0)
    assert (s["n"], s["reussis"], s["erreurs"], s["aucun"], s["indetermines"]) == (9, 6, 1, 2, 1)
    assert s["taux"] == pytest.approx(6 / 9) and s["ic95"] == analyse.wilson(6, 9)
    assert s["temps_median"] == pytest.approx(2.2) and s["surcout"] == pytest.approx(0.2)
    vide = analyse._resume_selection([dict(resultat="indéterminé", temps=float("nan"))], 2.0)
    assert vide["n"] == 0 and math.isnan(vide["taux"]) and math.isnan(vide["temps_median"])


def test_params_selection_de_la_session():
    assert analyse.params_selection({}) == (None, None)
    assert analyse.params_selection({"selection": {"grace": 0.2}, "safe": {"actif": True}}) == (0.2, {"actif": True})


@pytest.fixture(scope="module")
def selection_parfaite():
    return analyse.analyser(*passation(actives=("fixation", "selection")))


def test_selection_parfaite_rejouee(selection_parfaite):
    r, _ = selection_parfaite
    sel = r["selection"]
    assert (sel["n"], sel["reussis"], sel["erreurs"], sel["aucun"]) == (20, 20, 0, 0)
    assert sel["temps_median"] == pytest.approx(2.0, abs=1.5 / FPS)
    assert sel["part_dans_case"] == pytest.approx(1.0)
    assert set(sel["variantes"]) == {"sans", "recentrage", "recalibration", "fixation"}
    assert sel["variantes"]["recalibration"]["decalage_final"] == pytest.approx([0.0, 0.0], abs=1e-6)
    assert sel["grace_source"] == "défaut du Selecteur" and sel["safe"] is False
    assert all(e["resultat_recalibration"] == "réussi" for e in sel["essais"])
    assert r["derive"]["n_selection"] == 20


def test_selection_mauvaise_case_et_essai_interrompu(disp):
    """Essai 0 : le regard est sur une autre case (mauvais clic) ; essai 1 : arrêté avant tout clic."""
    session, _ = passation(actives=())
    zones = [e["zone"] for e in session["phases"][2]["essais"]]
    i_case = next(i for i, z in enumerate(zones) if isinstance(z, int) and i > 1)
    autre = (zones[i_case] + 1) % 4

    def regard(t, ph, e):
        if ph.nom == "selection" and e.index == i_case:
            c = centre_case(disp, autre)
            return True, c, c, TETE
        if ph.nom == "selection" and e.index == 1:
            return True, (0.5, 0.5), (0.5, 0.5), TETE       # zone morte
        return regard_exact(t, ph, e)
    r, _ = analyse.analyser(*passation(regard, actives=("fixation", "selection"), arrets={("selection", 1): 1.0}))
    sel = r["selection"]
    assert sel["essais"][i_case]["resultat"] == "erreur" and sel["essais"][i_case]["zone_declenchee"] == autre
    assert sel["essais"][1]["resultat"] == "indéterminé"
    assert (sel["n"], sel["erreurs"], sel["indetermines"]) == (19, 1, 1)
    crit = {c["critere"].split(" (")[0]: c for c in r["synthese"]["criteres"]}
    assert crit["Clics : mauvaise case"]["niveau"] == 3
    assert "indéterminé" in crit["Clics : omissions"]["explication"]


# --- analyse complète : cas limites -------------------------------------------------------------
def test_analyse_sans_aucune_mesure():
    session, _ = passation(actives=())
    r, u = analyse.analyser(session, [])
    s = r["synthese"]
    assert s["niveau_global"] is None and s["verdict"] == "Mesures insuffisantes."
    assert all(c["niveau"] is None for c in s["criteres"])          # rien n'est noté
    assert "selection" not in r and "grilles" not in r
    json.dumps(analyse.sans_prives(r), allow_nan=False)


def test_analyse_regard_toujours_perdu():
    session, lignes = passation(lambda t, ph, e: (False, None, None, TETE), actives=("fixation", "selection"))
    r, _ = analyse.analyser(session, lignes)
    assert r["signal"]["perte_globale"] == 1.0
    assert r["fixation"]["n_exploitables"] == 0 and r["echelons"]["n"] == 0
    assert r["selection"]["aucun"] == r["selection"]["n"] == 20
    crit = {c["critere"].split(" (")[0]: c for c in r["synthese"]["criteres"]}
    assert crit["Perte de données"]["niveau"] == 3
    assert any("Perte de données élevée" in li for li in r["synthese"]["limites"])


def test_distance_estimee_par_le_tracker():
    session, lignes = passation(largeur_cm=34.5)
    r, u = analyse.analyser(session, lignes)
    assert u.distance_cm == pytest.approx(60.0) and u.angulaire
    assert r["unites"]["source_distance"].startswith("estimée")
    assert any("Distance œil–écran estimée" in li for li in r["synthese"]["limites"])
    session["distance_cm"] = 50.0
    r, u = analyse.analyser(session, lignes)
    assert u.distance_cm == 50.0 and r["unites"]["source_distance"] == "option --distance-cm"


# --- synthèse -----------------------------------------------------------------------------------
def test_synthese_vide_et_limites():
    s = analyse.synthese({"interrompu": True}, Unites(W, H))
    assert s["criteres"] == [] and s["niveau_global"] is None
    lim = " ".join(s["limites"])
    for morceau in ("ancienne passation", "Latence non mesurée", "interrompue", "Taille physique de l'écran inconnue"):
        assert morceau in lim


def test_synthese_critere_critique_determine_le_verdict():
    """Perte de données insuffisante (non critique) mais exactitude excellente : verdict excellent."""
    u = Unites(W, H)
    r = dict(graine=1, fixation=dict(exactitude_moyenne=0.01 * u.diag, exactitude_mediane=0.01 * u.diag,
                                     exactitude_ic95=(10, 30)),
             signal=dict(perte_globale=0.5, frequence=30, trou_max=0.2), latence={"pipeline": 0.05})
    s = analyse.synthese(r, u)
    niv = {c["critere"].split(" (")[0]: c["niveau"] for c in s["criteres"]}
    assert niv == {"Exactitude": 0, "Perte de données": 3}
    assert s["niveau_global"] == 0 and s["verdict"].startswith("Confiance élevée")
    # sans taille physique : seuils en % de la diagonale
    r["fixation"]["exactitude_moyenne"] = 0.05 * u.diag
    assert analyse.synthese(r, u)["niveau_global"] == 2


def test_synthese_sans_critique_prend_le_pire():
    r = dict(graine=1, signal=dict(perte_globale=0.1), latence={"traitement": 0.05})
    s = analyse.synthese(r, Unites(W, H))
    assert s["niveau_global"] == 2 and s["verdict"].startswith("Confiance limitée")


def test_synthese_clics_peu_nombreux_et_tous_reussis():
    sel = dict(n=10, reussis=10, erreurs=0, aucun=0, indetermines=0, taux=1.0, ic95=analyse.wilson(10, 10),
               taux_erreurs=0.0, ic95_erreurs=analyse.wilson(0, 10), taux_aucun=0.0, ic95_aucun=analyse.wilson(0, 10),
               temps_median=2.3, duree_clic=2.0)
    s = analyse.synthese(dict(graine=1, selection=sel, latence={"pipeline": 0.05}), Unites(W, H))
    assert s["niveau_global"] == 0
    assert any("Seulement 10 essais" in li for li in s["limites"])
    assert any("Tous les clics simulés ont réussi" in c for c in s["conclusions"])


def test_synthese_tete_sans_unites_physiques():
    te = dict(erreur_moyenne=40.0, rapport=2.0, amplitude_yaw=20.0, amplitude_pitch=12.0, axes_fiables=["yaw", "pitch"],
              guidee=False)
    s = analyse.synthese(dict(graine=1, tete=te, latence={"pipeline": 0.05}), Unites(W, H))
    (c,) = s["criteres"]
    assert c["critere"] == "Robustesse aux mouvements de tête" and c["niveau"] == 2
    assert "pas de pente en px/°" in c["explication"] and "trop faible" not in c["explication"]
    assert any("non guidée" in li for li in s["limites"])


def test_synthese_reactivite_estimee_en_poursuite():
    s = analyse.synthese(dict(graine=1, poursuite={"retard": 0.25}, latence={"filtre": 0.05}), Unites(W, H))
    (c,) = s["criteres"]
    assert c["critere"] == "Réactivité (estimée en poursuite)" and c["niveau"] == 2
    assert "dont filtre ≈ 50 ms" in c["explication"]


# --- passation partielle (option --etapes) --------------------------------------------------------
def _session_partielle(etapes):
    W, H = 1920, 1080
    disp = {"grille": [2, 2], "largeur_bandes": 12, "zone_morte": {"largeur": 30, "hauteur": 40,
                                                                   "aplatissement_haut": 0}}
    ph = protocole.selectionner(protocole.construire(W, H, disp, 2.0, graine=1), etapes)
    lignes = sim.simuler(ph, sim.ModeleSimule(graine=1))
    return protocole.nouvelle_session(ph, W, H, disp, 2.0, 0.5, "simulation", largeur_cm=34.5, graine=1,
                                      etapes=etapes), lignes


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_passation_partielle_signalee_dans_les_limites():
    pytest.importorskip("mediapipe")
    session, lignes = _session_partielle(["poursuite"])
    r, _ = analyse.analyser(session, lignes)
    limites = " ".join(r["synthese"]["limites"])
    assert "Passation partielle" in limites and "poursuite" in limites
    assert r["etapes"] == ["poursuite"]
    for c in r["synthese"]["criteres"]:                        # sans fixations : pas de « nan ms » affiché
        assert "nan" not in c["explication"]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_passation_complete_sans_limite_partielle():
    pytest.importorskip("mediapipe")
    session, lignes = _session_partielle(None)
    r, _ = analyse.analyser(session, lignes)
    assert not any("partielle" in li for li in r["synthese"]["limites"])


# --- diagnostics (ap, fl, lum) et corrélations du biais vertical ----------------------------------------
def passation_derivante():
    """Fixations dont le biais vertical croît avec le temps ; ap baisse, fl monte, lum est constante."""
    def regard(t, ph, e):
        p = np.array(e.position(t)) + np.array([0.0, -0.002 * e.index])
        return True, p, p, TETE
    phases = protocole.construire(W, H, DISP, 2.0, graine=1)
    lignes, t = [], 10.0
    for e in phases[0].essais:
        e.debut = t
        while t < e.debut + e.duree:
            _, g, r, tete = regard(t, phases[0], e)
            diag = dict(ap=0.4 - 0.01 * e.index, fl=0.5 + 0.02 * e.index, bv=0.0, lum=100.0 + (e.index % 2))
            lignes.append(sim.ligne(t, "fixation", e.index, True, g, r, tete, t_capture=t - 0.05, t_sortie=t,
                                    t_affiche=t + 0.01, diag=diag))
            t += 1 / FPS
        e.fin = t + 2.0
        t = e.fin
    return protocole.nouvelle_session(phases, W, H, DISP, 2.0, 0.5, "synthétique", graine=1), lignes


def test_correlations_biais_y_avec_diagnostics():
    r, _ = analyse.analyser(*passation_derivante())
    cor = r["fixation"]["correlations_biais_y"]
    assert set(cor) == {"temps", "ap", "fl", "lum"}
    assert cor["temps"]["r"] == pytest.approx(-1.0, abs=1e-3)          # biais y de plus en plus négatif
    assert cor["ap"]["r"] == pytest.approx(1.0, abs=1e-3) and cor["fl"]["r"] == pytest.approx(-1.0, abs=1e-3)
    assert abs(cor["lum"]["r"]) < 0.5 and cor["ap"]["n"] == r["fixation"]["n_exploitables"]
    fix = next(f for f in r["fixation"]["essais"] if f["index"] == 3)
    assert fix["ap"] == pytest.approx(0.37) and fix["fl"] == pytest.approx(0.56)


def test_correlations_absentes_sans_diagnostics():
    r, _ = analyse.analyser(*passation())
    assert "correlations_biais_y" not in r["fixation"]
    assert all("ap" not in f for f in r["fixation"]["essais"])


def test_csv_diagnostics_aller_retour_et_anciens_csv(tmp_path):
    session, lignes = passation_derivante()
    analyse.enregistrer(tmp_path / "neuf", session, lignes[:20])
    texte = (tmp_path / "neuf" / "mesures.csv").read_text().splitlines()
    assert texte[0].endswith("ap,fl,bv,lum,theta,phi,paupiere_g,paupiere_d,ox,oy,roll")
    assert texte[1].endswith(",,,,") or ",,," in texte[1]             # theta, phi, paupières vides
    _, relues = analyse.charger(tmp_path / "neuf")
    assert relues[0]["ap"] == pytest.approx(0.4) and math.isnan(relues[0]["theta"])
    # ancien fichier sans ces colonnes : relu et ré-analysé
    ancien = tmp_path / "ancien"
    session2, lignes2 = passation()
    analyse.enregistrer(ancien, session2, lignes2)
    en_tete = (ancien / "mesures.csv").read_text().splitlines()
    colonnes = en_tete[0].split(",")[:14]
    with open(ancien / "mesures.csv", "w") as f:
        f.write(",".join(colonnes) + "\n")
        f.writelines(",".join(li.split(",")[:14]) + "\n" for li in en_tete[1:])
    s, l = analyse.charger(ancien)
    r, _ = analyse.analyser(s, l)
    assert r["fixation"]["n_exploitables"] == 15 and "correlations_biais_y" not in r["fixation"]


# --- rejeu avec une autre disposition (--disposition) -------------------------------------------------------
def test_lire_disposition():
    assert analyse.lire_disposition("grille=2x2,zone_morte=30x20") == {"grille": [2, 2], "zone_morte": (30.0, 20.0)}
    assert analyse.lire_disposition("Grille=1x3, bandes=10") == {"grille": [1, 3], "bandes": 10.0}
    for mauvais in ("", "grille", "grille=2", "grille=0x2", "zone_morte=30x120", "couleur=bleu", "bandes=60"):
        with pytest.raises(ValueError):
            analyse.lire_disposition(mauvais)


def test_disposition_variante_ne_modifie_pas_la_session():
    session, _ = passation(actives=())
    v = analyse.disposition_variante(session["disposition"], {"grille": [1, 2], "zone_morte": (10.0, 5.0)})
    assert v["grille"] == [1, 2] and v["zone_morte"]["largeur"] == 10.0 and v["zone_morte"]["hauteur"] == 5.0
    assert session["disposition"]["grille"] == [2, 2] and session["disposition"]["zone_morte"]["largeur"] == 30


def test_rejeu_autre_disposition_regard_parfait():
    session, lignes = passation(actives=("fixation", "selection"))
    r, _ = analyse.analyser(session, lignes, disposition="grille=2x2,zone_morte=30x20")
    v = r["selection"]["variantes"]["disposition"]
    assert v["parametres"]["zone_morte"]["hauteur"] == 20.0 and "zone morte 30x20" in v["libelle"]
    assert v["ignores"] == 0 and v["n"] == 20 and v["reussis"] == 20 and v["erreurs"] == 0
    r2, _ = analyse.analyser(session, lignes, disposition="grille=1x2")      # cibles : centres des cases 2x2
    v2 = r2["selection"]["variantes"]["disposition"]
    assert v2["ignores"] + v2["n"] + v2["indetermines"] == 20
    assert v2["erreurs"] == 0
    assert "disposition" not in analyse.analyser(session, lignes)[0]["selection"]["variantes"]


def test_rejeu_autre_disposition_zone_morte_plus_grande_ignore_des_essais():
    session, lignes = passation(actives=("fixation", "selection"))
    r, _ = analyse.analyser(session, lignes, disposition={"zone_morte": (100.0, 100.0)})
    v = r["selection"]["variantes"]["disposition"]
    assert v["ignores"] > 0 and v["n"] + v["indetermines"] < 20 and v["erreurs"] == 0
