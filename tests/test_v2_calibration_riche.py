"""Calibration riche du tracker v2 (CalibrationRiche) : cibles fixes, poursuite, tête guidée par un cercle
« nez », cibles de contrôle, le tout en moins de 60 s.

Sans caméra : un utilisateur virtuel (banc/simulation_v2.py) produit des landmarks à partir d'une tête 3D
synthétique, avec un regard qui suit la cible avec retard, des saccades de rattrapage et des clignements ;
le tracker complet est aussi parcouru par step() avec la scène des tests de géométrie. Graines fixes."""
import contextlib
import io
import math
import random

import numpy as np
import pytest

pytest.importorskip("mediapipe")
from eyetracker import utils_v2 as v2  # noqa: E402
from eyetracker.banc import simulation_v2 as sim  # noqa: E402
# fixtures et outils partagés avec les tests de géométrie et de dérive
from test_v2_derive import rendu  # noqa: E402,F401
from test_v2_geometrie import horloge, scene, tete, vider_commandes  # noqa: E402,F401


# --- trajectoire et retard ---------------------------------------------------------------------------
def test_poursuite_part_du_centre_et_couvre_l_ecran():
    assert v2.position_poursuite(-1.0) == (0.5, 0.5) and v2.position_poursuite(0.0) == (0.5, 0.5)
    ts = np.arange(0.0, v2.RICHE_POURSUITE_S, 0.01)
    pos = np.array([v2.position_poursuite(t) for t in ts])
    vitesse = np.linalg.norm(np.diff(pos, axis=0), axis=1) / 0.01
    assert vitesse[:20].max() < 0.1                     # départ progressif : l'œil accroche la cible
    assert vitesse.max() < 0.45                         # lente : moins de 0,45 fenêtre par seconde
    assert pos[:, 0].min() < 0.12 and pos[:, 0].max() > 0.88   # tout l'écran en largeur
    assert pos[:, 1].min() < 0.15 and pos[:, 1].max() > 0.85   # et en hauteur
    assert np.allclose(v2.position_poursuite(v2.RICHE_POURSUITE_S), (0.5, 0.5), atol=0.03)   # retour au centre


def angles_vus(t_mouv, retard, rng, bruit=0.002):
    """Angles œil/tête (rad) d'un œil qui suit la cible avec `retard` s (relation non linéaire connue)."""
    pos = np.array([v2.position_poursuite(t - retard) for t in t_mouv])
    th = 0.6 * (pos[:, 0] - 0.5) + 0.05 * (pos[:, 0] - 0.5) ** 2
    ph = 0.35 * (pos[:, 1] - 0.5) + 0.03 * (pos[:, 0] - 0.5) * (pos[:, 1] - 0.5)
    return np.column_stack([th, ph]) + rng.normal(0, bruit, (len(t_mouv), 2))


@pytest.mark.parametrize("retard", [0.0, 0.12, 0.25, 0.4])
def test_estimer_retard_retrouve_le_retard(retard):
    rng = np.random.default_rng(1)
    t = np.arange(0.0, v2.RICHE_POURSUITE_S, 1 / 30)
    tau, garde, err = v2.estimer_retard(angles_vus(t, retard, rng), t)
    assert tau == pytest.approx(retard, abs=0.02)
    assert err < 0.01
    assert not garde[t - tau < v2.RICHE_POURSUITE_EXCLUSION_S].any()   # amorce de la poursuite jetée
    assert garde.mean() > 0.85


def test_estimer_retard_ecarte_les_saccades_et_marche_a_7_images_par_seconde():
    rng = np.random.default_rng(2)
    t = np.arange(0.0, v2.RICHE_POURSUITE_S, 1 / 7.5)
    ang = angles_vus(t, 0.2, rng)
    sauts = np.arange(10, len(t), 12)
    ang[sauts, 0] += 0.08                               # saccades de rattrapage / clignements partiels
    tau, garde, _ = v2.estimer_retard(ang, t)
    assert tau == pytest.approx(0.2, abs=0.03)
    assert not garde[sauts].any()


def test_estimer_retard_sans_donnees():
    t = np.arange(0.0, 0.8, 1 / 30)
    tau, garde, err = v2.estimer_retard(np.zeros((len(t), 2)), t)
    assert tau == 0.0 and not garde.any() and math.isinf(err)


# --- déroulé ------------------------------------------------------------------------------------------
def test_duree_nominale_sous_une_minute_et_etapes():
    cal = v2.CalibrationRiche()
    assert cal.duree_nominale() < 50.0          # reste < 60 s avec l'ajustement et quelques reprises
    types = [e["type"] for e in cal.etapes]
    assert types == ["fix"] * 5 + ["pour"] + ["head"] * 2 + ["val"] * 4
    assert cal.plisse == {2, 4} and 0 not in cal.plisse
    assert v2.CalibrationRiche(plisser=0).plisse == set()
    assert v2.CalibrationRiche(plisser=1).plisse == {2}


def test_consignes_etat_et_cercle_nez():
    cal = v2.CalibrationRiche()
    vus = []
    t = 0.0
    while not cal.done:
        cible, frac, collecte, idx, total, consigne, extra = cal.etat(t)
        vus.append((cal.kind, cal.consigne(t), extra.get("nez"), extra.get("jauges"), extra.get("titre"), cible, idx))
        assert 0.0 <= frac <= 1.0 and consigne == () and total == 8
        cal.update(t, (np.zeros((478, 3)), 0.0, 0.3))
        t += 0.05
    assert t < 50.0
    textes = {c for _, c, *_ in vus}
    assert {"Fixe le point, tête immobile", "Fixe le point, tête immobile, et plisse légèrement les yeux",
            "Suis le point des yeux, tête immobile", "Garde les yeux sur le point et suis le cercle avec le nez",
            "Regarde le point"} == textes
    tete = [v for v in vus if v[0] == "head"]
    assert all(v[2] is not None and len(v[3]) == 2 for v in tete)            # cercle et deux jauges (pas de distance)
    nez = np.array([v[2] for v in tete])
    assert np.ptp(nez[:, 0]) > 0.35 and np.ptp(nez[:, 1]) > 0.45             # le cercle tourne autour de la cible
    assert all(v[2] is None for v in vus if v[0] != "head")
    assert any(v[4] and v[4].startswith("Contrôle 4/4") for v in vus)
    poursuite = np.array([v[5] for v in vus if v[0] == "pour"])
    assert np.ptp(poursuite[:, 0]) > 0.7                                      # la cible bouge
    assert max(v[6] for v in vus) == 8


def test_cible_rattee_une_seule_reprise_puis_ignoree():
    cal = v2.CalibrationRiche()
    t = 0.0
    while cal.idx == 0:                 # aucune image exploitable sur la première cible
        cal.update(t, None)
        t += 0.05
    assert cal.skipped == 1 and cal.idx == 1
    assert t == pytest.approx(2 * (v2.RICHE_FIX_SETTLE_S + v2.RICHE_FIX_COLLECT_S) + v2.RICHE_LEAD_S, abs=0.2)


def test_trop_peu_de_donnees_pas_de_modele(tete):
    cal = v2.CalibrationRiche()
    t = 0.0
    while not cal.done:
        cal.update(t, None)
        t += 0.05
    assert cal.fit(v2.Camera(640, 480)) is None


# --- ajustement avec un utilisateur virtuel ---------------------------------------------------------
@pytest.fixture(scope="module")
def passe():
    """Calibration riche passée par un utilisateur virtuel sans dérive, à 30 images/s."""
    user = sim.UtilisateurVirtuel(graine=3, derive=False)
    cal = v2.CalibrationRiche()
    with contextlib.redirect_stdout(io.StringIO()):
        fin = sim.passer_calibration(cal, user)
        res = cal.fit(user.cam)
    return user, cal, fin, res


def test_ajustement_complet(passe):
    user, cal, fin, res = passe
    assert res is not None and fin < 50.0 and cal.skipped == 0
    head, model, train, annonce, head_err, bouge = res
    w, h = sim.ECRAN_PX
    k = sim.px_par_degre(user.p["distance"])
    assert np.hypot(*(annonce * [w, h])) < 0.8 * k                 # erreur annoncée (cibles de contrôle) < 0,8°
    assert cal.validation is not None and len(cal.validation["biais_cibles"]) == 4
    assert np.allclose(annonce, np.abs([b for _, b in cal.validation["biais_cibles"]]).mean(axis=0))
    assert 0.05 < cal.retard < 0.4 and bouge["retard"] == cal.retard
    assert v2.defauts_mouvement(bouge["fix"], bouge["head"], distance=False) == []
    assert bouge["head"][0] > v2.CAL_HEAD_MIN_SD_DEG and bouge["head"][1] > v2.CAL_HEAD_MIN_SD_DEG
    # usage (phase « fixation » du banc) : l'erreur annoncée prédit l'erreur réelle à 0,5° près
    with contextlib.redirect_stdout(io.StringIO()):
        usage = sim.evaluer_usage(head, model, user, fin + 5.0)
    assert usage["fixation"] < 1.0 * k
    assert abs(usage["fixation"] - np.hypot(*(annonce * [w, h]))) < 0.5 * k


def test_echantillons_exportes(passe):
    _, cal, _, _ = passe
    ech = cal.echantillons
    assert set(ech["type"]) == {"fix", "pour", "head", "val"}
    n = len(ech["type"])
    assert ech["t"].shape == (n,) and ech["cible"].shape == (n, 2) and np.isfinite(ech["cible"]).all()
    assert float(ech["retard"]) == pytest.approx(cal.retard)
    pour = ech["type"] == "pour"
    attendu = np.array([v2.position_poursuite(t - cal.retard) for t in ech["t"][pour]])
    assert np.allclose(ech["cible"][pour], attendu)               # cible décalée du retard estimé
    np.savez_compressed(io.BytesIO(), **ech)


def test_poursuite_apporte_de_l_information(passe):
    """Sans la poursuite (poids nul), les cibles de contrôle, au milieu de l'écran, sont moins bien prédites."""
    user, cal, _, res = passe
    avec = np.hypot(*res[3])
    ancien = v2.RICHE_POURSUITE_POIDS
    v2.RICHE_POURSUITE_POIDS = 1e-6
    try:
        sans = np.hypot(*cal.fit(user.cam)[3])
    finally:
        v2.RICHE_POURSUITE_POIDS = ancien
        cal.fit(user.cam)
    assert avec < sans


# --- tracker complet (scène synthétique) -------------------------------------------------------------
def calibrer_riche(scene, **kw):
    """Calibration riche par step(). Retourne (tracker, durée simulée, consignes vues, extras vus)."""
    t = scene.nouveau(protocole="riche", **kw)
    t.taille_ecran = (1920, 1080)
    t.start_calibration()
    debut = scene_horloge[0].t
    hints, extras = set(), []
    for _ in range(3000):
        scene.avancer(t)
        if not t.calibrating:
            break
        hints.add(t.calibration_hint)
        assert t.ctrl is None                       # pas de contrôle de dérive séparé
        etat = t.calibration_state()
        extras.append((t.cal.kind if t.cal else None, etat[-1]))
    assert not t.calibrating
    return t, scene_horloge[0].t - debut, hints, extras


scene_tete, scene_horloge = [], []


@pytest.fixture
def scene_riche(scene, tete, horloge):
    scene_tete[:] = [tete]
    scene_horloge[:] = [horloge]
    return scene


def test_tracker_calibration_riche_par_step(scene_riche, tmp_path):
    t, duree, hints, extras = calibrer_riche(scene_riche, calibration_file=tmp_path / "c.npz")
    assert duree < 55.0
    assert t.calibrated and not t.calibration_a_refaire, t.message_calibration
    assert "erreur controle" in t.status and "retard poursuite" in t.status and "ATTENTION" not in t.status
    assert t.controle_calibration is not None and not t.controle_calibration["depasse"]
    assert {"Suis le point des yeux, tête immobile", "Garde les yeux sur le point et suis le cercle avec le nez",
            "Regarde le point", "Fixe le point, tête immobile"} <= hints
    assert any(k == "head" and e.get("nez") is not None for k, e in extras)
    assert np.all(t.erreur_calibration < 0.01)
    ech = t.echantillons_calibration()
    assert "retard" in ech and set(ech["type"]) == {"fix", "pour", "head", "val"}
    # le fichier a le même format que l'ancienne calibration : rechargé tel quel
    t2 = scene_riche.nouveau()
    t2.load_calibration(tmp_path / "c.npz")
    assert t2.calibrated


def test_tracker_cibles_de_controle_decalees(faux_tracker, passe):
    """Cibles de contrôle prédites trop bas : calibration gardée et sauvegardée, mais à refaire."""
    import copy
    user, cal, _, res = passe
    faux = copy.copy(cal)
    faux.validation = dict(cal.validation, biais=(0.01, 0.12))
    faux.fit = lambda cam: res
    t = faux_tracker("v2")
    t.cam, t.taille_ecran, t.cal = user.cam, (1920, 1080), faux
    with contextlib.redirect_stdout(io.StringIO()):
        t._finish_calibration()
    assert t.calibrated and t.calibration_a_refaire and t.ctrl is None and t.cal is None
    c = t.controle_calibration
    assert c["depasse"] and c["biais_px"] == pytest.approx([19.2, 129.6]) and c["en_pixels"]
    assert "points de contrôle sont décalés" in t.message_calibration and "130 px vers le bas" in t.message_calibration
    assert "controle:" in t.status and "ATTENTION" in t.status
    t.close()


def test_protocole_grille_et_protocole_inconnu(faux_tracker):
    t = faux_tracker("v2", protocole="grille")
    t.start_calibration()
    vider_commandes(t)
    assert type(t.cal) is v2.Calibration3D
    t.protocole = "riche"                    # réglage à chaud : pris à la calibration suivante
    t.start_calibration()
    vider_commandes(t)
    assert isinstance(t.cal, v2.CalibrationRiche)
    t.close()
    with pytest.raises(ValueError, match="protocole"):
        faux_tracker("v2", protocole="autre")


def test_defauts_mouvement_sans_distance():
    tete = (3.0, 3.0, 0.1)
    assert any("avant-arrière" in d for d in v2.defauts_mouvement(None, tete))
    assert v2.defauts_mouvement(None, tete, distance=False) == []
    assert "haut-bas" in v2.defauts_mouvement(None, (3.0, 1.0, 0.1), distance=False)[0]


def test_dessiner_calibration_cercle_nez(rendu):
    rendu.dessiner_calibration(((0.3, 0.4), 0.5, True, 7, 8, (),
                                {"nez": (0.45, 0.2), "jauges": [("gauche-droite", 3.0, 2.0, "°"),
                                                                ("haut-bas", 1.0, 2.0, "°")]}))
    rendu.dessiner_calibration(((0.6, 0.5), 0.5, True, 6, 8, (), {"titre": "Calibration — suis le point"}))
    assert rendu.tout


# --- réglage ----------------------------------------------------------------------------------------
def test_reglage_calibration_protocole():
    from eyetracker import config
    av = config.valider({}, "config.yaml").avance
    assert av.calibration_protocole == "riche"
    assert config.valider({"avance": {"calibration_protocole": "grille"}}, "config.yaml").avance.calibration_protocole \
        == "grille"
    with pytest.raises(config.ErreurConfig, match="calibration_protocole"):
        config.valider({"avance": {"calibration_protocole": "autre"}}, "config.yaml")


def test_creer_tracker_et_reglage_a_chaud(monkeypatch):
    from types import SimpleNamespace

    from eyetracker import config, main, utils_v2
    recu = {}

    class Faux:
        def __init__(self, **kw):
            recu.update(kw)
            self.protocole = kw["protocole"]
    monkeypatch.setattr(utils_v2, "GazeTracker", Faux)
    av = config.valider({"avance": {"calibration_protocole": "grille"}}, "config.yaml").avance
    t = main.creer_tracker(av, True)
    assert recu["protocole"] == "grille"
    main.appliquer_au_tracker(t, config.valider({}, "config.yaml").avance)
    assert t.protocole == "riche"
    main.appliquer_au_tracker(SimpleNamespace(), av)      # tracker sans protocole (v1, souris) : rien à faire


def test_simulation_v2_resume_et_main(capsys):
    """Le module de comparaison tourne (un utilisateur, protocole riche seulement) et affiche son tableau."""
    random.seed(0)
    with contextlib.redirect_stdout(io.StringIO()):
        res = sim.comparer(1, fps=10.0, protocoles=("riche",), graine0=5)
    r = res["riche"][0]
    assert not r["echec"] and r["duree"] < 55.0 and r["retard_estime"] is not None
    lignes = sim.resume(res)
    assert lignes[1].startswith("riche")
