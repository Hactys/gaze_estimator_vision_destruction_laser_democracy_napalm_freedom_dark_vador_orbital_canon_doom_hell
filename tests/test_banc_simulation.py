"""Banc de mesure, tracker simulé : format des lignes, déroulé d'une passation simulée (instants des essais,
horodatage, pauses), reproductibilité, clignements, et TrackerSimule (interface de GazeTracker)."""
import math

import numpy as np
import pytest

pytest.importorskip("pygame")
from eyetracker.banc import protocole, simulation  # noqa: E402

W, H = 1920, 1080
DISP = {"grille": [2, 2], "largeur_bandes": 12, "zone_morte": {"largeur": 30, "hauteur": 40, "aplatissement_haut": 0}}
SANS_DEFAUT = dict(biais=(0, 0), gain=(0, 0), courbure=0, bruit=(0.0005, 0.0005), bruit_lent=0,
                   taux_clignement=0, erreur_tete=0)


@pytest.fixture(scope="module")
def mp():
    pytest.importorskip("mediapipe")      # le modèle simulé utilise le filtre One Euro de utils


def phases(graine=1):
    return protocole.construire(W, H, DISP, 2.0, graine=graine)


# --- ligne() (sans MediaPipe) -------------------------------------------------------------------
def test_ligne_valide():
    li = simulation.ligne(1.0, "fixation", 3, True, (0.1, 0.2), np.array([0.3, 0.4]), (5.0, -2.0, 0.0, 61.0),
                          t_capture=0.95, t_sortie=1.0, t_affiche=1.01)
    assert li == dict(t=1.0, phase="fixation", essai=3, valide=1, gx=0.1, gy=0.2, rx=0.3, ry=0.4, yaw=5.0,
                      pitch=-2.0, dist=61.0, t_capture=0.95, t_sortie=1.0, t_affiche=1.01,
                      **{k: pytest.approx(math.nan, nan_ok=True) for k in simulation.DIAG_CLES},
                      paupiere_g=pytest.approx(math.nan, nan_ok=True), paupiere_d=pytest.approx(math.nan, nan_ok=True))
    assert all(type(v) in (float, int, str) for v in li.values())       # pas de types numpy dans le CSV


def test_ligne_invalide_ou_incomplete():
    li = simulation.ligne(1.0, "selection", 0, False, (0.1, 0.2), (0.3, 0.4), None)
    assert li["valide"] == 0
    assert all(math.isnan(li[k]) for k in ("gx", "gy", "rx", "ry", "yaw", "pitch", "dist", "t_capture",
                                           "t_sortie", "t_affiche"))
    sans_brut = simulation.ligne(1.0, "fixation", 0, True, (0.1, 0.2), None, (1.0, 2.0, 0.0, None))
    assert sans_brut["gx"] == 0.1 and math.isnan(sans_brut["rx"]) and math.isnan(sans_brut["dist"])


# --- passation simulée --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def passation_simulee(mp):
    ph = phases()
    modele = simulation.ModeleSimule(graine=4, **dict(SANS_DEFAUT, latence=0.08, latence_affichage=0.015))
    return ph, modele, simulation.simuler(ph, modele, pause=2.0)


def test_simuler_renseigne_debut_et_fin_dans_l_ordre(passation_simulee):
    ph, _, lignes = passation_simulee
    essais = [e for p in ph for e in p.essais]
    assert all(e.debut is not None and e.fin is not None for e in essais)
    assert all(e.fin >= e.debut + e.duree for e in essais)
    assert all(b.debut >= a.fin for a, b in zip(essais, essais[1:]))
    for a, b in zip(ph, ph[1:]):                     # pause entre deux phases, sans mesure
        assert b.essais[0].debut - a.essais[-1].fin >= 2.0 - 1e-9
    t = [li["t"] for li in lignes]
    assert t == sorted(t) and t[0] >= 10.0 + 2.0


def test_simuler_chaque_ligne_dans_son_essai(passation_simulee):
    ph, _, lignes = passation_simulee
    par_cle = {(p.nom, e.index): e for p in ph for e in p.essais}
    assert [li["phase"] for li in lignes][0] == "fixation"
    assert {li["phase"] for li in lignes} == {p.nom for p in ph}
    for li in lignes:
        e = par_cle[(li["phase"], li["essai"])]
        assert e.debut <= li["t"] < e.debut + e.duree
    # fréquence : 30 images/s à ±10 %
    dt = np.diff([li["t"] for li in lignes if li["phase"] == "fixation" and li["essai"] == 0])
    assert 0.9 / 30 - 1e-9 <= dt.min() and dt.max() <= 1.1 / 30 + 1e-9


def test_simuler_horodatage(passation_simulee):
    _, modele, lignes = passation_simulee
    assert all(li["valide"] == 1 for li in lignes)         # sans clignement : aucune perte
    for li in lignes[:50]:
        assert li["t_capture"] == pytest.approx(li["t"] - 0.08)
        assert li["t_sortie"] == li["t"] and li["t_affiche"] == pytest.approx(li["t"] + 0.015)


def test_simuler_regard_proche_de_la_cible_sans_defaut(passation_simulee):
    ph, _, lignes = passation_simulee
    e = ph[0].essais[3]
    fin = [li for li in lignes if li["phase"] == "fixation" and li["essai"] == 3 and li["t"] > e.debut + 1.0]
    g = np.array([[li["gx"], li["gy"]] for li in fin])
    assert np.abs(g.mean(axis=0) - e.cible).max() < 0.01


def test_simuler_reproductible(mp):
    def une(graine):
        return simulation.simuler(phases(), simulation.ModeleSimule(graine=graine), graine=graine)
    a, b = une(2), une(2)
    assert len(a) == len(b)
    assert all(x == y or (math.isnan(x) and math.isnan(y)) for la, lb in zip(a, b) for x, y in
               ((la[k], lb[k]) for k in ("t", "gx", "gy")))
    c = une(3)
    assert [li["gx"] for li in c[:200]] != [li["gx"] for li in a[:200]]


def test_simuler_modele_par_defaut(mp):
    ph = phases()
    lignes = simulation.simuler(ph, graine=5)
    assert lignes and any(li["valide"] == 0 for li in lignes)    # défauts par défaut : quelques clignements
    invalides = [li for li in lignes if li["valide"] == 0]
    assert all(math.isnan(li["t_capture"]) and math.isnan(li["gx"]) for li in invalides)


def test_clignements_non_detectes_sans_coupure(mp):
    modele = simulation.ModeleSimule(graine=1, **dict(SANS_DEFAUT, taux_clignement=1.0, non_detectes=1.0))
    lignes = simulation.simuler(phases(), modele)
    assert len(modele.clignements) > 10 and not any(d for _, d in modele.clignements)
    assert all(li["valide"] == 1 for li in lignes)


def test_clignements_detectes_coupent_le_regard_apres_une_image_aberrante(mp):
    modele = simulation.ModeleSimule(graine=1, **dict(SANS_DEFAUT, taux_clignement=0.5, aberration=0.3))
    lignes = simulation.simuler(phases(), modele)
    assert modele.clignements and all(d for _, d in modele.clignements)
    # juste avant une coupure : image valide mais déplacée vers le bas (paupière qui se ferme)
    sauts = [lignes[i]["ry"] - lignes[i - 1]["ry"] for i in range(1, len(lignes) - 1)
             if lignes[i]["valide"] and not lignes[i + 1]["valide"] and lignes[i - 1]["valide"]]
    assert sauts and np.median(sauts) > 0.2


def test_clignement_sans_image_aberrante(mp):
    modele = simulation.ModeleSimule(graine=2, **dict(SANS_DEFAUT, taux_clignement=0.5, aberration=0))
    lignes = simulation.simuler(phases(), modele)
    assert any(li["valide"] == 0 for li in lignes)
    sauts = [abs(lignes[i]["ry"] - lignes[i - 1]["ry"]) for i in range(1, len(lignes) - 1)
             if lignes[i]["valide"] and not lignes[i + 1]["valide"] and lignes[i - 1]["valide"]]
    assert sauts and np.median(sauts) < 0.05


def test_tete_simulee_tourne_seulement_pendant_la_phase_tete(passation_simulee):
    _, _, lignes = passation_simulee
    yaw_tete = [li["yaw"] for li in lignes if li["phase"] == "tete"]
    yaw_fix = [li["yaw"] for li in lignes if li["phase"] == "fixation"]
    assert np.ptp(yaw_tete) > 20 and np.std(yaw_fix) < 2


# --- TrackerSimule ------------------------------------------------------------------------------
def test_tracker_simule_interface(mp):
    tr = simulation.TrackerSimule(graine=0, fps=2000.0, **dict(SANS_DEFAUT, latence=0.05))
    assert tr.calibrated and not tr.calibrating and tr.calibration_state() is None
    assert not tr.gaze_fresh(1.0)
    vus = []
    tr.cible = lambda: (vus.append(1) or (0.25, 0.75), False, "fixation")
    for _ in range(40):
        assert tr.step()
    assert tr.frame_id == 40 and len(vus) == 40
    assert tr.usable and tr.gaze_fresh(1.0)
    assert tr.t_capture == pytest.approx(tr.now - 0.05)
    assert len(tr.raw_hist) == 20 and tr.head_pose[3] > 0
    assert tr.start_calibration() is None and tr.recenter() is None and tr.close() is None


# --- diagnostics et dérive verticale ----------------------------------------------------------------
def test_ligne_avec_diagnostics_et_paupieres():
    diag = dict(ap=0.31, fl=0.52, bv=-0.1, lum=118.0, theta=0.2, phi=None)
    li = simulation.ligne(1.0, "fixation", 0, True, (0.1, 0.2), (0.1, 0.2), None, diag=diag, paupieres=(0.4, 0.5))
    assert (li["ap"], li["fl"], li["bv"], li["lum"], li["theta"]) == (0.31, 0.52, -0.1, 118.0, 0.2)
    assert math.isnan(li["phi"]) and (li["paupiere_g"], li["paupiere_d"]) == (0.4, 0.5)
    assert all(type(v) in (float, int, str) for v in li.values())


def test_derive_verticale_en_pixels_par_minute(mp):
    m = simulation.ModeleSimule(graine=0, derive_y_px_min=600, hauteur_px=1200)
    assert m.derive[1] == pytest.approx(-0.5) and m.derive[0] == 0.0     # 600 px/min vers le haut, sur 1200 px
    assert simulation.ModeleSimule(graine=0).derive[1] == 0.0


def test_tracker_simule_expose_un_diagnostic_qui_suit_la_derive(mp):
    tr = simulation.TrackerSimule(graine=0, derive_y_px_min=600, hauteur_px=1000)
    assert tr.diag is None
    tr.step()
    assert set(tr.diag) >= {"ap", "fl", "bv", "lum"} and tr.diag["lum"] == 120.0
    tr.modele.t0 -= 60.0                      # une minute de plus : le regard a dérivé de 0,6 de la hauteur
    tr.step()
    assert tr.diag["fl"] == pytest.approx(0.5 + 0.6, abs=0.02)
