"""Estimation de l'incertitude du regard (confiance.Confiance) : signaux synthétiques à graine fixe,
puis passations réelles de resultats_banc/ (copie locale ignorée par git ; tests ignorés si absente)."""
import glob
import math
from pathlib import Path

import numpy as np
import pytest

from eyetracker import confiance as C
from eyetracker.confiance import Confiance, ecart_au_dela, en_degres

MAX = (40.0, 35.0)


def alimenter(c, duree=2.0, bruit=0.0, pas=1 / 30, t0=0.0, centre=(0.5, 0.5), graine=1, **maj):
    """Regard brut gaussien autour de `centre` pendant `duree` secondes ; retourne l'instant final."""
    rng = np.random.default_rng(graine)
    t = t0
    while t < t0 + duree:
        x, y = rng.normal(centre, bruit) if bruit else centre
        c.ajouter_brut(t, x, y)
        c.maj(t, angles_max=MAX, **maj)
        t += pas
    return t


# --- sources de l'incertitude ------------------------------------------------------------------
def test_pas_de_mesure_avant_la_premiere_maj():
    assert Confiance().incertitude() is None
    assert Confiance().rayon_px(800, 600) is None


def test_regard_immobile_incertitude_au_plancher():
    c = Confiance()
    alimenter(c)
    sx, sy = c.incertitude()
    assert sx == pytest.approx(C.PLANCHER) and sy == pytest.approx(C.PLANCHER)


def test_incertitude_croit_avec_la_dispersion():
    mesures = []
    for bruit in (0.002, 0.01, 0.03):
        c = Confiance()
        alimenter(c, bruit=bruit)
        mesures.append(c.incertitude()[0])
    assert mesures[0] < mesures[1] < mesures[2]
    # le bruit gaussien est retrouvé par l'écart-type robuste : K_BRUIT x sigma (plus le plancher)
    assert mesures[2] == pytest.approx(math.hypot(C.K_BRUIT * 0.03, C.PLANCHER), rel=0.3)


def test_une_saccade_isolee_ne_gonfle_pas_l_incertitude():
    c = Confiance()
    t = alimenter(c, duree=1.0, bruit=0.002)
    c.ajouter_brut(t, 0.9, 0.1)   # un saut isolé : la MAD l'ignore
    alimenter(c, duree=0.3, bruit=0.002, t0=t + 0.03, centre=(0.5, 0.5))
    assert c.incertitude()[0] < 0.03


def test_incertitude_revient_quand_le_bruit_disparait():
    c = Confiance()
    t = alimenter(c, bruit=0.03)
    haute = c.incertitude()[0]
    alimenter(c, bruit=0.001, t0=t, duree=C.FENETRE_S + 0.5)
    assert c.incertitude()[0] < haute / 3


def test_sans_visage_incertitude_inconnue():
    c = Confiance()
    alimenter(c)
    c.maj(10.0, visage=False)
    assert c.incertitude() is None and c.rayon_px(800, 600) is None


def test_erreur_de_calibration_fait_un_plancher():
    c = Confiance()
    alimenter(c, erreur_calibration=(0.04, 0.08))
    sx, sy = c.incertitude()
    assert sx == pytest.approx(math.hypot(C.K_CALIBRATION * 0.04, C.PLANCHER))
    assert sy > sx


def test_tete_qui_s_ecarte_de_sa_pose_habituelle():
    c = Confiance()
    t = alimenter(c, duree=3.0, angles=(0.0, -25.0))
    base = c.incertitude()[0]      # pose habituelle : aucune pénalité, même avec un tangage de -25°
    assert base == pytest.approx(C.PLANCHER)
    alimenter(c, duree=0.5, t0=t, angles=(35.0, -25.0))   # lacet de 35° sur 40° : bien au-delà de la moitié
    assert c.incertitude()[0] > 0.03


def test_lumiere_faible_augmente_l_incertitude():
    bon, sombre = Confiance(), Confiance()
    alimenter(bon, lum=120)
    alimenter(sombre, lum=10)
    assert sombre.incertitude()[0] > 3 * bon.incertitude()[0]


def test_ecarts_aux_clics_comptent_puis_sont_oublies():
    c = Confiance()
    t = alimenter(c)
    for k in range(4):
        c.ecart_clic(t + k, 0.08, 0.0)
    c.maj(t + 4)
    assert c.incertitude()[0] == pytest.approx(math.hypot(0.08, C.PLANCHER))
    assert c.decalage_message(t + 4)
    c.maj(t + 4 + C.AGE_ECART_S + 1)
    assert not c.decalage_message()
    assert c.incertitude()[0] == pytest.approx(C.PLANCHER)


def test_ecarts_de_signes_opposes_ne_font_pas_un_decalage():
    c = Confiance()
    for k, e in enumerate((0.05, -0.05, 0.05, -0.05)):
        c.ecart_clic(float(k), e, 0.0)
    c.maj(5.0)
    assert not c.decalage_message(5.0)


def test_pas_de_decalage_avec_trop_peu_de_clics():
    c = Confiance()
    c.ecart_clic(0.0, 0.2, 0.0)
    c.ecart_clic(1.0, 0.2, 0.0)
    assert not c.decalage_message(2.0)


# --- utilitaires -----------------------------------------------------------------------------
def test_ecart_au_dela_garde_la_direction_et_retire_la_tolerance():
    assert ecart_au_dela(30, 40, 100) == (0.0, 0.0)
    dx, dy = ecart_au_dela(30, 40, 20)   # norme 50 -> 30, même direction
    assert (dx, dy) == pytest.approx((18.0, 24.0))
    assert ecart_au_dela(0, 0, 0) == (0.0, 0.0)


def test_en_degres():
    assert en_degres(0, 1920, 30, 60) == 0
    # 1/10 de l'écran large de 30 cm vu à 60 cm : 2,86° environ
    assert en_degres(192, 1920, 30, 60) == pytest.approx(2 * math.degrees(math.atan(1.5 / 60)), rel=0.01)
    assert en_degres(10, 0, 30, 60) is None and en_degres(10, 1920, None, 60) is None


def test_baisse_durable_demande_du_temps_et_se_remet_a_zero():
    c = Confiance(delai_baisse=5.0)
    alimenter(c, bruit=0.03, duree=1.0)
    w = h = 1000
    seuil = 50
    assert not c.baisse_durable(0.0, seuil, w, h)
    assert not c.baisse_durable(4.0, seuil, w, h)
    assert c.baisse_durable(5.0, seuil, w, h)
    assert not c.baisse_durable(6.0, 10_000, w, h)    # confiance revenue : on repart de zéro
    assert not c.baisse_durable(7.0, seuil, w, h)


def test_reset_oublie_tout():
    c = Confiance()
    alimenter(c, bruit=0.03)
    c.ecart_clic(1.0, 0.1, 0.1)
    c.reset()
    assert c.incertitude() is None and c.decalage()[1] == 0 and c.bruit() is None


def test_qualite_est_reexportee_par_utils():
    from eyetracker import utils
    assert utils.Qualite is C.Qualite and utils.QUALITE_DELAI_S == C.QUALITE_DELAI_S


# --- passations réelles ------------------------------------------------------------------------
RACINE = Path(__file__).resolve().parents[1] / "resultats_banc"
PASSATIONS = [p for p in sorted(glob.glob(str(RACINE / "*_v2"))) if (Path(p) / "mesures.csv").exists()]


def rejouer(dossier):
    """Rejoue une passation : (essai, erreur du curseur en px, rayon estimé en px) pour chaque image de
    fixation exploitable. Même calcul que la boucle principale, avec l'estimation d'avant l'image."""
    from eyetracker.banc import analyse
    session, lignes = analyse.charger(dossier)
    w, h = session["ecran"]["w"], session["ecran"]["h"]
    d = analyse.Donnees(lignes, w, h)
    essais = {e["index"]: e for p in session["phases"] if p["nom"] == "fixation" for e in p["essais"]}
    c, out = Confiance(), []
    for i in range(len(d.t)):
        if d.brut_ok[i]:
            c.ajouter_brut(d.t[i], d.r[i, 0] / w, d.r[i, 1] / h)
        lum = d.lum[i] if np.isfinite(d.lum[i]) else None
        angles = (d.yaw[i], d.pitch[i]) if np.isfinite(d.yaw[i]) else None
        c.maj(d.t[i], visage=d.valide[i], lum=lum, angles=angles, angles_max=(50.0, 50.0),
              erreur_calibration=session.get("erreur_calibration"))
        if d.phase[i] == "fixation" and d.propre[i] and c.sx is not None:
            e = essais[d.essai[i]]
            if d.t[i] >= e["debut"] + 0.8:
                cible = np.array(e["cible"]) * [w, h]
                out.append((d.essai[i], float(np.linalg.norm(d.g[i] - cible)), c.rayon_px(w, h)))
    return out


@pytest.mark.skipif(len(PASSATIONS) < 4, reason="passations réelles absentes de resultats_banc/")
def test_l_incertitude_estimee_suit_l_erreur_mesuree_sur_les_passations_reelles():
    par_session, essais = [], []
    for dossier in PASSATIONS:
        pts = rejouer(dossier)
        if len(pts) < 100:
            continue
        err = np.array([p[1] for p in pts])
        est = np.array([p[2] for p in pts])
        par_session.append((err.mean(), est.mean()))
        for k in sorted({p[0] for p in pts}):
            m = np.array([p[0] == k for p in pts])
            essais.append((err[m].mean(), est[m].mean()))
    essais, par_session = np.array(essais), np.array(par_session)
    r_essai = np.corrcoef(essais[:, 0], essais[:, 1])[0, 1]
    r_session = np.corrcoef(par_session[:, 0], par_session[:, 1])[0, 1]
    # mesuré le 18/12/2026 : 0,30 par cible (n = 120), 0,72 par passation (n = 8)
    assert r_essai > 0.15, r_essai
    assert r_session > 0.4, r_session
