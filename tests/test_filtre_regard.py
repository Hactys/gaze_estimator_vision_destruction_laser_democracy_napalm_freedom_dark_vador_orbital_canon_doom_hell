"""Filtres temporels du regard : One Euro, filtre à sauts (saccade) et Kalman à deux régimes."""
import math

import numpy as np
import pytest

from eyetracker import config
from eyetracker.banc import filtres as banc_filtres
from eyetracker.filtre_regard import (FILTRES, FiltreKalman, FiltreSaccade, OneEuro2D, OneEuroFilter,
                                      creer_filtre)
from eyetracker.utils import SortieRegard

DT = 1 / 30


def creer(nom):
    return creer_filtre(nom, 0.6, 3.0, 1.0)


def signal_bruite(n, centre, sigma, graine=0, t0=0.0):
    rng = np.random.default_rng(graine)
    return [(t0 + i * DT, np.array(centre) + rng.normal(0, sigma, 2)) for i in range(n)]


def passer(filtre, signal):
    return [(t, filtre(p, t)) for t, p in signal]


def test_utils_reexporte_one_euro():
    from eyetracker import utils
    assert utils.OneEuroFilter is OneEuroFilter


def test_one_euro_sauter_place_le_filtre_sans_lissage():
    f = OneEuroFilter(0.6, 3.0, 1.0)
    f(0.2, 0.0)
    f(0.2, DT)
    f.sauter(0.9, 2 * DT)
    assert f(0.9, 3 * DT) == pytest.approx(0.9)


def test_one_euro_coupure_minimale_ponctuelle():
    a, b = OneEuroFilter(0.1, 0.0, 1.0), OneEuroFilter(0.1, 0.0, 1.0)
    for f in (a, b):
        f(0.0, 0.0)
    lent, rapide = a(1.0, DT), b(1.0, DT, min_cutoff=5.0)
    assert rapide > lent
    assert a.min_cutoff == 0.1


def test_creer_filtre_refuse_un_nom_inconnu():
    with pytest.raises(ValueError, match="inconnu"):
        creer_filtre("median", 0.6, 3.0, 1.0)


@pytest.mark.parametrize("nom", FILTRES)
def test_un_regard_fixe_reste_en_place(nom):
    f = creer(nom)
    sortie = passer(f, [(i * DT, np.array([0.4, 0.6])) for i in range(60)])
    assert sortie[-1][1] == pytest.approx([0.4, 0.6], abs=1e-6)


@pytest.mark.parametrize("nom", FILTRES)
def test_le_bruit_diminue(nom):
    f = creer(nom)
    sig = signal_bruite(150, [0.5, 0.5], 0.02)
    sortie = np.array([p for _, p in passer(f, sig)])[30:]
    brut = np.array([p for _, p in sig])[30:]
    assert sortie.std(axis=0).max() < brut.std(axis=0).max()


@pytest.mark.parametrize("nom", FILTRES)
def test_reset_oublie_l_ancienne_position(nom):
    f = creer(nom)
    passer(f, [(i * DT, np.array([0.1, 0.1])) for i in range(30)])
    f.reset()
    assert f(np.array([0.9, 0.8]), 10.0) == pytest.approx([0.9, 0.8])


def echelon(nom, saut=0.3):
    f = creer(nom)
    sig = [(i * DT, np.array([0.3, 0.3])) for i in range(40)]
    sig += [((40 + i) * DT, np.array([0.3 + saut, 0.3])) for i in range(30)]
    return np.array([p[0] for _, p in passer(f, sig)])


def images_pour_atteindre(sortie, part=0.9):
    """Nombre d'images après l'échelon (0,3 -> 0,6) avant d'atteindre `part` de la hauteur."""
    atteint = sortie[40:] >= 0.3 + part * 0.3
    return int(np.argmax(atteint)) if atteint.any() else len(atteint)


def test_le_filtre_a_sauts_rattrape_un_echelon_plus_vite_que_le_one_euro_a_coupure_basse():
    lent = OneEuro2D(0.1, 0.0, 1.0)
    rapide = FiltreSaccade(0.1, 0.0, 1.0)
    sig = [(i * DT, np.array([0.3, 0.3])) for i in range(40)]
    sig += [((40 + i) * DT, np.array([0.6, 0.3])) for i in range(30)]
    a = np.array([p[0] for _, p in passer(lent, sig)])
    b = np.array([p[0] for _, p in passer(rapide, sig)])
    assert images_pour_atteindre(b) < images_pour_atteindre(a)
    assert rapide.sauts == 1


def test_le_filtre_a_sauts_revient_vite_apres_une_image_aberrante():
    f = FiltreSaccade(0.6, 3.0, 1.0)
    sig = [(i * DT, np.array([0.3, 0.3])) for i in range(40)]
    sig[30] = (sig[30][0], np.array([0.9, 0.9]))
    sortie = np.array([p for _, p in passer(f, sig)])
    assert sortie[33] == pytest.approx([0.3, 0.3], abs=1e-6)


def test_le_filtre_a_sauts_ne_saute_pas_sur_le_bruit():
    f = FiltreSaccade(0.3, 3.0, 1.0)
    passer(f, signal_bruite(300, [0.5, 0.5], 0.015, graine=3))
    assert f.sauts == 0


def test_kalman_suit_un_echelon_en_quelques_images():
    sortie = echelon("kalman")
    assert images_pour_atteindre(sortie) <= 4


def test_kalman_prolonge_une_poursuite_sans_retard():
    f = FiltreKalman()
    vitesse = 0.3   # fraction de fenêtre par seconde
    erreurs = []
    for i in range(90):
        t = i * DT
        p = np.array([0.1 + vitesse * t, 0.5])
        s = f(p, t)
        if i > 60:
            erreurs.append(p[0] - s[0])
    assert max(abs(e) for e in erreurs) < 0.5 * vitesse * DT


def test_kalman_estime_le_bruit_et_reste_en_regime_fixation():
    f = FiltreKalman()
    passer(f, signal_bruite(300, [0.5, 0.5], 0.02, graine=1))
    assert f.sauts <= 3


def test_sortie_regard_utilise_le_filtre_choisi():
    s = SortieRegard()
    assert s.nom_filtre == "oneeuro" and len(s.filters) == 2
    s.regler_filtre("kalman", 0.6, 3.0)
    assert isinstance(s.filtre, FiltreKalman) and s.filters == ()
    ancien = s.filtre
    s.regler_filtre("kalman", 0.6, 3.0)
    assert s.filtre is ancien      # même nom : le filtre est conservé
    sorties = [s.update(i * DT, (0.4, 0.4)) for i in range(10)]
    assert [x for x in sorties if x is not None][-1][2] == pytest.approx([0.4, 0.4], abs=1e-6)


def test_reglage_filtre_regard_dans_la_configuration():
    assert config.DEFAUTS["avance"]["filtre_regard"] == "oneeuro"
    assert config.CHOIX["avance.filtre_regard"] == FILTRES
    with pytest.raises(config.ErreurConfig):
        config.valider({"avance": {"filtre_regard": "median"}}, "config.yaml")


# --- rejeu hors ligne -----------------------------------------------------------------------
def lignes_synthetiques():
    lignes = []
    for i in range(60):
        lignes.append(dict(t=i * DT, phase="fixation", essai=0, valide=1, gx=0.0, gy=0.0,
                           rx=0.5 + 0.01 * (-1) ** i, ry=0.5))
    lignes[10]["valide"] = 0
    lignes[10]["rx"] = math.nan
    return lignes


def test_rejeu_remplace_le_regard_filtre_et_garde_les_images_invalides():
    lignes = lignes_synthetiques()
    f = banc_filtres.fabrique("oneeuro", {"filtres": {"min_cutoff": 0.6, "beta": 3.0}})
    out = banc_filtres.rejouer_filtre(lignes, f)
    assert len(out) == len(lignes) and lignes[5]["gx"] == 0.0     # l'original n'est pas modifié
    assert out[5]["gx"] != 0.0 and out[10]["gx"] == 0.0


def test_rejeu_oneeuro_reproduit_le_filtre_de_sortie_regard():
    lignes = lignes_synthetiques()
    f = banc_filtres.fabrique("oneeuro", {"filtres": {"min_cutoff": 0.6, "beta": 3.0}})
    out = banc_filtres.rejouer_filtre(lignes[:10], f)
    s = SortieRegard()
    attendu = [x[2] for x in (s.update(li["t"], (li["rx"], li["ry"])) for li in lignes[:10]) if x is not None]
    assert [o["gx"] for o in out[:len(attendu)]] == pytest.approx([a[0] for a in attendu])


def test_lire_filtre():
    assert banc_filtres.lire_filtre("saccade:seuil=0.05,images=3") == (
        "saccade:seuil=0.05,images=3", ("saccade", dict(seuil=0.05, images=3.0)))
    assert banc_filtres.lire_filtre("oneeuro")[1] == ("oneeuro", {})
