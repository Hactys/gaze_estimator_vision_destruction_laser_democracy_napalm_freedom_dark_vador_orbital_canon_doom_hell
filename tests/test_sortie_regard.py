"""Sortie du regard commune aux trackers v1 et v2 : tampon d'une image, rejet des clignements et des
sauts impossibles, remise à zéro du filtre après une coupure (utils.SortieRegard)."""
import pytest

pytest.importorskip("mediapipe")
import numpy as np  # noqa: E402

from eyetracker.utils import (BLINK_MONTEE, COUPURE_RESET_S, SortieRegard, debut_clignement,  # noqa: E402
                              message_fin_calibration, texte_erreur)

DT = 0.04  # 25 images/s


def rejouer(images, sortie=None):
    """images : liste de (brut ou None, clignement) -> liste de (indice de l'image d'entrée, sortie)."""
    sortie = sortie or SortieRegard()
    out = []
    for i, (brut, clign) in enumerate(images):
        s = sortie.update(i * DT, brut, clign, donnee=i)
        if s is not None:
            out.append((i, s))
    return out


@pytest.mark.parametrize("score, precedent, attendu", [
    (0.7, 0.0, True),              # seuil dépassé
    (0.45, 0.1, True),             # montée rapide au-dessus de la moitié du seuil : paupière qui se ferme
    (0.45, 0.4, False),            # score haut mais stable (regard vers le bas)
    (0.25, 0.0, False),            # montée rapide mais score encore bas
    (0.45, None, False),           # pas d'image précédente
])
def test_debut_clignement(score, precedent, attendu):
    assert debut_clignement(score, precedent, 0.6) is attendu
    assert BLINK_MONTEE < 0.35


def test_une_image_de_retard_et_instant_de_capture():
    images = [((0.5, 0.5), False)] * 5
    out = rejouer(images)
    # la 1re image sort à l'arrivée de la 2e, etc. ; l'instant rendu est celui de la capture de l'image sortie
    assert [i for i, _ in out] == [1, 2, 3, 4]
    assert [s[0] for _, s in out] == pytest.approx([0, DT, 2 * DT, 3 * DT])
    assert [s[3] for _, s in out] == [0, 1, 2, 3]


def test_image_avant_clignement_jetee():
    """Scénario du banc : image aberrante juste avant la détection du clignement."""
    images = [((0.3, 0.3), False)] * 4 + [((0.3, 1.2), False), (None, True)] + [(None, False)] * 4 \
        + [((0.3, 0.3), False)] * 4
    out = rejouer(images)
    sorties = {s[3] for _, s in out}
    assert 4 not in sorties                      # l'image aberrante n'est jamais sortie
    assert all(abs(s[2][1] - 0.3) < 1e-6 for _, s in out)   # le regard filtré n'a jamais été tiré vers le bas


def test_filtre_remis_a_zero_apres_coupure():
    sortie = SortieRegard()
    images = [((0.2, 0.5), False)] * 10 + [(None, False)] * 6 + [((0.8, 0.5), False)] * 3
    out = rejouer(images, sortie)
    premiere_apres = next(s for i, s in out if s[3] >= 16)
    # repart directement de la nouvelle position au lieu de glisser depuis 0,2
    assert premiere_apres[2] == pytest.approx((0.8, 0.5))
    assert 6 * DT > COUPURE_RESET_S


def test_pas_de_remise_a_zero_sans_coupure():
    out = rejouer([((0.2, 0.5), False)] * 10 + [((0.4, 0.5), False)] * 3)
    apres = next(s for i, s in out if s[3] == 10)
    assert 0.2 < apres[2][0] < 0.4               # lissé, pas recopié


def test_saut_hors_ecran_isole_jete():
    images = [((0.5, 0.5), False)] * 4 + [((0.5, 1.9), False)] + [((0.5, 0.52), False)] * 3
    out = rejouer(images)
    assert 4 not in {s[3] for _, s in out}
    assert max(s[2][1] for _, s in out) < 0.55


def test_regard_qui_quitte_vraiment_l_ecran_garde():
    images = [((0.5, 0.5), False)] * 4 + [((0.5, 1.9), False)] * 4
    out = rejouer(images)
    assert {4, 5, 6} <= {s[3] for _, s in out}   # confirmé par l'image suivante : ce n'est pas un pic


def test_grand_saut_dans_l_ecran_garde():
    """Une vraie saccade d'un coin à l'autre de l'écran n'est pas un saut impossible."""
    images = [((0.1, 0.1), False)] * 4 + [((0.9, 0.9), False)] * 3
    out = rejouer(images)
    assert 4 in {s[3] for _, s in out}


def test_premiere_image_apres_coupure_doit_etre_confirmee():
    images = [(None, False)] * 3 + [((0.1, 0.9), False), ((0.6, 0.4), False), ((0.6, 0.41), False),
                                    ((0.6, 0.4), False)]
    out = rejouer(images)
    sorties = [s[3] for _, s in out]
    assert 3 not in sorties                      # pas confirmée par la suivante (saut > SAUT_MAX)
    assert sorties[:2] == [4, 5]


def test_reset_jette_l_image_en_attente():
    sortie = SortieRegard()
    sortie.update(0.0, (0.5, 0.5))
    sortie.update(DT, (0.5, 0.5))
    sortie.reset()
    assert sortie.update(2 * DT, (0.5, 0.5)) is None


def test_texte_erreur():
    assert texte_erreur((0.026, 0.049)) == "x 2.6% y 4.9%"
    # passation du banc : 2,6 % / 4,9 % d'un écran 3840 x 2160 valent ~100 / 106 px
    assert texte_erreur((0.026, 0.049), (3840, 2160)) == "x 100 px y 106 px"
    avec_deg = texte_erreur((0.026, 0.049), (3840, 2160), largeur_cm=29.4, distance_cm=37.4)
    assert avec_deg.startswith("x 100 px y 106 px (1.2° 1.2°)")


def test_message_fin_calibration():
    msg, refaire = message_fin_calibration("x 100 px y 106 px", (0.03, 0.05), [], "Recommence.")
    assert not refaire and "100 px" in msg
    msg, refaire = message_fin_calibration("x 9.0% y 15.0%", (0.09, 0.15), [], "Recommence.")
    assert refaire and "erreur élevée" in msg and msg.endswith("Recommence.")
    msg, refaire = message_fin_calibration("e", (0.01, 0.01), ["la tête a bougé"], "Recommence.")
    assert refaire and "la tête a bougé" in msg


def test_regard_au_bord_qui_deborde_un_peu_garde():
    """Hors de la marge mais proche de l'image précédente : mouvement continu, pas un pic."""
    images = [((0.5, 1.10), False), ((0.5, 1.12), False), ((0.5, 1.20), False), ((0.5, 1.22), False)]
    out = rejouer(images[:1] * 3 + images[1:] + [((0.5, 1.22), False)])
    assert {3, 4} <= {s[3] for _, s in out}


def test_clignement_jette_aussi_l_image_courante():
    sortie = SortieRegard()
    sortie.update(0.0, (0.5, 0.5))
    assert sortie.update(DT, (0.5, 0.5), clignement=True) is None   # l'image en attente est jetée
    assert sortie.update(2 * DT, (0.5, 0.5)) is None  # et celle du clignement n'est pas gardée
    assert sortie.update(3 * DT, (0.5, 0.5))[3] is None   # reprise : 2 images concordantes


def test_coupure_reglable():
    sortie = SortieRegard(coupure=1.0)
    images = [((0.2, 0.5), False)] * 10 + [(None, False)] * 6 + [((0.8, 0.5), False)] * 3
    out = rejouer(images, sortie)
    premiere_apres = next(s for i, s in out if s[3] >= 16)
    assert 0.2 < premiere_apres[2][0] < 0.8           # coupure de 0,28 s < 1 s : filtre conservé


def test_texte_erreur_sans_distance_reste_en_pixels():
    assert texte_erreur((0.01, 0.02), (1000, 500), largeur_cm=30.0) == "x 10 px y 10 px"


# --- coupure séparée pour l'axe vertical (A5) ------------------------------------------------------
def test_filtre_vertical_coupure_separee():
    s = SortieRegard(min_cutoff=0.6, min_cutoff_y=0.2)
    assert (s.filters[0].min_cutoff, s.filters[1].min_cutoff) == (0.6, 0.2)


@pytest.mark.parametrize("y", [None, 0, 0.0])
def test_filtre_vertical_inchange_sans_reglage(y):
    s = SortieRegard(min_cutoff=0.6, min_cutoff_y=y)
    assert s.filters[0].min_cutoff == s.filters[1].min_cutoff == 0.6


def test_filtre_vertical_lisse_plus_le_bruit_en_y():
    rng = np.random.default_rng(0)
    bruit = rng.normal(0, 0.01, (200, 2))

    def ecart_y(**kw):
        s, sorties = SortieRegard(min_cutoff=0.6, beta=0.0, **kw), []
        for i, b in enumerate(bruit):
            r = s.update(i * 0.033, 0.5 + b)
            if r is not None:
                sorties.append(r[2])
        sortie = np.array(sorties)
        return sortie[:, 0].std(), sortie[:, 1].std()
    x0, y0 = ecart_y()
    x1, y1 = ecart_y(min_cutoff_y=0.1)
    assert x1 == pytest.approx(x0) and y1 < 0.7 * y0
