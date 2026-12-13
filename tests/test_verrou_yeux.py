"""Mode safe par les yeux : fermer les deux yeux `delai` secondes le verrouille ; deux clins d'œil
du même œil (l'autre restant ouvert) en moins de `fenetre` secondes le déverrouillent."""
from types import SimpleNamespace

import pytest

pytest.importorskip("pygame")
from eyetracker import utils  # noqa: E402
from eyetracker.main import CLIN_MAX_S, VerrouYeux  # noqa: E402

SEUIL, DELAI, FENETRE = 0.6, 3.0, 3.0
OUVERTS, FERMES = (0.1, 0.1), (0.9, 0.9)
CLIN_G, CLIN_D = (0.9, 0.1), (0.1, 0.9)   # (gauche, droite) : un seul œil fermé


def jouer(v, sequence, t0=0.0, pas=0.1):
    """sequence : liste de (paupieres, durée). Retourne l'instant final."""
    t = t0
    for paupieres, duree in sequence:
        fin = t + duree
        while t < fin - 1e-9:
            v.update(paupieres, t, SEUIL, DELAI, FENETRE)
            t = round(t + pas, 6)
    v.update(sequence[-1][0], t, SEUIL, DELAI, FENETRE)
    return t


def verrouille():
    v = VerrouYeux()
    t = jouer(v, [(FERMES, 3.2), (OUVERTS, 0.5)])
    assert v.actif
    return v, t


# --- verrouillage ----------------------------------------------------------------------------
def test_yeux_fermes_trois_secondes_verrouille():
    v = VerrouYeux()
    assert not v.update(FERMES, 0.0, SEUIL, DELAI, FENETRE)
    assert not v.update(FERMES, 2.9, SEUIL, DELAI, FENETRE)
    assert v.update(FERMES, 3.0, SEUIL, DELAI, FENETRE)
    assert v.update(OUVERTS, 3.5, SEUIL, DELAI, FENETRE)     # rouvrir les yeux ne suffit pas


def test_clignements_normaux_ne_verrouillent_pas():
    v = VerrouYeux()
    jouer(v, [(FERMES, 0.3), (OUVERTS, 1.0)] * 10)
    assert not v.actif


def test_fermeture_interrompue_repart_de_zero():
    v = VerrouYeux()
    jouer(v, [(FERMES, 2.5), (OUVERTS, 0.2), (FERMES, 2.5)])
    assert not v.actif


def test_un_seul_oeil_ferme_ne_verrouille_pas():
    v = VerrouYeux()
    jouer(v, [(CLIN_G, 5.0)])
    assert not v.actif


def test_visage_perdu_ne_verrouille_pas():
    v = VerrouYeux()
    jouer(v, [(FERMES, 2.0), (None, 0.5), (FERMES, 2.0)])
    assert not v.actif


# --- déverrouillage --------------------------------------------------------------------------
@pytest.mark.parametrize("clin", [CLIN_G, CLIN_D])
def test_deux_clins_du_meme_oeil_deverrouillent(clin):
    v, t = verrouille()
    jouer(v, [(clin, 0.3), (OUVERTS, 0.4), (clin, 0.3), (OUVERTS, 0.2)], t0=t)
    assert not v.actif


def test_un_seul_clin_ne_deverrouille_pas():
    v, t = verrouille()
    jouer(v, [(CLIN_G, 0.3), (OUVERTS, 2.0)], t0=t)
    assert v.actif


def test_clins_d_yeux_differents_ne_deverrouillent_pas():
    v, t = verrouille()
    jouer(v, [(CLIN_G, 0.3), (OUVERTS, 0.4), (CLIN_D, 0.3), (OUVERTS, 0.4)], t0=t)
    assert v.actif


def test_clignements_des_deux_yeux_ne_deverrouillent_pas():
    v, t = verrouille()
    jouer(v, [(FERMES, 0.3), (OUVERTS, 0.4), (FERMES, 0.3), (OUVERTS, 0.4)], t0=t)
    assert v.actif


def test_autre_oeil_qui_se_ferme_annule_le_clin():
    v, t = verrouille()
    # 1er clin gauche correct ; le 2e devient une fermeture des deux yeux avant de se rouvrir
    jouer(v, [(CLIN_G, 0.3), (OUVERTS, 0.4), (CLIN_G, 0.2), (FERMES, 0.1), (OUVERTS, 0.4)], t0=t)
    assert v.actif


def test_clins_trop_espaces_ne_deverrouillent_pas():
    v, t = verrouille()
    jouer(v, [(CLIN_G, 0.3), (OUVERTS, 3.0), (CLIN_G, 0.3), (OUVERTS, 0.4)], t0=t)
    assert v.actif


def test_clins_espaces_puis_rapproches_deverrouillent():
    v, t = verrouille()
    jouer(v, [(CLIN_G, 0.3), (OUVERTS, 3.0), (CLIN_G, 0.3), (OUVERTS, 0.4), (CLIN_G, 0.3), (OUVERTS, 0.2)],
          t0=t)
    assert not v.actif


def test_clin_trop_long_ne_compte_pas():
    v, t = verrouille()
    jouer(v, [(CLIN_G, CLIN_MAX_S + 0.3), (OUVERTS, 0.3), (CLIN_G, 0.3), (OUVERTS, 0.3)], t0=t)
    assert v.actif


def test_fermeture_avant_verrouillage_ne_compte_pas_comme_clin():
    v = VerrouYeux()
    t = jouer(v, [(CLIN_G, 0.3), (OUVERTS, 0.3), (FERMES, 3.2), (OUVERTS, 0.3)])
    assert v.actif
    jouer(v, [(CLIN_G, 0.3), (OUVERTS, 0.5)], t0=t)     # un seul clin après le verrouillage
    assert v.actif


def test_deverrouille_puis_reverrouillable():
    v, t = verrouille()
    t = jouer(v, [(CLIN_D, 0.3), (OUVERTS, 0.4), (CLIN_D, 0.3), (OUVERTS, 0.3)], t0=t)
    assert not v.actif
    jouer(v, [(FERMES, 3.2)], t0=t)
    assert v.actif


def test_reset():
    v, _ = verrouille()
    v.reset()
    assert not v.actif


# --- scores des paupières lus dans le résultat MediaPipe --------------------------------------
def resultat(blendshapes, visage=True):
    cats = [SimpleNamespace(category_name=n, score=s) for n, s in blendshapes.items()]
    return SimpleNamespace(face_landmarks=[object()] if visage else [], face_blendshapes=[cats] if cats else [])


def test_scores_paupieres():
    r = resultat({"eyeBlinkLeft": 0.8, "eyeBlinkRight": 0.1, "jawOpen": 0.5})
    assert utils.scores_paupieres(r) == (0.8, 0.1)


def test_scores_paupieres_sans_visage_ni_blendshapes():
    assert utils.scores_paupieres(resultat({"eyeBlinkLeft": 0.8}, visage=False)) is None
    assert utils.scores_paupieres(resultat({})) is None


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_tracker_expose_les_paupieres(faux_tracker, version):
    t = faux_tracker(version)
    assert t.paupieres is None
    t.step()                                              # le faux détecteur ne voit aucun visage
    assert t.paupieres is None
    t.close()
