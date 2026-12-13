"""Banc de mesure, protocole : construction des phases, trajectoires, repère « nez », durées, unités
physiques et description de la session."""
import json
import math
from collections import Counter
from types import SimpleNamespace

import pytest

pytest.importorskip("pygame")
from eyetracker.banc import protocole  # noqa: E402
from eyetracker.banc.protocole import CENTRE, Essai, Phase, Unites  # noqa: E402

W, H = 1920, 1080
DISP = {"grille": [2, 2], "largeur_bandes": 12, "zone_morte": {"largeur": 30, "hauteur": 40, "aplatissement_haut": 0}}


def phases(graine=1, disp=DISP, duree_clic=2.0, w=W, h=H):
    return protocole.construire(w, h, disp, duree_clic, graine=graine)


# --- construction -------------------------------------------------------------------------------
def test_fixations_toutes_les_positions_une_fois_plus_le_centre():
    fix = phases()[0].essais
    assert len(fix) == len(protocole.FIX_POSITIONS) + 2 == 15
    assert Counter(e.cible for e in fix) == Counter(protocole.FIX_POSITIONS + [CENTRE, CENTRE])
    assert fix[7].cible == CENTRE                               # milieu de la phase
    assert [e.index for e in fix] == list(range(15))
    lo, hi = protocole.FIX_MESURE
    assert all(protocole.FIX_ETABLISSEMENT + lo <= e.duree <= protocole.FIX_ETABLISSEMENT + hi for e in fix)
    assert all(e.debut is None and e.fin is None for e in fix)


def test_poursuites_cercle_de_meme_rayon_en_pixels():
    lente, rapide = phases()[1].essais
    assert lente.duree == protocole.POURSUITE_DEPART + 7.0 and rapide.duree == protocole.POURSUITE_DEPART + 5.0
    assert rapide.exclusion == protocole.POURSUITE_DEPART + protocole.POURSUITE_EXCLUSION
    ax, ay = rapide.trajectoire["amplitude"]
    assert abs(ax) * W == pytest.approx(ay * H)
    # rayon constant le long du cercle (en pixels)
    rayons = set()
    for k in range(20):
        x, y = protocole.position_trajectoire(rapide.trajectoire, protocole.POURSUITE_DEPART + k * 0.1)
        rayons.add(round(math.hypot((x - 0.5) * W, (y - 0.5) * H), 6))
    assert len(rayons) == 1


def test_sens_des_poursuites_tire_au_hasard():
    sens = {tuple(math.copysign(1, e.trajectoire["amplitude"][0]) for e in phases(g)[1].essais) for g in range(20)}
    assert len(sens) > 1


def test_phase_tete_guidee():
    (e,) = phases()[3].essais
    assert e.cible == CENTRE and e.duree == protocole.TETE_DUREE and e.exclusion == protocole.TETE_EXCLUSION
    assert e.guide == [list(k) for k in protocole.TETE_GUIDE]


def test_selection_autres_grilles_repartition_equilibree():
    disp = dict(DISP, grille=[3, 3])
    sel = phases(disp=disp)[2].essais
    zones = [e.zone for e in sel]
    assert len(sel) == protocole.SELECTION_ESSAIS
    cases = Counter(z for z in zones if isinstance(z, int))
    assert set(cases) == set(range(9)) and max(cases.values()) - min(cases.values()) <= 1
    assert zones.count("gauche") == zones.count("droite") == protocole.SELECTION_BANDES
    assert all(e.duree == 2.0 + protocole.SELECTION_MARGE_MAX for e in sel)
    # la cible est le centre de la case visée
    d = protocole.disposition(W, H, disp)
    for e in sel:
        rc = d.cartes[e.zone] if isinstance(e.zone, int) else d.bandes[e.zone]
        assert e.cible == pytest.approx((rc.centerx / W, rc.centery / H))


def test_selection_grille_plus_grande_que_les_essais():
    """Plus de cases que d'essais prévus : chaque case est visée au moins une fois."""
    sel = phases(disp=dict(DISP, grille=[5, 6]))[2].essais
    assert {e.zone for e in sel if isinstance(e.zone, int)} == set(range(30))


def test_graine_absente_tiree_au_hasard(monkeypatch):
    graines = iter([11, 22])
    monkeypatch.setattr(protocole, "nouvelle_graine", lambda: next(graines))
    a, b = (protocole.construire(W, H, DISP, 2.0) for _ in range(2))
    assert [e.cible for e in a[0].essais] == [e.cible for e in phases(11)[0].essais]
    assert [e.cible for e in b[0].essais] == [e.cible for e in phases(22)[0].essais]


def test_nouvelle_graine_dans_l_intervalle():
    g = {protocole.nouvelle_graine() for _ in range(5)}
    assert all(isinstance(x, int) and 0 <= x < 2 ** 31 for x in g) and len(g) > 1


def test_melanger_sans_repetition_impossible_rend_quand_meme_la_liste():
    import random
    rng = random.Random(0)
    assert sorted(protocole._melanger_sans_repetition([1, 1, 1, 2], rng)) == [1, 1, 1, 2]
    ok = protocole._melanger_sans_repetition([1, 1, 2, 2, 3, 3], rng)
    assert all(a != b for a, b in zip(ok, ok[1:]))


# --- trajectoires, repère, durées ---------------------------------------------------------------
def test_position_guide_interpolation_et_bornes():
    g = [[0.0, 0.5, 0.5], [1.0, 0.5, 0.5], [2.0, 1.0, 0.0], [2.0, 0.0, 1.0]]
    assert protocole.position_guide(g, -1.0) == (0.5, 0.5)
    assert protocole.position_guide(g, 1.5) == pytest.approx((0.75, 0.25))
    assert protocole.position_guide(g, 99.0) == (0.0, 1.0)              # au-delà de la fin : dernière image clé


def test_vitesse_trajectoire_derivee_de_la_position():
    tr = phases()[1].essais[0].trajectoire
    assert protocole.vitesse_trajectoire(tr, 0.5) == (0.0, 0.0)          # immobile avant le départ
    for dt in (1.3, 2.7, 5.0):
        eps = 1e-6
        p0, p1 = protocole.position_trajectoire(tr, dt - eps), protocole.position_trajectoire(tr, dt + eps)
        v = protocole.vitesse_trajectoire(tr, dt)
        assert v == pytest.approx(((p1[0] - p0[0]) / (2 * eps), (p1[1] - p0[1]) / (2 * eps)), rel=1e-4, abs=1e-6)


def test_essai_position_fixe_ou_mobile():
    tr = phases()[1].essais[1].trajectoire
    e = Essai("poursuite", 0, 6.0, trajectoire=tr, debut=100.0)
    assert e.position(102.0) == protocole.position_trajectoire(tr, 2.0)
    assert Essai("fixation", 0, 1.0, cible=(0.1, 0.2)).position(5.0) == (0.1, 0.2)
    assert Essai("poursuite", 0, 6.0, trajectoire=tr).position(2.0) == protocole.position_trajectoire(tr, 2.0)


def test_essai_aller_retour_dict_json():
    for e in (ph.essais[0] for ph in phases()):
        e.debut = 12.5
        e2 = Essai.depuis_dict(json.loads(json.dumps(e.vers_dict())))
        if e.trajectoire is None:
            assert e2 == e
        else:      # les tuples de la trajectoire reviennent en listes : même mouvement
            assert e2.debut == e.debut and e2.exclusion == e.exclusion
            assert all(e2.position(13.0 + k / 3) == pytest.approx(e.position(13.0 + k / 3)) for k in range(10))


def test_durees_des_phases():
    ph = phases()
    sel = ph[2]
    assert sel.duree == pytest.approx(20 * 3.5)
    assert sel.duree_prevue(2.0) == pytest.approx(20 * (2.0 + protocole.SELECTION_TYPIQUE))
    assert sel.duree_prevue() == sel.duree                            # sans durée de clic : durée maximale
    assert ph[0].duree_prevue(2.0) == ph[0].duree                     # seule la sélection s'arrête tôt
    assert protocole.duree_totale(ph) == protocole.duree_max(ph) == sum(p.duree for p in ph)
    assert protocole.duree_totale(ph, 2.0) < protocole.duree_max(ph)
    assert Phase("vide", "", []).duree == 0


# --- disposition et session ---------------------------------------------------------------------
def test_params_disposition_depuis_la_config():
    cfg = SimpleNamespace(grille=(3, 4), largeur_bandes=10,
                          zone_morte=SimpleNamespace(largeur=20, hauteur=30, aplatissement_haut=0.5))
    p = protocole.params_disposition(cfg)
    assert p == {"grille": [3, 4], "largeur_bandes": 10,
                 "zone_morte": {"largeur": 20, "hauteur": 30, "aplatissement_haut": 0.5}}
    d = protocole.disposition(W, H, p)
    assert len(d.cartes) == 12


def test_nouvelle_session_complete_et_serialisable():
    ph = phases()
    s = protocole.nouvelle_session(ph, W, H, DISP, 2.0, 0.5, "v2", largeur_cm=34.5, source_largeur="EDID",
                                   distance_cm=60, date="2026-12-13 10:00", graine=1)
    assert s["version"] == 2 and s["tracker"] == "v2" and s["interrompu"] is False and s["calibration"] is None
    assert s["ecran"] == dict(w=W, h=H, largeur_cm=34.5, source_largeur="EDID")
    assert s["filtres"] == {} and s["selection"] == {} and s["recalibration"] == {} and s["safe"] is None
    assert [p["nom"] for p in s["phases"]] == [p.nom for p in ph]
    assert len(s["phases"][2]["essais"]) == 20
    json.dumps(s, allow_nan=False)


# --- unités -------------------------------------------------------------------------------------
def test_unites_sans_taille_physique():
    u = Unites(W, H)
    assert not u.physique and not u.angulaire
    assert u.cm(100) is None and u.deg(100) is None and u.px_depuis_deg(1) is None
    assert u.diag == pytest.approx(math.hypot(W, H))
    assert u.texte(None) == u.texte(float("nan")) == "—"


def test_unites_physique_sans_distance():
    u = Unites(W, H, largeur_cm=48.0)
    assert u.physique and not u.angulaire
    assert u.cm(40) == pytest.approx(1.0) and u.deg(40) is None
    assert u.texte(40) == "40 px · 1.0 cm"


def test_unites_angulaires():
    u = Unites(W, H, largeur_cm=48.0, distance_cm=57.3)
    assert u.texte(40, decimales=2) == f"40 px · 1.00 cm · {u.deg(40):.2f}°"
    assert u.deg(40) == pytest.approx(1.0, rel=1e-3)                  # 1 cm à 57,3 cm ≈ 1°
    assert u.deg(u.px_depuis_deg(10.0)) == pytest.approx(10.0)


# --- sous-ensemble des étapes ---------------------------------------------------------------------
def test_etapes_dans_l_ordre_de_construire():
    assert protocole.ETAPES == tuple(p.nom for p in phases())


@pytest.mark.parametrize("texte, attendu", [
    ("fixation", ["fixation"]),
    ("tete,fixation", ["fixation", "tete"]),                    # remis dans l'ordre du protocole
    (" Sélection , TÊTE ", ["selection", "tete"]),              # accents, majuscules et espaces tolérés
    ("poursuite,poursuite", ["poursuite"]),                     # doublon ignoré
    ("fixation,poursuite,selection,tete", list(protocole.ETAPES)),
])
def test_lire_etapes(texte, attendu):
    assert protocole.lire_etapes(texte) == attendu


@pytest.mark.parametrize("texte", ["", " , ", "fixation,calibration", "tetes"])
def test_lire_etapes_invalides(texte):
    with pytest.raises(ValueError, match="fixation, poursuite, selection, tete"):
        protocole.lire_etapes(texte)


def test_selectionner_garde_les_memes_essais_que_le_protocole_complet():
    complet = phases(graine=7)
    partiel = protocole.selectionner(phases(graine=7), ["poursuite", "tete"])
    assert [p.nom for p in partiel] == ["poursuite", "tete"]
    for p in partiel:                                           # même graine : mêmes cibles, même rythme
        ref = next(c for c in complet if c.nom == p.nom)
        assert [e.vers_dict() for e in p.essais] == [e.vers_dict() for e in ref.essais]


def test_selectionner_sans_etapes_garde_tout():
    assert [p.nom for p in protocole.selectionner(phases(), None)] == list(protocole.ETAPES)


def test_session_enregistre_les_etapes():
    ph = protocole.selectionner(phases(), ["fixation"])
    s = protocole.nouvelle_session(ph, W, H, DISP, 2.0, 0.5, "v1", etapes=["fixation"])
    assert s["etapes"] == ["fixation"] and [p["nom"] for p in s["phases"]] == ["fixation"]
    assert protocole.nouvelle_session(phases(), W, H, DISP, 2.0, 0.5, "v1")["etapes"] is None
    json.dumps(s)
