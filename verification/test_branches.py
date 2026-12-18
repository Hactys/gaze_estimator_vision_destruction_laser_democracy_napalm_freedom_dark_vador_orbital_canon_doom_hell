"""Invariants propres aux branches v2.x (v2.d, v2.e, v2.f.2, v2.g, loupe-regard, retour-confiance).
les tests d'une autre branche sont sautés (module absent)."""
import importlib
import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st


def module(nom):
    try:
        return importlib.import_module(nom)
    except ImportError:
        pytest.skip(f"{nom} absent de cette branche")


# =============================================================================================
# v2.g-filtre-temporel : filtre_regard
# =============================================================================================
MESURES = st.lists(st.tuples(st.floats(0, 1), st.floats(0, 1), st.floats(0.01, 0.06)), min_size=1, max_size=150)


@settings(max_examples=300, deadline=None)
@given(MESURES, st.sampled_from(["oneeuro", "saccade"]))
def test_inv_g_oneeuro_et_saccade_restent_dans_l_enveloppe(mes, nom):
    F = module("eyetracker.filtre_regard")
    f, t = F.creer_filtre(nom, 0.6, 3.0, 1.0), 0.0
    pts = []
    for x, y, dt in mes:
        t += dt
        pts.append((x, y))
        o = f(np.array([x, y]), t)
        a = np.array(pts)
        assert np.all(o >= a.min(axis=0) - 1e-9) and np.all(o <= a.max(axis=0) + 1e-9)


def test_cex_g_kalman_sort_de_l_ecran_sur_une_mesure_dans_l_ecran():
    """Contrairement au One Euro et au filtre à saccades, le Kalman position-vitesse extrapole : une
    rampe vers le bord droit suivie d'un arrêt donne un regard filtré > 1 (hors de l'écran)."""
    F = module("eyetracker.filtre_regard")
    k, t, sortie = F.FiltreKalman(), 0.0, []
    for i in range(40):
        x = min(0.2 + 0.05 * i, 1.0)
        t += 1 / 30
        sortie.append(k(np.array([x, 0.5]), t)[0])
    assert max(sortie) > 1.0


@settings(max_examples=200, deadline=None)
@given(MESURES)
def test_inv_g_kalman_covariance_semi_definie_positive(mes):
    F = module("eyetracker.filtre_regard")
    k, t = F.FiltreKalman(), 0.0
    for x, y, dt in mes:
        t += dt
        k(np.array([x, y]), t)
        for a in range(2):
            p = k._p[a]
            assert np.allclose(p, p.T, atol=1e-12)
            assert np.linalg.eigvalsh((p + p.T) / 2).min() >= -1e-12


def test_inv_g_changement_de_filtre_dans_le_thread_du_tracker():
    M = module("eyetracker.main")
    if not hasattr(module("eyetracker.utils").SortieRegard, "regler_filtre"):
        pytest.skip("pas de choix de filtre sur cette branche")
    import queue
    from types import SimpleNamespace as NS
    from eyetracker.utils import SortieRegard
    s = SortieRegard()
    tr = NS(sortie=s, filters=s.filters, _cmds=queue.Queue())
    av = NS(filtre_regard="kalman", filtre_stabilite=0.6, filtre_reactivite=3.0, filtre_stabilite_vertical=0.0,
            seuil_clignement=0.6)
    M.appliquer_au_tracker(tr, av)
    assert s.nom_filtre == "oneeuro" and tr._cmds.qsize() == 1    # rien n'a changé depuis la boucle principale
    tr._cmds.get_nowait()()
    assert s.nom_filtre == "kalman"


# =============================================================================================
# v2.f.2-fusion-v2-modele : fusion
# =============================================================================================
POINT = st.one_of(st.none(), st.tuples(st.floats(-0.2, 1.2), st.floats(-0.2, 1.2)))


@settings(max_examples=400, deadline=None)
@given(st.lists(st.tuples(POINT, POINT, st.floats(0.01, 0.1)), max_size=120))
def test_inv_f2_filtre_fusion(trace):
    fu = module("eyetracker.regard.fusion")
    sys_ = {"v2": np.array([0.03, 0.06]), "modele": np.array([0.04, 0.04])}
    br = {"v2": np.array([0.01, 0.02]), "modele": np.array([0.015, 0.015])}
    f, t = fu.FiltreFusion(sys_, br), 0.0
    for v2, m, dt in trace:
        t += dt
        r = f.update(t, v2, m)
        assert np.all(f.gonflement >= 1)
        w = f.poids()
        if w is not None:
            assert np.all((w > 0) & (w < 1))
            mv, mm = f.fix["v2"].moyenne, f.fix["modele"].moyenne
            assert np.all(r >= np.minimum(mv, mm) - 1e-12) and np.all(r <= np.maximum(mv, mm) + 1e-12)
        for s in f.sources:
            assert f.fix[s].n == 0 or f.fix[s].n >= 1
        assert np.all(np.abs(f.biais_applique()) <= np.abs(f.biais) + 1e-15)


def test_cex_f2_ecarts_types_plancher_non_garanti():
    """Doc : SYS_MIN « plancher des écarts-types (évite une variance nulle) ». np.maximum propage NaN :
    sans résidu fini et sans a priori, l'écart-type systématique rendu est NaN."""
    fu = module("eyetracker.regard.fusion")
    sys_, bruit = fu.ecarts_types(np.full((3, 2), np.nan), [0.01, 0.01])
    assert np.all(np.isnan(sys_))
    f = fu.FiltreFusion({"v2": sys_, "modele": [0.02, 0.02]}, {"v2": bruit, "modele": [0.01, 0.01]})
    assert f.update(0.0, (0.5, 0.5), (0.5, 0.5)) is None   # la fusion ne rend plus jamais de regard


def test_cex_f2_recalibration_au_clic_efface_le_biais_lent():
    """Doc (fusion.py) : le biais lent de la v2 est suivi par une moyenne lente (TAU_BIAIS = 20 s), et
    `_reset_filters` le garde (garder_biais=True). Mais `_ajuster_recal` installe un NOUVEL objet
    ModeleFusion à chaque clic ; `predire` voit `_filtre_de is not self.model` et recrée le filtre :
    biais lent et fixation en cours sont perdus à chaque clic."""
    T = module("eyetracker.regard.tracker")
    fu = module("eyetracker.regard.fusion")
    sys_ = {"v2": np.array([0.03, 0.03]), "modele": np.array([0.03, 0.03])}
    br = {"v2": np.array([0.01, 0.01]), "modele": np.array([0.01, 0.01])}

    class Faux(T.ModeleFusion):
        def sources(self, obs):
            return np.array([[0.5, 0.6]]), np.array([[0.5, 0.5]])   # la v2 dérive de +0,1 en y
    tr = T.GazeTrackerModele.__new__(T.GazeTrackerModele)
    tr.model = tr.base_model = Faux(None, None, sys_, br)
    tr._filtre = tr._filtre_de = None
    obs = {"O": np.zeros((1, 3)), "R": np.eye(3)[None], "ang": np.zeros((1, 4)), "ap": np.zeros(1)}
    t = 0.0
    for _ in range(600):                 # 20 s d'usage : le biais lent s'installe
        t += 1 / 30
        tr.predire(dict(obs), 0.0, t)
    biais_avant = tr._filtre.biais.copy()
    assert biais_avant[1] > 0.05
    tr.model = Faux(None, None, sys_, br)      # ce que fait _ajuster_recal après un clic
    tr.predire(dict(obs), 0.0, t + 1 / 30)
    assert np.allclose(tr._filtre.biais, 0.0)  # biais lent perdu


# =============================================================================================
# v2.d-enhanced-calib : calibration riche
# =============================================================================================
def _derouler(cal, ok_au_2e_essai):
    """Déroule la calibration à 30 images/s ; chaque étape échoue au premier essai (visage perdu)."""
    t, essais = 0.0, {}
    lmk = np.zeros((478, 3))
    while not cal.done:
        idx = cal.idx
        essai = essais.setdefault((idx, cal.retries), True)
        echantillon = (lmk, 0.0, 0.3) if (ok_au_2e_essai and cal.retries == 1) else None
        cal.update(t, echantillon)
        t += 1 / 30
        if t > 600:
            raise AssertionError("ne termine pas")
    return t


def test_cex_d_calibration_riche_depasse_60_s_avec_reprises():
    """But de la branche et réglage : « < 60 s ». Vrai seulement sans reprise : la durée nominale est
    47,1 s, mais une cible ratée est reprise une fois, et le pire cas atteint ~76,7 s."""
    U2 = module("eyetracker.utils_v2")
    if not hasattr(U2, "CalibrationRiche"):
        pytest.skip("pas de calibration riche")
    cal = U2.CalibrationRiche()
    nominale = cal.duree_nominale()
    duree = _derouler(cal, ok_au_2e_essai=True)
    print(f"nominale {nominale:.1f} s, pire cas mesuré {duree:.1f} s")
    assert nominale < 60 < duree


def test_inv_d_jamais_plisser_la_premiere_cible_riche():
    U2 = module("eyetracker.utils_v2")
    if not hasattr(U2, "CalibrationRiche"):
        pytest.skip("pas de calibration riche")
    for n in range(0, 20):
        assert 0 not in U2.CalibrationRiche(plisser=n).plisse


def test_inv_d_retard_estime_dans_les_bornes():
    U2 = module("eyetracker.utils_v2")
    if not hasattr(U2, "estimer_retard"):
        pytest.skip()
    rng = np.random.default_rng(0)
    for vrai in (0.0, 0.1, 0.25, 0.55, 0.6):
        t = np.arange(0, 14.5, 1 / 30)
        cible = np.array([U2.position_poursuite(x - vrai) for x in t])
        ang = (cible - 0.5) * 0.6 + rng.normal(0, 0.005, cible.shape)
        tau, garde, _ = U2.estimer_retard(ang, t)
        assert 0 <= tau <= U2.RICHE_RETARD_MAX_S + 1e-9
        assert abs(tau - vrai) < 0.05


# =============================================================================================
# v2.e-vertical-drift : sans cibles à plisser, le terme d'ouverture est exactement nul
# =============================================================================================
def test_inv_e_echelle_fenetre_coherente_pixels_carres():
    U2 = module("eyetracker.utils_v2")
    if not hasattr(U2, "echelle_fenetre"):
        pytest.skip()
    for (w, h), cm in (((1920, 1080), 52.0), ((1280, 1024), 37.5)):
        sx, sy, _ = U2.echelle_fenetre((w, h), cm, 0.2)
        hauteur_cm = cm * h / w
        assert math.isclose(sx * cm, 1) and math.isclose(sy * hauteur_cm, 1)
    assert U2.echelle_fenetre((1920, 1080), 52.0, 0) is None


# =============================================================================================
# retour-confiance
# =============================================================================================
@settings(max_examples=300, deadline=None)
@given(st.lists(st.tuples(st.floats(-0.5, 1.5), st.floats(-0.5, 1.5), st.floats(0.005, 0.2),
                          st.one_of(st.none(), st.floats(0, 255)),
                          st.one_of(st.none(), st.tuples(st.floats(-60, 60), st.floats(-60, 60))),
                          st.booleans()), max_size=80))
def test_inv_confiance_incertitude_au_moins_le_plancher(trace):
    C = module("eyetracker.confiance")
    c, t = C.Confiance(), 0.0
    for x, y, dt, lum, ang, visage in trace:
        t += dt
        c.ajouter_brut(t, x, y)
        if visage and x > 0.9:
            c.ecart_clic(t, x - 0.9, y - 0.5)
        c.maj(t, visage=visage, lum=lum, angles=ang, angles_max=(50, 50), erreur_calibration=(0.02, 0.04))
        inc = c.incertitude()
        if not visage:
            assert inc is None
        else:
            assert inc[0] >= C.PLANCHER and inc[1] >= C.PLANCHER
        assert all(t - ti <= c.fenetre + 1e-12 for ti, _, _ in c._brut)


# =============================================================================================
# loupe-regard : la grille déformée reste une partition cohérente avec les cartes dessinées
# =============================================================================================
@settings(max_examples=200, deadline=None)
@given(st.integers(640, 2560), st.integers(480, 1600), st.integers(1, 4), st.integers(1, 4),
       st.integers(0, 30), st.floats(0, 5), st.floats(0, 1), st.floats(0, 1), st.data())
def test_inv_loupe_grille_deformee(w, h, L, C, bande, force, fx, fy, data):
    I = module("eyetracker.interface")
    if not hasattr(I, "loupe"):
        pytest.skip("pas de loupe")
    from types import SimpleNamespace as NS
    ecran = NS(grille=(L, C), largeur_bandes=bande, zone_morte=NS(largeur=22, hauteur=34, aplatissement_haut=0.5))
    d = I.Disposition(w, h, ecran)
    foyer = (fx * (w - 1), fy * (h - 1))
    zone_base = d.zone_at(*foyer)
    d.deformer(foyer, force)
    assert all(a < b for a, b in zip(d.xs, d.xs[1:])) and all(a < b for a, b in zip(d.ys, d.ys[1:]))
    assert d.zone_at(*foyer) == zone_base        # la case sous le foyer ne change pas
    for i, rc in enumerate(d.cartes):
        if rc.w <= 1 or rc.h <= 1:
            continue
        x = data.draw(st.integers(rc.left, rc.right - 1))
        y = data.draw(st.integers(rc.top, rc.bottom - 1))
        assert d.zone_at(x, y) in (i, I.MORTE)


@settings(max_examples=300, deadline=None)
@given(st.integers(320, 2560), st.integers(240, 1600), st.integers(1, 4), st.integers(1, 4),
       st.integers(0, 30), st.floats(0.01, 5), st.floats(0, 1), st.floats(0, 1))
def test_inv_loupe_cartes_disjointes(w, h, L, C, bande, force, fx, fy):
    I = module("eyetracker.interface")
    if not hasattr(I, "loupe"):
        pytest.skip("pas de loupe")
    from types import SimpleNamespace as NS
    ecran = NS(grille=(L, C), largeur_bandes=bande, zone_morte=NS(largeur=22, hauteur=34, aplatissement_haut=0.5))
    d = I.Disposition(w, h, ecran)
    d.deformer((fx * (w - 1), fy * (h - 1)), force)
    if d.ys[1] < d.entete + d.marge:   # ligne 0 écrasée sous l'en-tête : test_cex_loupe_premiere_ligne_sous_l_en_tete
        return
    for i, a in enumerate(d.cartes):
        for b in d.cartes[i + 1:]:
            assert not a.colliderect(b)
        for r in d.bandes.values():
            if r.w > 1:     # bande forcée à 1 px (trop étroite) : contre-exemple ci-dessous
                assert not a.colliderect(r)


def test_cex_loupe_bande_etroite_chevauche_la_carte():
    """Variante de l'issue #21 sur loupe-regard : la largeur de bande est forcée à 1 px au lieu de
    planter, mais la bande gauche chevauche alors la carte de la colonne 0 (cas minimal d'hypothesis)."""
    I = module("eyetracker.interface")
    if not hasattr(I, "loupe"):
        pytest.skip("pas de loupe")
    from types import SimpleNamespace as NS
    ecran = NS(grille=(1, 1), largeur_bandes=1, zone_morte=NS(largeur=22, hauteur=34, aplatissement_haut=0.5))
    d = I.Disposition(320, 240, ecran)
    d.deformer((319.0, 0.0), 1.0)
    assert d.cartes[0].colliderect(d.bandes["gauche"])


def test_cex_loupe_premiere_ligne_sous_l_en_tete():
    """Issue #31 (loupe-regard) : l'en-tête ne bouge pas, mais la loupe déforme les lignes sur toute la
    hauteur. Regard en bas, loupe 5, grille 4×3 en 1280×720 : la ligne 0 est détectée sur y ∈ [0, 38) sous
    un en-tête de 43 px, et sa carte, forcée à 1 px, chevauche la ligne 1. Trouvé par
    test_inv_loupe_cartes_disjointes."""
    I = module("eyetracker.interface")
    if not hasattr(I, "loupe"):
        pytest.skip("pas de loupe")
    from types import SimpleNamespace as NS
    ecran = NS(grille=(4, 3), largeur_bandes=7, zone_morte=NS(largeur=22, hauteur=34, aplatissement_haut=0.5))
    d = I.Disposition(1280, 720, ecran)
    d.deformer((640.0, 719.0), 5.0)
    assert d.ys[1] < d.entete and d.cartes[0].h == 1 and d.cartes[0].colliderect(d.cartes[3])
    assert d.zone_at(640, d.entete // 2) == 1      # regarder l'en-tête vise un bouton invisible
