"""Invariants du cœur v2 (main, utils, utils_v2, fixation, interface), communs à toutes les branches v2.x.

Convention : `test_inv_*` = invariant vérifié (hypothesis cherche un contre-exemple et n'en trouve pas) ;
`test_cex_*` = contre-exemple CONFIRMÉ (le test réussit quand l'invariant annoncé est violé).
"""
import math
import threading
import time
from collections import deque

import numpy as np
import pytest
from hypothesis import assume, given, settings, strategies as st

from eyetracker import main as M
from eyetracker import utils as U
from eyetracker import utils_v2 as V

def exige(objet, *noms):
    """Saute le test si la branche vérifiée n'a pas encore cette fonctionnalité (ex. master)."""
    for nom in noms:
        if not hasattr(objet, nom):
            pytest.skip(f"{getattr(objet, '__name__', objet)}.{nom} absent de cette branche")


def calibration3d(**kw):
    import inspect
    if "plisser" not in inspect.signature(V.Calibration3D.__init__).parameters:
        kw.pop("plisser", None)
    return V.Calibration3D(**kw)


REEL = st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False)
FRAC = st.floats(-0.3, 1.3, allow_nan=False)


# =============================================================================================
# Selecteur (clic par fixation)
# =============================================================================================
CIBLES = st.sampled_from([None, "morte", "gauche", 0, 1, 2, 3])


def duree_de(c):
    return None if c in (None, "morte") else 0.5


@settings(max_examples=400, deadline=None)
@given(st.lists(st.tuples(CIBLES, st.floats(0.005, 0.3)), min_size=1, max_size=80),
       st.floats(0, 2), st.floats(0.2, 3))
def test_inv_selecteur_declenche_seulement_la_cible_regardee(trace, grace, duree):
    """Un déclenchement à l'instant t vise la cible regardée à t, déclenchable, et non bloquée."""
    s, t = M.Selecteur(grace=grace), 0.0
    for c, dt in trace:
        t += dt
        d = None if c in (None, "morte") else duree
        if s.update(c, t, d, repeter=(c == "gauche")):
            assert s.cible == c and d is not None
            assert t - s.depuis >= d or c == "gauche"


@settings(max_examples=400, deadline=None)
@given(st.lists(st.tuples(CIBLES, st.floats(0.005, 0.3)), min_size=1, max_size=80))
def test_inv_selecteur_pas_de_double_clic_sans_quitter(trace):
    """Une case (non répétable) ne se redéclenche pas tant qu'on ne l'a pas quittée plus de `grace`."""
    grace, duree = 0.2, 0.5
    s, t, dernier = M.Selecteur(grace=grace), 0.0, {}
    sortie_longue = {}
    hors_depuis = {}
    for c, dt in trace:
        t += dt
        for k in list(hors_depuis):
            if k != c and hors_depuis[k] is not None and t - hors_depuis[k] >= grace:
                sortie_longue[k] = True
        for k in (0, 1, 2, 3):
            if k == c:
                hors_depuis[k] = None
            elif hors_depuis.get(k) is None:
                hors_depuis[k] = t
        if s.update(c, t, duree_de(c) and duree, repeter=False) and isinstance(c, int):
            if c in dernier:
                assert sortie_longue.get(c), f"case {c} redéclenchée sans l'avoir quittée"
            dernier[c] = t
            sortie_longue[c] = False


def test_cex_selecteur_la_grace_retarde_le_clic_suivant():
    """Docstring : « la grâce ne retarde donc pas le clic suivant ». Faux dès que tolerance_sortie >
    duree_clic (bornes permises : tolerance_sortie <= 2 s, duree_clic >= 0,2 s)."""
    grace, duree, pas = 1.0, 0.3, 0.01
    s = M.Selecteur(grace=grace)
    t = 0.0
    while t < 2.0:                       # on fixe la case 0 assez longtemps pour la déclencher
        s.update(0, t, duree)
        t += pas
    arrivee = t                          # saccade vers la case 1, qui est ensuite fixée
    clic = None
    while t < arrivee + 3.0:
        if s.update(1, t, duree):
            clic = t
            break
        t += pas
    assert clic is not None
    latence = clic - arrivee
    assert latence >= grace - pas > duree   # le clic arrive après max(duree, grace), pas après duree


# =============================================================================================
# VerrouYeux (mode safe yeux fermés, deux clins d'œil du même œil pour sortir)
# =============================================================================================
def test_cex_verrou_un_seul_clin_volontaire_suffit_a_deverrouiller():
    """Spec : « deux clins d'œil du même œil … l'autre restant ouvert tout du long ». Rouvrir les
    yeux de façon décalée (gauche 0,1 s avant droite) compte déjà comme un clin de l'œil droit :
    un seul vrai clin d'œil droit suffit ensuite."""
    v, seuil, delai, fenetre = M.VerrouYeux(), 0.6, 3.0, 3.0
    t = 0.0
    for _ in range(40):                       # yeux fermés 4 s : verrouillage
        v.update((0.9, 0.9), t, seuil, delai, fenetre)
        t += 0.1
    assert v.actif
    v.update((0.1, 0.9), t, seuil, delai, fenetre)        # l'œil gauche se rouvre d'abord
    t += 0.1
    v.update((0.1, 0.1), t, seuil, delai, fenetre)        # puis le droit : « clin » involontaire
    t += 0.5
    v.update((0.1, 0.9), t, seuil, delai, fenetre)        # UN clin volontaire de l'œil droit
    t += 0.2
    actif = v.update((0.1, 0.1), t, seuil, delai, fenetre)
    assert not actif   # déverrouillé avec un seul clin volontaire


def test_cex_verrou_clin_compte_alors_que_l_autre_oeil_s_est_ferme():
    """Spec : « si l'autre se ferme aussi, c'est un clignement ordinaire et il ne compte pas ».
    Gauche fermé, droit qui se ferme et se rouvre pendant ce temps : le clin gauche compte quand même."""
    v, seuil, delai, fenetre = M.VerrouYeux(), 0.6, 3.0, 3.0
    v.actif = True
    seq = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.9, 0.1), (0.1, 0.1)] * 2
    t, actif = 0.0, True
    for p in seq:
        actif = v.update(p, t, seuil, delai, fenetre)
        t += 0.1
    assert not actif   # deux « clins » gauches où le droit s'est fermé : déverrouillé


@settings(max_examples=300, deadline=None)
@given(st.lists(st.tuples(st.booleans(), st.booleans(), st.floats(0.02, 0.5)), max_size=120))
def test_inv_verrou_activation_exige_les_deux_yeux_fermes_delai(trace):
    """Le verrou ne s'active qu'après `delai` s continues (aux échantillons près) les deux yeux fermés."""
    v, delai = M.VerrouYeux(), 1.0
    t, ferme_depuis = 0.0, None
    for g, d, dt in trace:
        t += dt
        etait = v.actif
        if g and d:
            ferme_depuis = t if ferme_depuis is None else ferme_depuis
        else:
            ferme_depuis = None
        actif = v.update((0.9 if g else 0.1, 0.9 if d else 0.1), t, 0.6, delai, 3.0)
        if actif and not etait:
            assert ferme_depuis is not None and t - ferme_depuis >= delai


# =============================================================================================
# ModeSafe
# =============================================================================================
@settings(max_examples=300, deadline=None)
@given(st.lists(st.tuples(FRAC, FRAC, st.floats(0.01, 0.3)), max_size=80), st.floats(100, 300), st.floats(0, 2))
def test_inv_modesafe_actif_ssi_hors_zone_depuis_delai(trace, zone, delai):
    s, t, dehors = M.ModeSafe(), 0.0, None
    for x, y, dt in trace:
        t += dt
        m = (zone / 100 - 1) / 2
        hors = not (-m <= x <= 1 + m and -m <= y <= 1 + m)
        dehors = (dehors if dehors is not None else t) if hors else None
        assert s.update((x, y), t, zone, delai) == hors
        assert s.actif == (hors and t - dehors >= delai)


def test_obs_modesafe_regard_nan_compte_comme_hors_ecran():
    assert M.ModeSafe.hors_zone((float("nan"), 0.5), 110)


# =============================================================================================
# Fixation (détecteur I-DT / I-VT)
# =============================================================================================
ECH = st.lists(st.tuples(st.floats(0.01, 0.05), st.floats(0, 1), st.floats(0, 1)), min_size=1, max_size=150)


@settings(max_examples=300, deadline=None)
@given(ECH, st.sampled_from(["idt", "ivt"]))
def test_inv_fixation_position_dans_la_boite_des_echantillons(ech, methode):
    Fixation = pytest.importorskip("eyetracker.fixation").Fixation
    f, t = Fixation(methode=methode), 0.0
    for dt, x, y in ech:
        t += dt
        f.update(t, x, y)
        pos = f.position
        if pos is not None:
            pts = np.array([(a, b) for _, a, b in f._ech])
            assert pts[:, 0].min() - 1e-12 <= pos[0] <= pts[:, 0].max() + 1e-12
            assert pts[:, 1].min() - 1e-12 <= pos[1] <= pts[:, 1].max() + 1e-12
            assert f.duree >= f.duree_min
        assert all(t - ti <= f.fenetre_max + 1e-12 for ti, _, _ in f._ech)


def test_cex_fixation_deux_pics_opposes_confirment_une_saccade():
    """Doc : « un échantillon isolé en mouvement est ignoré ; la saccade n'est confirmée qu'à partir de
    2 échantillons consécutifs ». Le 2e pic n'est comparé qu'à la fixation, pas au 1er : deux pics
    opposés (paupière qui descend puis remonte) font repartir la fixation de zéro sur une position fausse."""
    Fixation = pytest.importorskip("eyetracker.fixation").Fixation
    f, t = Fixation(methode="idt", dispersion=0.1), 0.0
    for _ in range(30):
        t += 0.033
        f.update(t, 0.5, 0.5)
    assert f.en_fixation
    f.update(t + 0.033, 0.5, 0.7)    # pic vers le bas
    f.update(t + 0.066, 0.5, 0.3)    # pic vers le haut : direction opposée
    assert not f.en_fixation and f._ech[-1][2] == 0.3   # fixation perdue, repartie du 2e pic


# =============================================================================================
# Navigation
# =============================================================================================
MENUS = st.dictionaries(st.sampled_from(["principal", "A", "B", "C"]), st.integers(0, 9), min_size=1).map(
    lambda d: {**{k: [object()] * v for k, v in d.items()}, "principal": [object()] * d.get("principal", 3)})
OPS = st.lists(st.one_of(st.tuples(st.just("defiler"), st.sampled_from([-1, 1])),
                         st.tuples(st.just("ouvrir"), st.sampled_from(["A", "B", "C", "Z"])),
                         st.tuples(st.just("retour")), st.tuples(st.just("accueil")),
                         st.tuples(st.just("remplacer"), MENUS, st.integers(1, 16))), max_size=60)


@settings(max_examples=400, deadline=None)
@given(MENUS, st.integers(1, 16), OPS)
def test_inv_navigation(menus, taille, ops):
    n = M.Navigation(menus, taille)
    for op in ops:
        if op[0] == "remplacer":
            n.remplacer(op[1], op[2])
        else:
            getattr(n, op[0])(*op[1:])
        assert n.pile and n.pile[0][0] == "principal"
        assert all(m in n.menus for m, _ in n.pile)
        assert all(0 <= pg < max(1, math.ceil(len(n.menus[m]) / n.taille_page)) for m, pg in n.pile)
        assert len(n.boutons()) == n.taille_page


# =============================================================================================
# SortieRegard / TamponClignement / Qualite / One Euro
# =============================================================================================
IMAGES = st.lists(st.tuples(st.one_of(st.none(), st.tuples(FRAC, FRAC)), st.booleans()), max_size=120)


@settings(max_examples=400, deadline=None)
@given(IMAGES)
def test_inv_sortie_regard(images):
    s = U.SortieRegard()
    recues, sorties = {}, []
    lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
    for i, (brut, clin) in enumerate(images):
        t = i * 0.033
        out = s.update(t, brut, clin, donnee=i)
        if out is not None:
            t_out, b, filtre, idx = out
            assert idx == i - 1                         # une image de retard, exactement
            assert not clin                             # jamais l'image qui précède un clignement
            assert not images[idx][1] and images[idx][0] is not None
            sorties.append(idx)
            if s._t_sortie is not None and len(sorties) >= 2 and t_out - (sorties[-2] * 0.033) > s.coupure:
                lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
            lo, hi = np.minimum(lo, b), np.maximum(hi, b)
            if len(sorties) == 1 or t_out - sorties[-2] * 0.033 > s.coupure:
                lo, hi = b.copy(), b.copy()
            assert np.all(filtre >= lo - 1e-9) and np.all(filtre <= hi + 1e-9)   # enveloppe convexe
    assert len(sorties) == len(set(sorties))


@settings(max_examples=300, deadline=None)
@given(st.lists(st.tuples(st.integers(), st.booleans()), max_size=60))
def test_inv_tampon_clignement(images):
    exige(U, "TamponClignement")
    tb = U.TamponClignement()
    for i, (e, clin) in enumerate(images):
        out = tb.update(i, e, clin)
        if i == 0:
            assert out is None
        else:
            assert out[0] == i - 1
            attendu = None if (clin or images[i - 1][1]) else images[i - 1][0]
            assert out[1] == attendu


@settings(max_examples=300, deadline=None)
@given(st.lists(st.tuples(st.sampled_from([None, "a", "b"]), st.floats(0.01, 0.4)), max_size=80))
def test_inv_qualite_etat_stable_depuis_delai(trace):
    q, t, hist = U.Qualite(0.6), 0.0, []
    for m, dt in trace:
        t += dt
        hist.append((t, m))
        avant = q.etat
        etat = q.update(m, t)
        if etat != avant:
            debut = t
            for ti, mi in reversed(hist):
                if mi != m:
                    break
                debut = ti
            assert etat == m and t - debut >= 0.6


# =============================================================================================
# Géométrie v2 : umeyama, Levenberg-Marquardt, cases à plisser, poids, rejet des aberrants
# =============================================================================================
@settings(max_examples=200, deadline=None)
@given(st.integers(0, 10 ** 6), st.integers(3, 40), st.booleans())
def test_inv_umeyama_rotation_propre_et_echelle_positive(graine, n, miroir):
    rng = np.random.default_rng(graine)
    x = rng.normal(size=(n, 3))
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if miroir:
        q[:, 0] *= -1                    # les données viennent d'une réflexion : umeyama doit rester propre
    y = 2.5 * x @ q.T + rng.normal(size=3) + 0.01 * rng.normal(size=(n, 3))
    s, r, t = V.umeyama(x, y, rng.uniform(0.1, 1, n))
    assert abs(np.linalg.det(r) - 1) < 1e-9 and np.allclose(r @ r.T, np.eye(3), atol=1e-9)
    assert s >= -1e-12


@settings(max_examples=100, deadline=None)
@given(st.integers(0, 10 ** 6))
def test_inv_levenberg_marquardt_ne_degrade_jamais_le_cout(graine):
    rng = np.random.default_rng(graine)
    a, y = rng.normal(size=(20, 4)), rng.normal(size=20)
    fun = lambda p: np.tanh(a @ p) * 3 - y + 0.1 * p[0] ** 3   # noqa: E731
    p0 = rng.normal(size=4) * 3
    p = V.levenberg_marquardt(fun, p0.copy(), iters=10)
    assert fun(p) @ fun(p) <= fun(p0) @ fun(p0)


def test_inv_cases_a_plisser_exhaustif():
    exige(V, "cases_a_plisser")
    for L in range(1, 7):
        for C in range(1, 7):
            for n in range(0, L * C + 3):
                ch = V.cases_a_plisser(n, L, C)
                assert len(ch) == min(n, L * C) and len(set(ch)) == len(ch)
                assert all(0 <= r < L and 0 <= c < C for r, c in ch)
    for n in range(5):
        ch = V.cases_a_plisser(n, 4, 4)
        assert len({r for r, _ in ch}) == n and len({c for _, c in ch}) == n


def test_inv_jamais_plisser_la_premiere_cible():
    exige(V, "cases_a_plisser")
    import random
    for graine in range(300):
        random.seed(graine)
        for pl in range(0, 17):
            cal = V.Calibration3D(plisser=pl)
            assert 0 not in cal.plisse and len(cal.plisse) == min(pl, 15)


@settings(max_examples=200, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 6), st.sampled_from(["fix", "head"])), min_size=1, max_size=80))
def test_inv_group_weights(ech):
    kinds_g = {}
    groupes = np.array([g for g, _ in ech])
    kinds = np.array([kinds_g.setdefault(g, k) for g, k in ech])
    w = V.group_weights(groupes, kinds)
    assert abs(w.mean() - 1) < 1e-9 and np.all(w > 0)
    totaux = {g: w[groupes == g].sum() / (V.HEAD_GROUP_WEIGHT if kinds_g[g] == "head" else 1) for g in kinds_g}
    assert np.allclose(list(totaux.values()), list(totaux.values())[0])


@settings(max_examples=500, deadline=None)
@given(st.lists(st.tuples(st.floats(-1, 1), st.floats(-1, 1)), min_size=1, max_size=15))
def test_inv_rejet_des_aberrants_garde_au_moins_un_echantillon_par_cible(a):
    """Règle de Calibration3D.fit : |a - med| <= 3,5 x max(1,4826 MAD, 0,003) sur les deux axes. Preuve :
    sur chaque axe au plus ⌈n/2⌉-1 points dépassent (les points au-delà de 5,19 MAD sont < n/2), donc
    au plus n-1 (n impair) ou n-2 (n pair) points rejetés sur les deux axes : au moins un reste."""
    a = np.array(a)
    med = np.median(a, axis=0)
    mad = np.maximum(np.median(np.abs(a - med), axis=0) * 1.4826, 0.003)
    garde = np.all(np.abs(a - med) <= 3.5 * mad, axis=1)
    assert garde.sum() >= 1


# =============================================================================================
# Disposition : chaque point de l'écran a une zone, cohérente avec les cartes dessinées
# =============================================================================================
@settings(max_examples=150, deadline=None)
@given(st.integers(320, 2560), st.integers(240, 1600), st.integers(1, 4), st.integers(1, 4),
       st.integers(0, 30), st.integers(0, 80), st.integers(0, 80), st.data())
def test_inv_disposition_zone_coherente_avec_les_cartes(w, h, L, C, bande, zl, zh, data):
    from types import SimpleNamespace as NS
    from eyetracker.interface import Disposition, MORTE
    ecran = NS(grille=(L, C), largeur_bandes=bande, zone_morte=NS(largeur=zl, hauteur=zh, aplatissement_haut=0.5))
    d = Disposition(w, h, ecran)
    for i, rc in enumerate(d.cartes):
        if rc.w <= 0 or rc.h <= 0:
            continue
        x = data.draw(st.integers(rc.left, rc.right - 1))
        y = data.draw(st.integers(rc.top, rc.bottom - 1))
        z = d.zone_at(x, y)
        assert z == i or z == MORTE
    x, y = data.draw(st.floats(0, w - 1)), data.draw(st.floats(0, h - 1))
    z = d.zone_at(x, y)
    assert z in ("morte", "gauche", "droite") or 0 <= z < L * C


# =============================================================================================
# Fil du tracker : un step qui lève une exception tue le thread sans mettre alive à False
# =============================================================================================
def test_cex_thread_tracker_mort_mais_alive_reste_vrai():
    tr = V.GazeTracker.__new__(V.GazeTracker)
    tr._stop, tr.alive = threading.Event(), True

    def step():
        raise IndexError("panne imprévue dans step")
    tr.step = step
    th = threading.Thread(target=tr._run, daemon=True)
    old = threading.excepthook
    threading.excepthook = lambda args: None
    try:
        th.start()
        th.join(2)
    finally:
        threading.excepthook = old
    assert not th.is_alive() and tr.alive   # main.py boucle sur `while tracker.alive` : figée


def test_cex_fit_leve_indexerror_non_rattrapee_si_aucune_observation(monkeypatch):
    """_finish_calibration ne rattrape que LinAlgError et ValueError. Si observe() rend None pour
    toutes les images, Calibration3D.fit lève IndexError : le thread du tracker meurt en pleine
    calibration (tracker.calibrating reste vrai : l'écran de calibration ne se ferme plus)."""
    cal = calibration3d(plisser=0)
    lmk = np.zeros((478, 3))
    for g in range(12):
        for _ in range(20):
            cal.samples.append((lmk, 0.0, (0.5, 0.5), g, "fix"))
            getattr(cal, "aps", []).append(0.3)

    class Tete:
        def observe(self, l):
            return None
    monkeypatch.setattr(V.HeadModel, "build", classmethod(lambda cls, l, c: Tete()))
    cam = V.Camera(640, 480)
    with pytest.raises(Exception) as e:
        cal.fit(cam)
    assert not isinstance(e.value, (np.linalg.LinAlgError, ValueError)), type(e.value)


# =============================================================================================
# Règle des threads : appliquer_au_tracker remplace recal_points depuis la boucle principale
# =============================================================================================
def test_cex_rechargement_perd_un_point_de_recalibration():
    """CLAUDE.md : « Ne jamais modifier l'état du tracker depuis la boucle principale ». Au
    rechargement à chaud de recalibration_points_max, la boucle principale recopie recal_points ; un
    point ajouté par le thread du tracker entre la copie et l'affectation est perdu (entrelacement
    rejoué pas à pas)."""
    tr = V.GazeTracker.__new__(V.GazeTracker)
    tr.recal_points = deque([1, 2], maxlen=20)
    copie = type(tr.recal_points)(tr.recal_points, maxlen=30)   # boucle principale : copie
    tr.recal_points.append(3)                                   # thread tracker : add_calibration_point
    tr.recal_points = copie                                     # boucle principale : affectation
    assert 3 not in tr.recal_points
    import inspect
    src = inspect.getsource(M.appliquer_au_tracker)
    assert "tracker.recal_points = type(tracker.recal_points)" in src and "_cmds" not in src.split("recal_points")[0][-300:]


# =============================================================================================
# Bandes latérales très étroites : configuration acceptée, affichage qui plante
# =============================================================================================
def test_cex_bandes_etroites_font_planter_le_rendu(tmp_path):
    """`ecran.largeur_bandes: 1` est dans les bornes (0 à 30), mais la bande fait
    bande - marge - marge // 2 < 0 px en 1280×1024 : pygame.Surface lève « Invalid resolution »."""
    import os
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    from eyetracker import config
    from eyetracker import interface
    from eyetracker.interface import Rendu
    if hasattr(interface, "loupe"):
        pytest.skip("loupe-regard force la largeur à 1 px : voir test_cex_loupe_bande_etroite_chevauche_la_carte")
    chemin = tmp_path / "c.yaml"
    chemin.write_text("ecran:\n  largeur_bandes: 1\nmenus:\n  principal:\n    - texte: A\n      action: attendre 1\n")
    cfg = config.charger(chemin)
    pygame.init()
    try:
        ecran = pygame.display.set_mode((1280, 1024))
        with pytest.raises(pygame.error):
            Rendu(cfg).construire(ecran)
    finally:
        pygame.quit()
