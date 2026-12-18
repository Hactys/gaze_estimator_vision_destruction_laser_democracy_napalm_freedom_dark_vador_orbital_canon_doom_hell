"""Fusion de la v2 et du modèle de regard (regard/fusion.py) et son banc (regard/banc_fusion.py) :
séquences synthétiques, graines fixes, aucune image ni aucun poids."""
import numpy as np
import pytest

from eyetracker.regard import banc_fusion as bf
from eyetracker.regard import fusion as fu

UN = np.ones(2)


def filtre(sys_v2=1.0, sys_m=1.0, bruit_v2=0.1, bruit_m=0.1, **kw):
    return fu.FiltreFusion({"v2": sys_v2 * UN, "modele": sys_m * UN}, {"v2": bruit_v2 * UN, "modele": bruit_m * UN}, **kw)


def test_fusion_statique_inverse_des_variances():
    sys = {"v2": np.array([1.0, 2.0]), "modele": np.array([1.0, 1.0])}
    bruit = {"v2": np.zeros(2), "modele": np.zeros(2)}
    p = fu.fusion_statique([[0.0, 0.0]], [[1.0, 1.0]], sys, bruit, seuil_desaccord=100)
    # x : variances égales -> moitié ; y : variance v2 = 4 -> poids v2 = 1 / 5
    assert p[0] == pytest.approx([0.5, 0.8])


def test_fusion_statique_source_absente_et_desaccord():
    sys = {"v2": UN, "modele": UN}
    bruit = {"v2": np.zeros(2), "modele": np.zeros(2)}
    p = fu.fusion_statique([[0.0, 0.0], [np.nan, np.nan], [0.0, 0.0]], [[np.nan, np.nan], [2.0, 3.0], [100.0, 0.0]],
                           sys, bruit)
    assert p[0] == pytest.approx([0, 0]) and p[1] == pytest.approx([2, 3])
    assert p[2][0] > 99.0        # désaccord énorme en x : la v2 ne compte presque plus
    assert p[2][1] == pytest.approx(0.0)


def test_ecarts_types_et_retrecissement():
    r = np.array([[3.0, 4.0], [-3.0, -4.0]])
    sys, bruit = fu.ecarts_types(r, [0.5, 0.5], poids_a_priori=0)
    assert sys == pytest.approx([3, 4]) and bruit == pytest.approx([0.5, 0.5])
    sys, _ = fu.ecarts_types(r, [0.5, 0.5], a_priori=[1.0, 1.0], poids_a_priori=2)
    assert sys == pytest.approx(np.sqrt([(2 * 9 + 2) / 4, (2 * 16 + 2) / 4]))
    assert fu.ecarts_types(np.zeros((0, 2)), UN, a_priori=[2, 2])[0] == pytest.approx([2, 2])
    assert fu.a_priori_commun([3, 0], [4, 0])[0] == pytest.approx(np.sqrt(12.5))
    e = np.random.default_rng(0).normal(0, 2.0, (4000, 2))
    e[:40] = 1e4                 # 1 % d'aberrants : l'écart-type robuste n'en tient pas compte
    assert fu.ecart_type_robuste(e) == pytest.approx([2, 2], rel=0.1)


def test_filtre_fixation_moyenne_ponderee():
    rng = np.random.default_rng(1)
    f = filtre(sys_v2=2.0, sys_m=1.0)
    for k in range(60):
        r = f.update(k / 30, [0.0, 0.0] + rng.normal(0, 0.1, 2), [1.0, 1.0] + rng.normal(0, 0.1, 2))
    # poids v2 = 1 / (4 + 1) une fois le bruit moyenné ; aucune saccade, aucun biais suivi au-delà du bruit
    assert f.poids() == pytest.approx([0.2, 0.2], abs=0.01)
    assert r == pytest.approx([0.8, 0.8], abs=0.1)
    assert f.saccades == 0


def test_filtre_reseau_une_image_sur_n_garde_son_poids():
    rng = np.random.default_rng(2)
    poids = []
    for n in (1, 3, 5):
        f = filtre(sys_v2=2.0, sys_m=1.0, bruit_v2=0.3, bruit_m=0.3, corriger_biais=False)
        for k in range(45):
            f.update(k / 30, rng.normal(0, 0.3, 2), (1 + rng.normal(0, 0.3, 2)) if k % n == 0 else None)
        poids.append(f.poids()[0])
    assert max(poids) - min(poids) < 0.02     # le bruit se moyenne ; l'erreur systématique, non


def test_filtre_saccade_du_modele_suivie_tout_de_suite():
    f = filtre(bruit_v2=0.05, bruit_m=0.05)
    for k in range(20):
        f.update(k / 30, [0.0, 0.0], [0.0, 0.0])
    r = f.update(20 / 30, [5.0, 5.0], [5.0, 5.0])
    assert r == pytest.approx([5, 5]) and f.saccades == 1


def test_filtre_v2_aberrante_ignoree_si_le_modele_ne_bouge_pas():
    f = filtre(bruit_v2=0.05, bruit_m=0.05)
    for k in range(20):
        f.update(k / 30, [0.0, 0.0], [0.0, 0.0])
    r = f.update(20 / 30, [50.0, 0.0], [0.0, 0.0])
    assert r == pytest.approx([0, 0], abs=1e-6) and f.saccades == 0


def test_filtre_saut_de_la_v2_seule_confirme_par_l_image_suivante():
    f = filtre(bruit_v2=0.05, bruit_m=0.05)
    for k in range(20):
        f.update(k / 30, [0.0, 0.0], [0.0, 0.0])
    # image aberrante isolée (pas de réseau) : rien ne bouge
    assert f.update(20 / 30, [50.0, 0.0]) == pytest.approx([0, 0], abs=1e-6)
    assert f.update(21 / 30, [0.0, 0.0]) == pytest.approx([0, 0], abs=1e-6)
    # vraie saccade : deux images au même endroit -> le regard suit, une image de retard
    assert f.update(22 / 30, [5.0, 5.0]) == pytest.approx([0, 0], abs=1e-6)
    assert f.update(23 / 30, [5.0, 5.0]) == pytest.approx([5, 5])
    assert f.saccades == 1
    # le réseau arrive ensuite et corrige, avec son poids
    r = f.update(24 / 30, [5.0, 5.0], [6.0, 6.0])
    assert 5.0 < r[0] < 6.0


def test_filtre_corrige_le_biais_lent_de_la_v2():
    """La v2 dérive de 1 unité par minute ; le modèle, juste, n'arrive qu'une image sur 3."""
    rng = np.random.default_rng(3)
    erreurs = {}
    for corriger in (True, False):
        f = filtre(sys_v2=0.5, sys_m=0.5, bruit_v2=0.05, bruit_m=0.05, corriger_biais=corriger)
        e = []
        for k in range(30 * 120):
            t = k / 30
            v = np.array([0.0, t / 60]) + rng.normal(0, 0.05, 2)
            m = rng.normal(0, 0.05, 2) if k % 3 == 0 else None
            r = f.update(t, v, m)
            if t > 60:
                e.append(abs(r[1]))
        erreurs[corriger] = np.mean(e)
    assert erreurs[True] < 0.6 * erreurs[False]
    assert erreurs[True] < 0.25


def test_filtre_une_seule_source_et_rien_au_debut():
    f = fu.FiltreFusion({"modele": UN}, {"modele": UN})
    assert f.update(0.0, [1.0, 1.0], None) is None      # la v2 n'est pas une source de ce filtre
    assert f.update(0.1, None, [2.0, 3.0]) == pytest.approx([2, 3])
    assert f.update(0.2, None, [np.nan, 0.0]) == pytest.approx([2, 3])   # mesure invalide : regard gardé
    assert f.poids() is None
    with pytest.raises(ValueError):
        fu.FiltreFusion({}, {})


def test_evaluer_trace_fusion_meilleure_que_chaque_source():
    rng = np.random.default_rng(4)
    t, cible, pv, pm = [], [], [], []
    for j, c in enumerate(rng.uniform(0, 1000, (30, 2))):
        ev, em = rng.normal(0, 40, 2), rng.normal(0, 40, 2)      # erreurs systématiques indépendantes
        for k in range(30):
            t.append(len(t) / 30)
            cible.append(c)
            pv.append(c + ev + rng.normal(0, 5, 2))
            pm.append(c + em + rng.normal(0, 5, 2))
    sys = {"v2": np.full(2, 40.0), "modele": np.full(2, 40.0)}
    bruit = {"v2": np.full(2, 5.0), "modele": np.full(2, 5.0)}
    r = bf.evaluer_trace(t, cible, pv, pm, n_reseau=3, sys=sys, bruit=bruit, px_par_degre=40.0)
    fus = r["fusion"]["x_px"] + r["fusion"]["y_px"]
    assert fus < 0.85 * (r["v2 filtrée"]["x_px"] + r["v2 filtrée"]["y_px"])
    assert fus < 0.85 * (r["modèle filtré"]["x_px"] + r["modèle filtré"]["y_px"])
    assert r["fusion"]["h_deg"] == pytest.approx(r["fusion"]["x_px"] / 40)


def _session_synthetique(rng, n=12):
    """Session de banc : écran de 1000 × 800 px de 250 × 200 mm, plan z = 0, visage à 500 mm."""
    ecran = {"taille_px": (1000.0, 800.0), "taille_mm": (250.0, 200.0), "R": np.eye(3), "t": np.zeros(3)}
    cibles = rng.uniform(100, 700, (n, 2))
    lignes = [{"ecran": ecran, "regard_3d": (np.array([125.0, 100.0, -500.0]), np.array([c[0] / 4, c[1] / 4, 0.0]))}
              for c in cibles]
    return {"lignes": lignes, "cibles": cibles,
            "pred": {"v2": cibles + rng.normal(0, 30, (n, 2)), "modele": cibles + rng.normal(0, 20, (n, 2))},
            "bruit": rng.normal(0, 3, (50, 2, 2))}


def test_sequence_construite_et_rejeu():
    rng = np.random.default_rng(5)
    s = _session_synthetique(rng)
    seq = bf.construire_sequence(s, np.random.default_rng(0), derive_deg_min=6.0)
    assert seq["t"][-1] >= bf.DUREE_SEQUENCE * 0.8
    assert np.all(np.diff(seq["t"]) > 0) and seq["v2"].shape == seq["modele"].shape == (len(seq["t"]), 2)
    # la dérive tire la v2 vers le haut de l'écran, pas le modèle
    fin = seq["fix"] == seq["fix"][-1]
    i = seq["ordre"][seq["fix"][-1]]
    assert np.mean(seq["v2"][fin, 1] - s["pred"]["v2"][i, 1]) < -50
    assert abs(np.mean(seq["modele"][fin, 1] - s["pred"]["modele"][i, 1])) < 5
    # modèle brut une image sur 3 : maintenu entre deux estimations
    p = bf.rejouer(seq, None, n_reseau=3, phase=1, sources=("modele",))
    assert np.isnan(p[0]).all() and np.array_equal(p[2], p[3])
    m = bf.metriques_sequence(s, seq, p)
    assert m["transition_deg"] > m["tot_deg"] > 0


def test_erreurs_deg_et_px_par_degre():
    s = _session_synthetique(np.random.default_rng(6), n=1)
    l = s["lignes"][0]
    cible_px = np.array([l["regard_3d"][1][0] * 4, l["regard_3d"][1][1] * 4])
    dh, dv = bf.erreurs_deg(l, cible_px[None])
    assert dh == pytest.approx([0], abs=1e-9) and dv == pytest.approx([0], abs=1e-9)
    k = bf.px_par_degre_vertical(l)
    dh, dv = bf.erreurs_deg(l, (cible_px + [0, k])[None])
    assert abs(dv[0]) == pytest.approx(1.0, abs=0.1)
