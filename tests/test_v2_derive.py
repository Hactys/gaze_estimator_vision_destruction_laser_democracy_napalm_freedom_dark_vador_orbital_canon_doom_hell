"""Tracker v2 : entrée `bv`, contrôle de dérive en fin de calibration, mise en place de la recalibration
au clic, guidage de la phase « tête en mouvement », `diag` et `echantillons_calibration()`.

Mêmes outils que test_v2_geometrie (tête synthétique projetée avec une caméra sténopé, horloge simulée) :
aucune caméra, aucune donnée réelle, graines fixes."""
import json
import math
import random
from types import SimpleNamespace

import pytest

pytest.importorskip("mediapipe")
import numpy as np  # noqa: E402

from eyetracker import utils, utils_v2 as v2  # noqa: E402
from eyetracker.utils import ErreurCalibration, ecrire_calibration, lire_calibration  # noqa: E402
# fixtures et outils partagés avec les tests de géométrie
from test_v2_geometrie import (DT, PH, PW, ajouter_clics, calibre, cam, horloge, regarder, scene,  # noqa: E402,F401
                               tete, tracker_calibre, vider_commandes)


def calibrer(scene, tmp_path, monkeypatch, derive=(0.0, 0.0), **kw):
    """Fait passer un tracker v2 par toute la calibration et le contrôle ; retourne le tracker."""
    monkeypatch.setattr(random, "shuffle", lambda x: None)
    scene.derive = derive
    t = scene.nouveau(calibration_file=tmp_path / "calibration_v2.npz", **kw)
    t.taille_ecran = (1920, 1080)
    t.start_calibration()
    for _ in range(4000):
        scene.avancer(t)
        if not t.calibrating:
            break
    assert not t.calibrating
    return t


def feats_fixes(**kw):
    """Vecteur de features [fx, fy, fl, bv, ap, yaw, pitch, hx, hy, hs] aux valeurs reconnaissables."""
    v = dict(fl=0.11, bv=0.33, ap=0.41)
    v.update(kw)
    return np.array([0.0, 0.0, v["fl"], v["bv"], v["ap"], 0.0, 0.0, 0.5, 0.5, 0.2])


# --- A2 : la vraie bv ---------------------------------------------------------------------------------
def test_la_vraie_bv_est_utilisee_partout(scene, calibre, monkeypatch):
    monkeypatch.setattr(v2, "extract_features", lambda result, w, h: (feats_fixes(), 0.0))
    # calibration : l'échantillon porte feats[3] (bv) et feats[4] (ap), pas feats[2] (fl)
    t = scene.nouveau()
    t.start_calibration()
    scene.avancer(t, int((v2.CAL_SETTLE_S + 0.4) / DT))            # jusqu'en phase de collecte
    assert t.cal.cur and all(c[1] == 0.33 and c[2] == 0.41 for c in t.cal.cur)
    # prédiction et mémoire de la recalibration : feats[3] aussi
    t2 = scene.nouveau()
    t2.cam = v2.Camera(PW, PH)
    t2.head, t2.model = v2.HeadModel(calibre[1][0].pts, calibre[1][0].eyes, t2.cam), calibre[1][1]
    t2.base_model = t2.model
    vus = []
    predict = t2.model.predict
    t2.model.predict = lambda obs: vus.append(obs["bv"].copy()) or predict(obs)
    scene.avancer(t2, 3)
    assert vus and all(np.all(b == 0.33) for b in vus)
    assert t2._recent and all(bv == 0.33 for _, _, bv in t2._recent)


def ecrire_v2(chemin, **plus):
    rng = np.random.default_rng(4)
    ecrire_calibration(chemin, "v2", 0, (640, 480), pts=rng.normal(size=(len(v2.RIGID_IDX), 3)),
                       eyes=rng.normal(size=(2, 3)), f_ratio=0.9, params=np.zeros(v2.N_PARAMS), **plus)


def test_ancienne_calibration_v2_refusee_et_v1_intacte(faux_tracker, tmp_path):
    ancien = tmp_path / "ancien.npz"
    ecrire_v2(ancien)                                  # fichier d'avant la correction : pas de bv_index
    t = faux_tracker("v2")
    with pytest.raises(ErreurCalibration, match="autre version"):
        t.load_calibration(ancien)
    assert not t.calibrated
    faux = tmp_path / "fl.npz"
    ecrire_v2(faux, bv_index=np.array(2))              # lisait fl (feats[2])
    with pytest.raises(ErreurCalibration, match="autre version"):
        t.load_calibration(faux)
    sans_ap = tmp_path / "sans_ap.npz"
    ecrire_v2(sans_ap, bv_index=np.array(v2.BV_INDEX))   # d'avant le terme d'ouverture : pas de ap_ref
    with pytest.raises(ErreurCalibration, match="autre version"):
        t.load_calibration(sans_ap)
    bon = tmp_path / "bon.npz"
    ecrire_v2(bon, bv_index=np.array(v2.BV_INDEX), ap_ref=np.array(0.3))
    t.load_calibration(bon)
    assert t.calibrated and v2.BV_INDEX == 3
    # la v1 n'est pas touchée : même format de fichier, même version
    assert utils.CALIBRATION_FORMAT == 1
    ecrire_calibration(tmp_path / "v1.npz", "v1", 0, (640, 480), a=np.arange(3))
    assert lire_calibration(tmp_path / "v1.npz", "v1", 0, (640, 480))["a"].tolist() == [0, 1, 2]


def test_sauvegarde_v2_contient_bv_index(scene, calibre, tmp_path):
    t = scene.nouveau()
    t.cam = v2.Camera(PW, PH)
    t.head = v2.HeadModel(calibre[1][0].pts, calibre[1][0].eyes, t.cam)
    t.model = t.base_model = calibre[1][1]
    t._save_now(tmp_path / "c.npz")
    assert int(lire_calibration(tmp_path / "c.npz", "v2", 0, t.resolution)["bv_index"]) == 3
    scene.nouveau().load_calibration(tmp_path / "c.npz")


# --- diag ---------------------------------------------------------------------------------------------
def test_diag(scene, calibre, monkeypatch):
    t = scene.nouveau()
    assert t.diag is None
    scene.avancer(t)                                   # pas de modèle : angles indisponibles
    assert t.diag is None or t.diag["theta"] is None
    monkeypatch.setattr(v2, "extract_features", lambda result, w, h: (feats_fixes(), 0.0))
    scene.avancer(t)
    d = t.diag
    assert (d["ap"], d["fl"], d["bv"]) == (0.41, 0.11, 0.33)
    assert isinstance(d["lum"], float) and d["theta"] is None and d["phi"] is None
    t.cam = v2.Camera(PW, PH)
    t.head, t.model = v2.HeadModel(calibre[1][0].pts, calibre[1][0].eyes, t.cam), calibre[1][1]
    scene.avancer(t)
    d2 = t.diag
    assert d2 is not d                                 # remplacé d'un bloc, jamais muté
    assert d["theta"] is None                          # l'ancien dict n'a pas changé
    assert all(isinstance(d2[k], float) for k in ("ap", "fl", "bv", "lum", "theta", "phi"))
    t.landmarker.detect_for_video = lambda image, ts: SimpleNamespace(
        face_landmarks=[], face_blendshapes=[], facial_transformation_matrixes=[])
    scene.avancer(t)
    assert t.diag is None                              # pas de visage


# --- A3 : contrôle de dérive --------------------------------------------------------------------------
def test_controle_derive_biais_et_reprises(monkeypatch):
    ctrl = v2.ControleDerive()
    assert ctrl.pause and ctrl.target is None and not ctrl.done
    ctrl.update(100.0, None)
    ctrl.update(100.0 + v2.CTRL_PAUSE_S - 0.1, None)
    assert ctrl.pause
    ctrl.update(100.0 + v2.CTRL_PAUSE_S, None)
    assert ctrl.idx == 0 and ctrl.target == v2.CTRL_TARGETS[0]
    ctrl.cur = [(None, 0.0)] * 3
    ctrl.update(ctrl.t0 + v2.CTRL_SETTLE_S + v2.CTRL_COLLECT_S + 0.01, None)   # trop peu d'images : cible refaite
    assert ctrl.idx == 0 and ctrl.retries == 1 and ctrl.cur == []
    for _ in range(2):
        ctrl.update(ctrl.t0 + v2.CTRL_SETTLE_S + v2.CTRL_COLLECT_S + 0.01, None)
    assert ctrl.idx == 1 and not ctrl.resultats                          # ratée 3 fois : ignorée
    # biais = moyenne, sur les cibles mesurées, de (prédiction moyenne - cible)
    monkeypatch.setattr(v2, "stack_obs", lambda obs, bvs: {"n": len(obs)})
    modele = SimpleNamespace(predict=lambda o: np.tile([0.5, 0.7], (o["n"], 1)))
    ctrl.resultats = [((0.5, 0.5), [("o", 0.0)] * 4), ((0.5, 0.8), [("o", 0.0)] * 4)]
    assert ctrl.biais(modele) == pytest.approx((0.0, 0.05))
    assert v2.ControleDerive().biais(modele) is None


def test_controle_sans_derive(scene, tmp_path, monkeypatch):
    t = calibrer(scene, tmp_path, monkeypatch)
    c = t.controle_calibration
    assert c is not None and c["depasse"] is False and c["en_pixels"] is True
    assert c["norme_px"] < 5.0 and c["seuil_px"] == pytest.approx(0.07 * 1080)
    json.dumps(c)                                      # sérialisable
    assert not t.calibration_a_refaire and "ATTENTION" not in t.status
    assert t.message_calibration.startswith("Calibration terminée ·")
    assert t.calibrated and (tmp_path / "calibration_v2.npz").exists()
    assert t._fin_calibration is not None
    t.start_calibration()                              # une nouvelle calibration efface le résultat
    scene.avancer(t)
    assert t.controle_calibration is None and t.ctrl is None


def test_controle_avec_derive_vers_le_haut(scene, tmp_path, monkeypatch):
    t = calibrer(scene, tmp_path, monkeypatch, derive=(0.0, -0.2))
    c = t.controle_calibration
    assert c["depasse"] is True
    assert c["biais_px"][1] == pytest.approx(-0.2 * 1080, abs=15) and abs(c["biais_px"][0]) < 15
    assert c["norme_px"] > c["seuil_px"]
    assert t.calibrated and t.calibration_a_refaire        # gardée, mais à refaire
    assert "le regard s'est décalé depuis la calibration" in t.message_calibration
    assert "px vers le haut" in t.message_calibration and "recommence (C)" in t.message_calibration
    assert "ATTENTION" in t.status
    assert (tmp_path / "calibration_v2.npz").exists()      # sauvegardée quand même
    json.dumps(c)


def test_controle_derive_vers_le_bas_en_degres(scene, tmp_path, monkeypatch):
    """Avec la taille physique de l'écran et la distance : seuil de 1,5°, dans le même repère en px."""
    monkeypatch.setattr(random, "shuffle", lambda x: None)
    scene.derive = (0.0, 0.1)
    t = scene.nouveau()
    t.taille_ecran, t.largeur_ecran_cm = (1920, 1080), 34.0
    t.start_calibration()
    for _ in range(4000):
        scene.avancer(t)
        if not t.calibrating:
            break
    c = t.controle_calibration
    seuil = math.tan(math.radians(1.5)) * t.distance_calibration / 34.0 * 1920
    assert c["seuil_px"] == pytest.approx(seuil) and c["biais_px"][1] > 0
    assert c["depasse"] == (c["norme_px"] > seuil)
    assert ("px vers le bas" in t.message_calibration) == c["depasse"]


def test_controle_pause_et_cibles_dans_l_etat(scene, tmp_path, monkeypatch):
    monkeypatch.setattr(random, "shuffle", lambda x: None)
    t = scene.nouveau()
    t.start_calibration()
    for _ in range(4000):
        scene.avancer(t)
        if t.ctrl is not None:
            break
    assert t.calibrating and t.cal is None and t.calibrated    # le modèle ajusté est déjà installé
    assert t.calibration_hint == "Détends-toi et regarde l'écran normalement"
    cible, frac, collecte, idx, total, consigne, extra = t.calibration_state()
    assert cible is None and not collecte and total == 3 and 0 <= frac < 0.2
    assert 0 < extra["compte"] <= v2.CTRL_PAUSE_S and "Contrôle" in extra["titre"]
    scene.avancer(t, int(v2.CTRL_PAUSE_S / DT) + 5)
    cible, frac, collecte, idx, total, consigne, extra = t.calibration_state()
    assert cible == v2.CTRL_TARGETS[0] and (idx, total) == (1, 3) and "Contrôle 1/3" in extra["titre"]
    assert t.calibration_hint is None
    t.recenter()                                       # sans effet pendant le contrôle
    t.add_calibration_point((0.5, 0.5))
    scene.avancer(t)
    assert len(t.recal_points) == 0 and np.all(t.offset == 0)


@pytest.mark.parametrize("moment", ["pause", "cible"])
def test_echap_pendant_le_controle_garde_le_modele(scene, tmp_path, monkeypatch, moment):
    monkeypatch.setattr(random, "shuffle", lambda x: None)
    t = scene.nouveau(calibration_file=tmp_path / "c.npz")
    t.start_calibration()
    for _ in range(4000):
        scene.avancer(t)
        if t.ctrl is not None:
            break
    if moment == "cible":
        scene.avancer(t, int(v2.CTRL_PAUSE_S / DT) + 30)
        assert t.ctrl is not None and not t.ctrl.pause
    modele, message = t.model, t.message_calibration
    t.cancel_calibration()
    scene.avancer(t)
    assert not t.calibrating and t.calibrated and t.model is modele
    assert t.controle_calibration is None and t.message_calibration == message
    assert t.message_calibration.startswith("Calibration terminée")
    assert (tmp_path / "c.npz").exists() and t._fin_calibration is not None


def test_controle_desactive(scene, tmp_path, monkeypatch):
    t = calibrer(scene, tmp_path, monkeypatch, controle_calibration=False)
    assert t.controle_calibration is None and t.calibrated and not t.calibration_a_refaire


# --- A4 : mise en place de la recalibration -----------------------------------------------------------
@pytest.mark.parametrize("debut, attendu", [(110.0, 3.0), (200.0, 1.0)])
def test_mise_en_place_pese_plus_juste_apres_la_calibration(tracker_calibre, tete, cam, debut, attendu):
    t = tracker_calibre
    t.recal_mise_en_place_s, t.recal_mise_en_place_facteur = 30.0, 3.0
    t._fin_calibration = 100.0
    ajouter_clics(t, tete, cam, [(0.3, 0.3)], np.zeros(2), t0=debut)     # clic à ~ debut + 0,4 s
    assert t.recal_points[-1][2] == pytest.approx(attendu)


def test_mise_en_place_poids_du_clic_multiplie(tracker_calibre, tete, cam):
    t = tracker_calibre
    t.recal_mise_en_place_s, t.recal_mise_en_place_facteur = 30.0, 0.5
    t._fin_calibration = 100.0
    for k in range(10):
        o = t.head.observe(regarder(tete, (0.3, 0.3), cam, 3 * math.sin(k)))
        t._recent.append((110.0 + 0.04 * k, o, 0.0))
    t.add_calibration_point((0.3, 0.3), t=110.4, poids=0.8)
    vider_commandes(t)
    assert t.recal_points[-1][2] == pytest.approx(0.4)


@pytest.mark.parametrize("reglage", [{}, {"recal_mise_en_place_facteur": 5.0}, {"recal_mise_en_place_s": 30.0}])
def test_mise_en_place_inerte_avec_les_valeurs_par_defaut(faux_tracker, calibre, tete, cam, reglage):
    """Durée nulle ou facteur 1 : strictement inchangé, même juste après la calibration."""
    t = faux_tracker("v2")
    assert (t.recal_mise_en_place_s, t.recal_mise_en_place_facteur) == (0.0, 1.0)
    for k, v in reglage.items():
        setattr(t, k, v)
    t.cam = v2.Camera(640, 480)
    t.head, model = calibre[1][:2]
    t.model = t.base_model = v2.GeoGazeModel(model.p.copy())
    t._fin_calibration = 100.0
    ajouter_clics(t, tete, cam, [(0.3, 0.3)], np.zeros(2), t0=105.0)
    attendu = 5.0 if reglage.get("recal_mise_en_place_facteur") and reglage.get("recal_mise_en_place_s") else 1.0
    assert t.recal_points[-1][2] == attendu
    t.close()


def test_mise_en_place_apres_chargement(faux_tracker, tmp_path):
    t = faux_tracker("v2", recal_mise_en_place_s=20.0, recal_mise_en_place_facteur=2.0)
    assert (t.recal_mise_en_place_s, t.recal_mise_en_place_facteur) == (20.0, 2.0)
    assert t._fin_calibration is None and t.controle_calibration_actif is True
    ecrire_v2(tmp_path / "c.npz", bv_index=np.array(v2.BV_INDEX), ap_ref=np.array(0.3))
    t.load_calibration(tmp_path / "c.npz")
    assert t._fin_calibration is not None


# --- echantillons_calibration -------------------------------------------------------------------------
def test_echantillons_calibration(scene, tmp_path, monkeypatch):
    t = scene.nouveau()
    assert t.echantillons_calibration() is None
    t = calibrer(scene, tmp_path, monkeypatch)
    e = t.echantillons_calibration()
    n = len(e["bv"])
    assert n > 500
    for cle in ("landmarks", "indices", "bv", "cible", "groupe", "type", "yaw", "pitch", "dist", "ap"):
        assert cle in e
    assert e["landmarks"].shape == (n, len(v2.LANDMARKS_UTILES), 3)
    assert set(v2.RIGID_IDX) | {v2.IRIS_A, v2.IRIS_B} <= set(e["indices"].tolist())
    assert e["cible"].shape == (n, 2) and set(e["type"].tolist()) == {"fix", "head"}
    for cle in ("groupe", "yaw", "pitch", "dist", "ap"):
        assert e[cle].shape == (n,)
    assert np.all(np.isfinite(e["ap"])) and np.all(e["ap"] > 0)
    assert e["dist"].mean() == pytest.approx(51.0, abs=1.5)
    assert e["yaw"][e["type"] == "head"].std() > e["yaw"][e["type"] == "fix"].std()   # la tête a bougé
    np.savez_compressed(tmp_path / "echantillons.npz", **e)                           # exportable tel quel
    with np.load(tmp_path / "echantillons.npz", allow_pickle=False) as d:
        assert d["bv"].shape == (n,)
    # reste disponible après la fin de la calibration et un chargement
    t.start_calibration()
    scene.avancer(t)
    assert t.echantillons_calibration() is e


# --- A7 : guidage de la phase « tête en mouvement » ---------------------------------------------------
def test_consigne_tete_alterne_toutes_les_1_5_s():
    cal = v2.Calibration3D()
    assert cal.consigne_tete(5.0) == v2.CAL_HEAD_CONSIGNES[0]          # phase pas commencée
    cal.t_head0 = 10.0
    vues = [cal.consigne_tete(10.0 + k * v2.CAL_HEAD_CONSIGNE_S + 0.05) for k in range(7)]
    assert vues == list(v2.CAL_HEAD_CONSIGNES) * 2 + [v2.CAL_HEAD_CONSIGNES[0]]
    assert len(set(v2.CAL_HEAD_CONSIGNES)) == 3
    cal.idx = 16
    cal._announce(42.0)
    assert cal.t_head0 == 42.0


def test_jauges_phase_2(tete, cam):
    cal = v2.Calibration3D()
    assert cal.jauges() is None and cal.amplitude() is None            # phase 1 : rien
    random.seed(0)
    rng = np.random.default_rng(1)
    t, maxi = 0.0, np.zeros(3)
    vues = []
    while not cal.done:
        sd_deg, sd_cm = (3.0, 1.0) if cal.kind == "head" else (0.3, 0.1)
        lmk = regarder(tete, cal.target, cam, *rng.normal(0, sd_deg, 2), rng.normal(0, sd_cm, 3))
        cal.update(t, (lmk, 0.0, 0.4), cam)
        t += DT
        if cal.kind == "head" and not cal.done:
            vues.append(cal.jauges())
            maxi = np.maximum(maxi, cal.amplitude() or (0, 0, 0))
        elif not cal.done:
            assert cal.jauges() is None
    assert cal.head_prov is not False and cal.head_prov is not None
    nom, val, seuil, unite = vues[-1][0]
    assert [j[0] for j in vues[-1]] == ["gauche-droite", "haut-bas", "avant-arrière"]
    assert [j[2] for j in vues[-1]] == [v2.CAL_HEAD_MIN_SD_DEG, v2.CAL_HEAD_MIN_SD_DEG, v2.CAL_HEAD_MIN_SD_CM]
    assert [j[3] for j in vues[-1]] == ["°", "°", "cm"]
    # écarts-types simulés : 3° et 3° en yaw / pitch, 1 cm en distance : les jauges atteignent leur seuil
    assert maxi[0] > v2.CAL_HEAD_MIN_SD_DEG and maxi[1] > v2.CAL_HEAD_MIN_SD_DEG and maxi[2] > v2.CAL_HEAD_MIN_SD_CM
    assert len(cal.aps) == len(cal.samples) and np.all(np.array(cal.aps) == 0.4)


def test_jauges_dans_l_etat_du_tracker(scene):
    t = scene.nouveau()
    t.start_calibration()
    scene.avancer(t)
    assert t.calibration_state()[6] == {}                              # phase 1 : pas de jauges
    t.cal.idx, t.cal.t0 = 16, v2.time.monotonic()
    extra = t.calibration_state()[6]
    assert [j[0] for j in extra["jauges"]] == ["gauche-droite", "haut-bas", "avant-arrière"]
    assert all(j[1] == 0.0 for j in extra["jauges"])                   # pas encore d'amplitude mesurée


# --- dessin (pygame, affichage factice) -------------------------------------------------------------
@pytest.fixture
def rendu(monkeypatch):
    pygame = pytest.importorskip("pygame")
    from eyetracker import config
    from eyetracker.interface import Rendu
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    pygame.init()
    r = Rendu(config.valider({"ecran": {"animations": False}}, "config.yaml"))
    r.construire(pygame.display.set_mode((800, 480)))
    yield r
    pygame.quit()


@pytest.mark.parametrize("etat", [
    (None, 0.3, False, 0, 3, (), {"titre": "Contrôle", "compte": 7.2}),                      # pause
    ((0.25, 0.8), 0.5, True, 2, 3, (), {"titre": "Contrôle 2/3"}),                            # cible de contrôle
    ((0.5, 0.5), 0.5, True, 17, 19, (), {"jauges": [("gauche-droite", 3.0, 2.0, "°"), ("haut-bas", 0.5, 2.0, "°"),
                                                       ("avant-arrière", 0.0, 0.5, "cm")]}),   # jauges
    ((0.9, 0.9), 0.5, True, 19, 19, (), {"jauges": [("gauche-droite", 0.0, 2.0, "°")] * 3}),   # près du bord
    ((0.5, 0.5), 0.3, True, 1, 9),                                                            # ancien format
])
def test_dessiner_calibration_pause_controle_et_jauges(rendu, etat):
    rendu.dessiner_calibration(etat)
    assert rendu.tout and rendu.anim is None


# --- regard brut exposé pour la détection de fixations ------------------------------------------------
def test_regard_brut_expose_une_fois_par_image(scene, calibre):
    t = scene.nouveau()
    assert t.regard_brut is None
    t.cam = v2.Camera(PW, PH)
    t.head, t.model = v2.HeadModel(calibre[1][0].pts, calibre[1][0].eyes, t.cam), calibre[1][1]
    t.base_model = t.model
    scene.avancer(t, 5)
    tb, brut = t.regard_brut
    assert tb == t.t_capture
    np.testing.assert_allclose(brut, t.raw_hist[-1] + t.offset)     # avant le filtre One Euro
