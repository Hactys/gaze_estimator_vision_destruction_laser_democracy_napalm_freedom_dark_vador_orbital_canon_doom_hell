"""Rejeu d'une passation v2 avec un autre modèle (banc/rejeu_modele.py), sur une passation synthétique :
tête 3D de test_v2_geometrie, calibration complète, puis une phase de fixations « enregistrée » avec le
modèle de la calibration. Le rejeu doit retrouver le regard enregistré quand le modèle réajusté est le
même, quelle que soit la reconstruction (landmarks, pose, approchée)."""
import json
import math
import random

import numpy as np
import pytest

pytest.importorskip("mediapipe")

from eyetracker import utils_v2 as v2  # noqa: E402
from eyetracker.banc import analyse, protocole, rejeu_modele  # noqa: E402
from eyetracker.banc import simulation as sim  # noqa: E402
from eyetracker.utils import ecrire_calibration  # noqa: E402

import test_v2_geometrie as g  # noqa: E402

W, H = 1800, 1080          # fenêtre de 30 x 18 cm (test_v2_geometrie.ecran), pixels carrés
LARGEUR_CM = 30.0
DISP = {"grille": [2, 2], "largeur_bandes": 12, "zone_morte": {"largeur": 30, "hauteur": 40, "aplatissement_haut": 0}}
FPS = 15.0


def passation_synthetique(dossier, landmarks=True, colonnes_pose=True):
    """Écrit une passation v2 complète (calibration, échantillons, mesures, session) dans `dossier`."""
    tete, cam = g.forme_tete(np.random.default_rng(0)), v2.Camera(g.W, g.H)
    etat = random.getstate()
    random.seed(3)
    try:
        cal = g.remplir(v2.Calibration3D(), tete, np.random.default_rng(4), cam)
    finally:
        random.setstate(etat)
    head, modele, *_ = cal.fit(cam)
    ecrire_calibration(dossier / "calibration.npz", "v2", 0, (g.W, g.H), pts=head.pts, eyes=head.eyes,
                       f_ratio=cam.f / cam.w, params=modele.p, ap_ref=modele.ap_ref, bv_index=np.array(v2.BV_INDEX))
    np.savez_compressed(dossier / "echantillons_calibration.npz", **cal.echantillons)

    phases = [p for p in protocole.construire(W, H, DISP, 2.0, graine=1) if p.nom == "fixation"]
    rng = np.random.default_rng(5)
    lignes, lmks, t, prec = [], [], 10.0, None
    for e in phases[0].essais:
        e.debut = t
        while t < e.debut + e.duree:
            # la tête s'affaisse lentement (jusqu'à 1 cm) et tourne un peu
            dec = (0.0, min(1.0, (t - 10.0) / 30.0), 0.0)
            lmk = g.regarder(tete, e.cible, cam, *rng.normal(0, 1.0, 2), dec)
            obs = head.observe(lmk)
            yaw, pitch, roll = v2.euler_deg(obs["R"])
            diag = {"ap": 0.3, "fl": 0.0, "bv": 0.0, "lum": 100.0, "theta": float(obs["ang"][0]),
                    "phi": float(obs["ang"][1]), "ox": float(obs["O"][0]), "oy": float(obs["O"][1]), "roll": roll}
            if not colonnes_pose:
                diag.update(ox=None, oy=None, roll=None)
            brut = modele.predict(v2.stack_obs([obs], [0.0], [0.3]))[0]
            # le regard brut d'une ligne est celui de l'image précédente (tampon d'une image)
            regard = prec[1] if prec is not None else None
            lignes.append(sim.ligne(t, "fixation", e.index, regard is not None, regard, regard,
                                    (yaw, pitch, roll, float(obs["O"][2])),
                                    t_capture=prec[0] if prec is not None else None, t_sortie=t, diag=diag))
            lmks.append((t, lmk[v2.LANDMARKS_UTILES]))
            prec = (t, brut)
            t += 1 / FPS
        e.fin = t
    session = protocole.nouvelle_session(phases, W, H, DISP, 2.0, 0.5, "v2", largeur_cm=LARGEUR_CM, graine=1)
    session["phases"] = [dict(nom=ph.nom, titre=ph.titre, consigne=ph.consigne,
                              essais=[e.vers_dict() for e in ph.essais]) for ph in phases]
    analyse.enregistrer(dossier, session, lignes)
    if landmarks:
        ts, lm = zip(*lmks)
        np.savez_compressed(dossier / "landmarks_usage.npz", indices=np.array(v2.LANDMARKS_UTILES),
                            t=np.array(ts), landmarks=np.array(lm, dtype=np.float32),
                            bv=np.zeros(len(ts)), ap=np.full(len(ts), 0.3))
    return dossier


@pytest.fixture(scope="module")
def dossiers(tmp_path_factory):
    racine = tmp_path_factory.mktemp("rejeu")
    out = {}
    for nom, kw in (("landmarks", {}), ("pose", dict(landmarks=False)),
                    ("approchée", dict(landmarks=False, colonnes_pose=False))):
        d = racine / nom
        d.mkdir()
        out[nom] = passation_synthetique(d, **kw)
    return out


# --- outils -------------------------------------------------------------------------------------------
def test_params_actuels_convertit_l_ancienne_disposition():
    ancien = np.arange(23, dtype=float)
    q = rejeu_modele.params_actuels(ancien)
    assert len(q) == v2.N_PARAMS
    np.testing.assert_array_equal(q[:13], ancien[:13])
    assert q[13] == 0.0 and q[21] == 0.0                       # coefficients d'ouverture nuls
    np.testing.assert_array_equal(q[14:21], ancien[13:20])
    np.testing.assert_array_equal(q[22:], ancien[20:])
    np.testing.assert_array_equal(rejeu_modele.params_actuels(np.ones(v2.N_PARAMS)), np.ones(v2.N_PARAMS))
    with pytest.raises(rejeu_modele.ErreurRejeu, match="disposition inconnue"):
        rejeu_modele.params_actuels(np.zeros(10))


@pytest.mark.parametrize("yaw, pitch, roll", [(0, 0, 0), (12, -20, 3), (-30, 15, -8), (5, -25, 0.5)])
def test_rotation_par_angles_d_euler(yaw, pitch, roll):
    r = rejeu_modele._r_euler(yaw, pitch, roll)
    np.testing.assert_allclose(v2.euler_deg(r), (yaw, pitch, roll), atol=1e-9)
    np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)


def test_passation_sans_calibration_refusee(tmp_path, dossiers):
    with pytest.raises(rejeu_modele.ErreurRejeu, match="pas une passation"):
        rejeu_modele.rejouer(tmp_path)
    for f in ("session.json", "mesures.csv"):
        (tmp_path / f).write_bytes((dossiers["pose"] / f).read_bytes())
    with pytest.raises(rejeu_modele.ErreurRejeu, match="sans calibration"):
        rejeu_modele.rejouer(tmp_path)


# --- rejeu ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["landmarks", "pose", "approchée"])
def test_le_modele_reajuste_retrouve_le_regard_enregistre(dossiers, mode):
    res = rejeu_modele.rejouer(dossiers[mode], ancrages=(0.0,), ouverture=(False,))
    assert res["mode"] == mode and res["n_images"] > 100
    enr, refait = res["variantes"]
    assert refait["nom"] == "échelle libre, sans terme d'ouverture"
    # même échantillons, même ajustement : le rejeu redonne la passation enregistrée
    assert refait["exactitude"] == pytest.approx(enr["exactitude"], abs=1.0)
    assert refait["pente_y"] == pytest.approx(enr["pente_y"], abs=2.0)
    assert refait["calibration_lopo"][1] < 60     # calibration synthétique précise (px)


def test_ancrage_rapproche_l_echelle_de_la_taille_physique(dossiers):
    res = rejeu_modele.rejouer(dossiers["pose"], ancrages=(0.0, 0.05), ouverture=(False,))
    libre, ancre = res["variantes"][1:]
    assert ancre["nom"].startswith("ancrage d'échelle σ = 0.05")
    ecart = [abs(e - 1) for e in ancre["echelle_sur_physique"]]
    assert max(ecart) < 0.15
    # monde synthétique bien posé : l'ancrage ne dégrade pas l'exactitude
    assert ancre["exactitude"] < libre["exactitude"] + 30
    texte = rejeu_modele.texte(res)
    assert "reconstruction « pose »" in texte and "ancrage d'échelle σ = 0.05" in texte


def test_ligne_de_commande(dossiers, capsys):
    from eyetracker.banc import app
    app.main(["--rejouer-modele", str(dossiers["landmarks"]), "--ancrages", "0", "--sans-ouvrir"])
    sortie = capsys.readouterr().out
    assert "Rejeu du modèle" in sortie
    res = json.loads((dossiers["landmarks"] / "rejeu_modele.json").read_text())
    assert res["mode"] == "landmarks" and len(res["variantes"]) == 3     # enregistré + 2 variantes d'ouverture
    assert all(v["exactitude"] is None or math.isfinite(v["exactitude"]) for v in res["variantes"])


def test_ligne_de_commande_erreurs(tmp_path, capsys):
    from eyetracker.banc import app
    with pytest.raises(SystemExit):
        app.main(["--rejouer-modele", str(tmp_path)])
    assert "Rejeu impossible" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        app.main(["--rejouer-modele", str(tmp_path), "--ancrages", "-1"])
    with pytest.raises(SystemExit):
        app.main(["--rejouer-modele", str(tmp_path), "--ancrages", "a,b"])
