"""Intégration des améliorations v2.1 : les vrais trackers v1 et v2, construits par main.creer_tracker
à partir de la configuration livrée, acceptent les nouveaux réglages et exposent la même interface
(diag, echantillons_calibration, controle_calibration, save_calibration) que le banc utilise."""
from types import SimpleNamespace

import pytest

from eyetracker import config, main
from eyetracker.banc import app as banc_app
from eyetracker.chemins import DOSSIER_CONFIG


@pytest.fixture
def avance():
    return config.charger(config.chercher(DOSSIER_CONFIG)).avance


@pytest.mark.parametrize("v2", [False, True])
def test_vrai_tracker_accepte_les_nouveaux_reglages(faux_tracker, avance, v2):
    t = main.creer_tracker(avance, v2)
    assert t.recal_mise_en_place_s == avance.recalibration_mise_en_place
    assert t.recal_mise_en_place_facteur == avance.recalibration_mise_en_place_facteur
    assert t.controle_calibration_actif == avance.controle_calibration
    assert t.diag is None and t.controle_calibration is None
    assert t.echantillons_calibration() is None
    assert callable(t.save_calibration)


@pytest.mark.parametrize("v2", [False, True])
def test_coupure_verticale_appliquee_aux_deux_trackers(faux_tracker, avance, v2):
    av = SimpleNamespace(**{**vars(avance), "filtre_stabilite_vertical": 0.2, "filtre_stabilite": 0.6})
    t = main.creer_tracker(av, v2)
    main.appliquer_au_tracker(t, av, t.calibration_file)
    t.step()    # la commande s'exécute dans le thread du tracker
    assert [f.min_cutoff for f in t.filters] == [0.6, 0.2]


@pytest.mark.parametrize("v2", [False, True])
def test_changement_de_filtre_passe_par_le_thread_du_tracker(faux_tracker, avance, v2):
    from eyetracker.filtre_regard import FiltreKalman, FiltreSaccade
    t = main.creer_tracker(avance, v2)
    ancien = t.sortie.filtre
    av = SimpleNamespace(**{**vars(avance), "filtre_regard": "saccade", "filtre_stabilite": 0.3,
                            "filtre_stabilite_vertical": 0.1, "filtre_reactivite": 5.0})
    main.appliquer_au_tracker(t, av, t.calibration_file)
    assert t.sortie.filtre is ancien                      # rien n'est modifié depuis la boucle principale
    t.step()
    assert isinstance(t.sortie.filtre, FiltreSaccade) and t.filters is t.sortie.filters
    assert [(f.min_cutoff, f.beta) for f in t.filters] == [(0.3, 5.0), (0.1, 5.0)]   # sur le nouveau filtre
    main.appliquer_au_tracker(t, SimpleNamespace(**{**vars(av), "filtre_regard": "kalman"}), t.calibration_file)
    t.step()
    assert isinstance(t.sortie.filtre, FiltreKalman) and t.filters == ()


@pytest.mark.parametrize("v2", [False, True])
def test_banc_applique_les_reglages_du_filtre(faux_tracker, avance, v2):
    cfg = SimpleNamespace(avance=SimpleNamespace(**{**vars(avance), "filtre_stabilite_vertical": 0.3}))
    args = SimpleNamespace(simulation=False, souris=False, v2=v2)
    t, nom = banc_app._creer_tracker(args, cfg)
    t.step()
    assert nom == ("v2" if v2 else "v1")
    assert t.filters[1].min_cutoff == 0.3


def test_tracker_v2_sans_visage_garde_diag_vide(faux_tracker, avance):
    t = main.creer_tracker(avance, True)
    t.step()
    assert t.diag is None
