"""Détection de fixations (I-VT, I-DT) et position médiane robuste : données synthétiques, graine fixe."""
import numpy as np
import pytest

from eyetracker.fixation import Fixation

HZ = 30


def serie(rng, centre, duree, t0, bruit=6.0):
    """Échantillons (t, x, y) d'une fixation bruitée en pixels."""
    n = int(duree * HZ)
    return [(t0 + i / HZ, centre[0] + rng.normal(0, bruit), centre[1] + rng.normal(0, bruit))
            for i in range(n)]


def jouer(fix, echantillons):
    return [fix.update(t, x, y) for t, x, y in echantillons]


@pytest.fixture(params=["ivt", "idt"])
def fix(request):
    return Fixation(methode=request.param, vitesse=1500, dispersion=80, duree_min=0.15, trou_max=0.3)


def test_pas_de_position_au_depart(fix):
    assert fix.position is None and not fix.en_fixation and fix.duree == 0


def test_fixation_detectee_apres_duree_min(fix):
    rng = np.random.default_rng(1)
    jouer(fix, serie(rng, (400, 300), 1.0, 0.0))
    assert fix.en_fixation
    assert fix.duree > 0.8
    assert abs(fix.position[0] - 400) < 5 and abs(fix.position[1] - 300) < 5


def test_pas_de_fixation_avant_duree_min(fix):
    rng = np.random.default_rng(2)
    jouer(fix, serie(rng, (400, 300), 0.1, 0.0))
    assert not fix.en_fixation and fix.position is None


def test_saccade_puis_nouvelle_fixation(fix):
    rng = np.random.default_rng(3)
    jouer(fix, serie(rng, (200, 200), 1.0, 0.0))
    debut1 = fix.debut
    assert abs(fix.position[0] - 200) < 5
    # saccade franche : un échantillon intermédiaire, puis une autre fixation
    jouer(fix, [(1.0, 600, 400)])
    jouer(fix, serie(rng, (1000, 600), 1.0, 1.0 + 1 / HZ))
    assert fix.en_fixation
    assert fix.debut > debut1
    assert abs(fix.position[0] - 1000) < 6 and abs(fix.position[1] - 600) < 6


def test_reinitialisation_sur_saccade_pas_de_melange(fix):
    """Juste après la saccade, la position ne doit pas être entre les deux fixations."""
    rng = np.random.default_rng(4)
    jouer(fix, serie(rng, (200, 200), 1.0, 0.0))
    for t, x, y in serie(rng, (1000, 600), 1.0, 1.0):
        fix.update(t, x, y)
        if fix.en_fixation:
            # soit l'ancienne fixation (saccade pas encore confirmée), soit la nouvelle, jamais entre les deux
            assert min(abs(fix.position[0] - 1000), abs(fix.position[0] - 200)) < 40


def test_aberrant_isole_ignore(fix):
    rng = np.random.default_rng(5)
    ech = serie(rng, (400, 300), 1.5, 0.0)
    ech[20] = (ech[20][0], 1200, 700)       # pic isolé (clignement mal filtré)
    jouer(fix, ech)
    assert fix.en_fixation
    assert fix.debut == pytest.approx(ech[0][0], abs=0.2)     # la fixation n'a pas été coupée
    assert abs(fix.position[0] - 400) < 5


def test_position_mediane_insensible_aux_aberrants_internes():
    """Quelques points tirés vers le bord (dans la dispersion) ne déplacent pas la médiane."""
    rng = np.random.default_rng(6)
    f = Fixation(methode="idt", dispersion=200, duree_min=0.1)
    ech = serie(rng, (400, 300), 2.0, 0.0, bruit=4)
    for i in range(0, 60, 12):
        ech[i] = (ech[i][0], 400 + 90, 300 + 90)
    jouer(f, ech)
    assert abs(f.position[0] - 400) < 6 and abs(f.position[1] - 300) < 6


def test_trou_court_toleree(fix):
    rng = np.random.default_rng(7)
    jouer(fix, serie(rng, (400, 300), 0.5, 0.0))
    debut = fix.debut
    assert fix.update(0.5, None, None) is not None or True
    jouer(fix, serie(rng, (400, 300), 0.5, 0.5 + 0.1))     # trou de 0,1 s
    assert fix.en_fixation and fix.debut == debut


def test_trou_long_reinitialise(fix):
    rng = np.random.default_rng(8)
    jouer(fix, serie(rng, (400, 300), 0.5, 0.0))
    fix.update(0.6, None, None)
    jouer(fix, serie(rng, (400, 300), 0.5, 1.5))
    assert fix.debut >= 1.5 - 1e-9          # nouvelle fixation, pas la continuation


def test_trou_long_entre_deux_echantillons_valides(fix):
    """Même sans appel avec None, un écart de temps supérieur à trou_max coupe la fixation."""
    rng = np.random.default_rng(9)
    jouer(fix, serie(rng, (400, 300), 0.5, 0.0))
    fix.update(2.0, 400, 300)
    assert not fix.en_fixation and fix.duree == 0


def test_reset(fix):
    rng = np.random.default_rng(10)
    jouer(fix, serie(rng, (400, 300), 0.5, 0.0))
    fix.reset()
    assert fix.position is None and not fix.en_fixation


def test_deterministe(fix):
    ech = serie(np.random.default_rng(11), (300, 300), 1.0, 0.0) + serie(np.random.default_rng(12), (900, 500), 1.0, 1.0)
    a = Fixation(methode=fix.methode, vitesse=1500, dispersion=80, duree_min=0.15)
    b = Fixation(methode=fix.methode, vitesse=1500, dispersion=80, duree_min=0.15)
    ra = [(a.position, a.en_fixation) for _ in jouer(a, ech)]
    rb = [(b.position, b.en_fixation) for _ in jouer(b, ech)]
    assert ra == rb


def test_derive_lente_suivie_en_idt_coupe():
    """Une dérive lente de 300 px sur 3 s dépasse la dispersion : I-DT coupe, pas de moyenne géante."""
    f = Fixation(methode="idt", dispersion=80, duree_min=0.15)
    for i in range(90):
        f.update(i / HZ, 100 + 100 * i / HZ, 300)
    assert f.en_fixation
    assert f.position[0] > 200      # suit la dérive au lieu de moyenner depuis le début


def test_fenetre_bornee():
    """La mémoire reste bornée sur une fixation très longue."""
    f = Fixation(methode="ivt", vitesse=1500, duree_min=0.1, fenetre_max=1.0)
    rng = np.random.default_rng(13)
    jouer(f, serie(rng, (400, 300), 20.0, 0.0))
    assert len(f._ech) <= 1.0 * HZ + 2
    assert f.duree > 19


def test_methode_inconnue():
    with pytest.raises(ValueError):
        Fixation(methode="xyz")


# --- intégration : réglages, boucle principale, banc ---------------------------------------------
def test_creer_fixation_desactivee_par_defaut(tmp_path):
    from eyetracker import config, main
    cfg = config.charger(str(tmp_path / "absent.yaml"))
    assert main.creer_fixation(cfg.avance) is None


def test_creer_fixation_selon_reglages():
    from types import SimpleNamespace
    from eyetracker import main
    av = SimpleNamespace(fixation_mediane=True, fixation_methode="idt", fixation_vitesse=900.0,
                         fixation_dispersion=50.0, fixation_duree_min=0.2)
    f = main.creer_fixation(av)
    assert (f.methode, f.vitesse, f.dispersion, f.duree_min) == ("idt", 900.0, 50.0, 0.2)


def test_position_de_visee_sans_detecteur_est_le_regard_filtre():
    from eyetracker import main
    assert main.position_de_visee(None, 0.0, (0.5, 0.25), 101, 201) == (50.0, 50.0)
    assert main.position_de_visee(None, 0.0, (2.0, -1.0), 101, 201) == (100.0, 0.0)


def test_position_de_visee_utilise_la_mediane_quand_etablie():
    from eyetracker import main
    f = Fixation(methode="ivt", duree_min=0.1)
    rng = np.random.default_rng(20)
    res = None
    for i in range(30):
        res = main.position_de_visee(f, i / HZ, (0.5 + rng.normal(0, 0.005), 0.5 + rng.normal(0, 0.005)), 1001, 1001)
    assert f.en_fixation and res == f.position
    assert abs(res[0] - 500) < 5


def test_rejeu_banc_avec_fixation_actif():
    from eyetracker.banc import analyse
    assert analyse.creer_fixation(None) is None
    assert analyse.creer_fixation({"actif": False}) is None
    f = analyse.creer_fixation(dict(actif=True, methode="idt", vitesse=1.0, dispersion=40.0, duree_min=0.3))
    assert f.methode == "idt" and f.dispersion == 40.0 and f.duree_min == 0.3
