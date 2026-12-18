"""Retour de confiance : RetourConfiance (main), halo et proposition de recentrage (interface), sous
SDL_VIDEODRIVER=dummy, et mode --souris."""
import numpy as np
import pytest

pygame = pytest.importorskip("pygame")
from eyetracker import config, main  # noqa: E402
from eyetracker.interface import Rendu  # noqa: E402

W, H = 800, 480


class FauxTracker:
    """Ce que RetourConfiance lit : regard brut, pose, diagnostic, erreur de calibration, recenter."""
    angles_max = (40.0, 35.0)

    def __init__(self, bruit=0.0):
        self.t, self.regard_brut, self.head_pose, self.diag = 0.0, None, (0.0, 0.0, 0.0, 50.0), {"lum": 120.0}
        self.erreur_calibration, self.qualite, self.recentre = None, None, 0
        self.bruit, self.rng = bruit, np.random.default_rng(3)

    def image(self):
        self.t += 1 / 30
        dx, dy = self.rng.normal(0, self.bruit, 2) if self.bruit else (0.0, 0.0)
        self.regard_brut = (self.t, (0.5 + dx, 0.5 + dy))

    def recenter(self):
        self.recentre += 1


def suivre(retour, tr, secondes, t0=0.0, case=200.0, **kw):
    """Fait tourner `secondes` de suivi ; renvoie (instant final, dernier message, dernière progression)."""
    n, msg, prog = int(secondes * 30), None, None
    now = t0
    for _ in range(n):
        now += 1 / 30
        tr.image()
        msg = retour.maj(tr, now, W, H, case, tr.qualite)
        prog = retour.proposition(now, W, H, case, kw.get("dans_zone", False), True, kw.get("actif", True), tr)
    return now, msg, prog


# --- RetourConfiance --------------------------------------------------------------------------
def test_suivi_propre_ni_message_ni_proposition():
    r, tr = main.RetourConfiance(3.0, 1.0), FauxTracker(0.0005)
    _, msg, prog = suivre(r, tr, 5)
    assert msg is None and prog is None
    assert r.halo(W, H, 200.0)[1] is False


def test_qualite_du_tracker_a_la_priorite():
    r, tr = main.RetourConfiance(3.0, 1.0), FauxTracker()
    tr.qualite = "Lumière faible"
    _, msg, _ = suivre(r, tr, 2)
    assert msg == "Lumière faible"


def test_regard_bruite_donne_precision_faible_et_halo_d_alerte():
    r, tr = main.RetourConfiance(3.0, 1.0), FauxTracker(0.08)
    _, msg, _ = suivre(r, tr, 3)
    assert msg == main.MSG_PRECISION
    rayon, alerte = r.halo(W, H, 200.0)
    assert alerte and rayon > 100


def test_clics_decales_donnent_le_message_decale():
    r, tr = main.RetourConfiance(3.0, 1.0), FauxTracker(0.0005)
    now, _, _ = suivre(r, tr, 1)
    case = pygame.Rect(0, 0, 400, 240)   # demi-côté 120 : on tolère 60 px, le reste compte
    for k in range(4):
        r.clic(now + k, 200 + 100, 120, case, W, H)   # regard 100 px à droite du centre de la case
    now, msg, _ = suivre(r, tr, 1.5, t0=now + 3)
    assert msg == main.MSG_DECALE


def test_clic_proche_du_centre_n_est_pas_un_decalage():
    r, tr = main.RetourConfiance(3.0, 1.0), FauxTracker(0.0005)
    now, _, _ = suivre(r, tr, 1)
    case = pygame.Rect(0, 0, 400, 240)
    for k in range(4):
        r.clic(now + k, 200 + 40, 120, case, W, H)
    _, msg, _ = suivre(r, tr, 1.5, t0=now + 3)
    assert msg is None


def test_sans_visage_pas_de_halo():
    r, tr = main.RetourConfiance(3.0, 1.0), FauxTracker()
    tr.diag, tr.qualite = None, "Visage perdu"
    suivre(r, tr, 1)
    assert r.halo(W, H, 200.0) is None


def test_recentrage_propose_apres_une_baisse_durable_puis_valide_par_fixation():
    r, tr = main.RetourConfiance(2.0, 1.0), FauxTracker(0.08)
    now, _, prog = suivre(r, tr, 1.5)
    assert prog is None                                 # pas encore : le délai n'est pas écoulé
    now, _, prog = suivre(r, tr, 1.5, t0=now)
    assert prog == 0.0 and r.propose                    # proposé, mais personne ne fixe le centre
    assert tr.recentre == 0
    now, _, prog = suivre(r, tr, 0.5, t0=now, dans_zone=True)
    assert 0 < prog < 1 and tr.recentre == 0
    now, _, prog = suivre(r, tr, 0.7, t0=now, dans_zone=True)
    assert tr.recentre == 1 and not r.propose           # recentré une seule fois
    _, _, prog = suivre(r, tr, 3, t0=now)               # pause : pas de nouvelle proposition tout de suite
    assert prog is None and tr.recentre == 1


def test_regarder_ailleurs_remet_la_fixation_a_zero():
    r, tr = main.RetourConfiance(1.0, 1.0), FauxTracker(0.08)
    now, _, _ = suivre(r, tr, 2)
    now, _, _ = suivre(r, tr, 0.6, t0=now, dans_zone=True)
    now, _, prog = suivre(r, tr, 0.1, t0=now, dans_zone=False)
    assert prog == 0.0
    now, _, prog = suivre(r, tr, 0.6, t0=now, dans_zone=True)
    assert prog < 1 and tr.recentre == 0


def test_proposition_desactivee_par_le_reglage():
    r, tr = main.RetourConfiance(1.0, 1.0), FauxTracker(0.08)
    _, _, prog = suivre(r, tr, 4, actif=False, dans_zone=True)
    assert prog is None and tr.recentre == 0


def test_la_proposition_disparait_quand_la_confiance_revient():
    r, tr = main.RetourConfiance(1.0, 1.0), FauxTracker(0.08)
    now, _, prog = suivre(r, tr, 2)
    assert r.propose
    tr.bruit = 0.0005
    now, _, prog = suivre(r, tr, 6, t0=now)
    assert not r.propose and prog is None


def test_fenetre_de_dessin_de_la_reinitialisation():
    r, tr = main.RetourConfiance(1.0, 1.0), FauxTracker(0.08)
    suivre(r, tr, 2)
    r.reset()
    assert r.halo(W, H, 200.0) is None and not r.propose


def test_tracker_souris_a_l_interface_du_retour():
    s = main.TrackerSouris()
    assert s.head_pose is None and s.erreur_calibration is None and s.qualite is None
    assert len(s.angles_max) == 2


def test_les_vrais_trackers_publient_angles_max():
    pytest.importorskip("mediapipe")
    from eyetracker import utils, utils_v2
    assert utils.GazeTracker.angles_max == (utils.MAX_YAW_DEG, utils.MAX_PITCH_DEG)
    assert utils_v2.GazeTracker.angles_max == (utils_v2.MAX_HEAD_ANGLE_DEG,) * 2


# --- interface ------------------------------------------------------------------------------
@pytest.fixture
def rendu(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.init()
    ecran = pygame.display.set_mode((W, H))
    r = Rendu(config.valider({"ecran": {"animations": False}}, "config.yaml"))
    r.construire(ecran)
    yield r
    pygame.quit()


def dessiner(r, **kw):
    args = dict(menu="principal", page=0, npages=1, boutons=[None] * 4, fil="Accueil", statut=None, survol=None,
                progression=0.0, curseur=(100, 100), regard_ok=True)
    args.update(kw)
    r.dessiner(**args)


def test_halo_dessine_un_cercle_autour_du_curseur(rendu):
    dessiner(rendu)
    avant = pygame.image.tobytes(rendu.ecran, "RGB")
    dessiner(rendu, halo=(80, False))
    assert pygame.image.tobytes(rendu.ecran, "RGB") != avant
    dessiner(rendu)    # sans halo : le cercle est effacé (rectangles sales)
    assert pygame.image.tobytes(rendu.ecran, "RGB") == avant


def test_halo_alerte_utilise_la_couleur_d_alerte(rendu):
    dessiner(rendu, halo=(80, True))
    pts = [rendu.ecran.get_at((100 + 80 - k, 100))[:3] for k in range(0, 3)]
    alerte = rendu.t["alerte"]
    assert any(max(abs(a - b) for a, b in zip(p, alerte)) < 90 for p in pts)


def test_halo_est_borne_a_la_moitie_de_l_ecran(rendu):
    r = rendu._halo(400, 240, 10_000, False)
    assert r.w <= H + 10


def test_proposition_dessine_dans_la_zone_morte_et_s_efface(rendu):
    dessiner(rendu, curseur=None)
    avant = pygame.image.tobytes(rendu.ecran, "RGB")
    dessiner(rendu, curseur=None, proposition=0.4)
    assert pygame.image.tobytes(rendu.ecran, "RGB") != avant
    dessiner(rendu, curseur=None)
    assert pygame.image.tobytes(rendu.ecran, "RGB") == avant


def test_proposition_a_zero_dessine_la_piste(rendu):
    dessiner(rendu, curseur=None, proposition=0.0)
    dessiner(rendu, curseur=None, proposition=1.0)   # ne lève pas


def test_halo_et_proposition_sans_curseur_ni_zone_morte(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.init()
    try:
        cfg = config.valider({"ecran": {"animations": False, "zone_morte": {"largeur": 0, "hauteur": 0}}}, "c.yaml")
        r = Rendu(cfg)
        r.construire(pygame.display.set_mode((W, H)))
        dessiner(r, curseur=None, halo=(50, False), proposition=0.5)
    finally:
        pygame.quit()


# --- réglages ------------------------------------------------------------------------------
def test_reglages_de_confiance_par_defaut_et_bornes():
    cfg = config.valider({}, "config.yaml")
    assert cfg.avance.confiance_halo is True and cfg.avance.confiance_recentrage is True
    assert cfg.avance.confiance_delai_recentrage == 8.0
    with pytest.raises(config.ErreurConfig):
        config.valider({"avance": {"confiance_delai_recentrage": 0.5}}, "config.yaml")
    assert config.valider({"avance": {"confiance_halo": False}}, "config.yaml").avance.confiance_halo is False
