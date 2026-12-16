"""Banc de mesure, application : paramètres lus dans la configuration, taille d'écran (EDID), déroulé d'une
passation (phases courtes, pilote SDL « dummy », tracker factice), arrêt par Échap, calibration et ligne de
commande (--analyser, --comparer, passation simulée complète en accéléré)."""
import json
import time
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

pygame = pytest.importorskip("pygame")
from eyetracker import config  # noqa: E402
from eyetracker.banc import analyse, app, protocole  # noqa: E402
from eyetracker.banc import simulation as sim  # noqa: E402

W, H = 1920, 1080
DISP = {"grille": [2, 2], "largeur_bandes": 12, "zone_morte": {"largeur": 30, "hauteur": 40, "aplatissement_haut": 0}}


# --- paramètres de la configuration -------------------------------------------------------------
def cfg_factice(reglages=None, avance=None):
    return SimpleNamespace(reglages=SimpleNamespace(**(reglages or {})), avance=SimpleNamespace(**(avance or {})))


def test_params_selection_tolerant():
    assert app.params_selection(cfg_factice({"tolerance_sortie": 0.3})) == {"grace": 0.3, "cle": "reglages.tolerance_sortie"}
    assert app.params_selection(cfg_factice({}, {"periode_grace": 1})) == {"grace": 1.0, "cle": "avance.periode_grace"}
    assert app.params_selection(cfg_factice({"tolerance_active": True, "duree_clic": 2.0})) == {}   # booléen ignoré
    assert app.params_selection(SimpleNamespace()) == {}


def test_params_safe_et_recalibration():
    assert app.params_safe(cfg_factice()) is None
    assert app.params_safe(cfg_factice(avance={"mode_safe": 1})) == {"actif": True, "zone": 110, "delai": 0.3}
    assert app.params_safe(cfg_factice(avance={"mode_safe": False, "zone_safe": 120, "delai_safe": 0.5})) == \
        {"actif": False, "zone": 120, "delai": 0.5}
    cfg = cfg_factice(avance={"recalibration_part_centre": 0.4, "recalibration_fenetre": 0.6, "mode_safe": True})
    assert app.params_recalibration(cfg) == {"recalibration_part_centre": 0.4, "recalibration_fenetre": 0.6}


def test_params_de_la_configuration_par_defaut(tmp_path):
    cfg = config.charger(str(tmp_path / "absent.yaml"))
    sel = app.params_selection(cfg)
    assert not sel or isinstance(sel["grace"], float)
    assert all(k.startswith("recalibration") for k in app.params_recalibration(cfg))


# --- largeur de l'écran par l'EDID --------------------------------------------------------------
def edid(wmm, hmm, entete_cm=(0, 0)):
    b = bytearray(128)
    b[21], b[22] = entete_cm
    b[66], b[67] = wmm & 0xFF, hmm & 0xFF
    b[68] = ((wmm >> 8) << 4) | (hmm >> 8)
    return bytes(b)


@pytest.fixture
def drm(tmp_path, monkeypatch):
    racine = tmp_path / "drm"
    racine.mkdir()
    from eyetracker import ecran as module_ecran
    vrai_path = module_ecran.Path
    monkeypatch.setattr(module_ecran, "Path", lambda p: racine if p == "/sys/class/drm" else vrai_path(p))

    def ecran(nom, contenu, statut="connected"):
        c = racine / nom
        c.mkdir()
        (c / "status").write_text(statut + "\n")
        if contenu is not None:
            (c / "edid").write_bytes(contenu)
    return ecran


def test_edid_un_seul_ecran(drm):
    drm("card1-eDP-1", edid(345, 194))
    drm("card1-HDMI-A-1", edid(600, 340), statut="disconnected")
    drm("card1-DP-1", b"", statut="connected")                     # EDID vide : ignoré
    assert app.largeur_ecran_edid(1920, 1080) == (34.5, "EDID de l'écran eDP-1")


def test_edid_taille_d_en_tete_en_secours(drm):
    drm("card0-DP-2", edid(0, 0, entete_cm=(53, 30)))
    assert app.largeur_ecran_edid(1920, 1080) == (53.0, "EDID de l'écran DP-2")


def test_edid_ambigu_ou_incoherent(drm):
    drm("card0-DP-1", edid(345, 194))
    drm("card0-DP-2", edid(600, 340))
    assert app.largeur_ecran_edid(1920, 1080) is None                # deux écrans branchés


def test_edid_proportions_differentes(drm):
    drm("card0-DP-1", edid(345, 194))
    assert app.largeur_ecran_edid(1280, 1024) is None
    assert app.largeur_ecran_edid(1920, 1080) is not None


def test_edid_sans_ecran(drm):
    drm("card0-DP-1", None)                                           # pas de fichier edid
    assert app.largeur_ecran_edid(1920, 1080) is None


# --- passation (pilote SDL factice) -------------------------------------------------------------
@pytest.fixture
def fenetre(monkeypatch, tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    from eyetracker.interface import Rendu
    pygame.init()
    cfg = config.charger(str(tmp_path / "absent.yaml"))
    ecran = pygame.display.set_mode((640, 400))
    rendu = Rendu(cfg)
    rendu.construire(ecran)
    yield cfg, ecran, rendu
    pygame.quit()


class FauxTracker:
    """Regard fixe (normalisé), une image toutes les 5 ms."""
    calibrating, calibrated, status, frame_id = False, True, "faux", 0

    def __init__(self, regard=(0.5, 0.5), valide=True):
        self.gaze, self.offset = np.array(regard, dtype=float), np.array([0.01, 0.0])
        self.raw_hist, self.head_pose = deque(maxlen=20), (3.0, -1.0, 0.0, 55.0)
        self.last_valid, self.now, self.t_capture = None, time.monotonic(), None
        self.valide = valide
        self.tentatives = 0

    def step(self):
        time.sleep(0.005)
        self.now = time.monotonic()
        if self.valide:
            self.last_valid, self.t_capture = self.now, self.now - 0.03
            self.raw_hist.append(self.gaze.copy())
        self.frame_id += 1
        return True

    def close(self):
        pass


def phase_courte(nom, essais):
    return protocole.Phase(nom, nom.capitalize(), ["consigne"], essais)


def test_passation_phase_de_fixations(fenetre):
    cfg, ecran, rendu = fenetre
    tr = FauxTracker((0.3, 0.6))
    essais = [protocole.Essai("fixation", i, 0.15, cible=c) for i, c in enumerate([(0.3, 0.6), (0.7, 0.4)])]
    p = app.Passation(cfg, ecran, tr, rendu, [phase_courte("fixation", essais)], auto=True, session={})
    p.phase(p.phases[0], 1, 1)
    assert all(e.debut is not None and e.fin - e.debut >= 0.15 for e in essais)
    assert essais[1].debut >= essais[0].fin - 1e-3
    assert p.lignes and {li["essai"] for li in p.lignes} == {0, 1}
    assert all(li["phase"] == "fixation" and li["valide"] == 1 for li in p.lignes)
    li = p.lignes[-1]
    assert li["gx"] == pytest.approx(0.3) and li["rx"] == pytest.approx(0.31)        # brut + décalage
    assert li["dist"] == 55.0 and li["t_capture"] == pytest.approx(li["t"] - 0.03)
    assert all(li["t_affiche"] >= li["t_sortie"] >= li["t"] for li in p.lignes)
    for li in p.lignes:                     # chaque mesure appartient à l'essai affiché à cet instant
        e = essais[li["essai"]]
        assert e.debut <= li["t"] <= e.fin + 0.2
    assert p.courant is None


def test_passation_selection_arretee_apres_le_clic(fenetre):
    cfg, ecran, rendu = fenetre
    rc = rendu.d.cartes[0]
    regard = (rc.centerx / 640, rc.centery / 400)
    tr = FauxTracker(regard)
    e = protocole.Essai("selection", 0, 0.3 + protocole.SELECTION_MARGE_MAX, cible=regard, zone=0)
    session = {"duree_clic": 0.3, "delai_perte_regard": 0.5}
    p = app.Passation(cfg, ecran, tr, rendu, [phase_courte("selection", [e])], auto=True, session=session)
    p.phase(p.phases[0], 1, 1)
    assert e.fin - e.debut < 0.3 + protocole.SELECTION_APRES + 0.4    # bien avant la durée maximale (1,8 s)
    assert p.fond_selection is not None


def test_passation_phase_tete_et_poursuite(fenetre):
    cfg, ecran, rendu = fenetre
    tr = FauxTracker(valide=False)
    tete = protocole.Essai("tete", 0, 0.15, cible=protocole.CENTRE, guide=[list(k) for k in protocole.TETE_GUIDE])
    tr_pou = protocole.construire(640, 400, DISP, 2.0, graine=1)[1].essais[0].trajectoire
    pou = protocole.Essai("poursuite", 0, 0.15, trajectoire=tr_pou)
    p = app.Passation(cfg, ecran, tr, rendu, [phase_courte("poursuite", [pou]), phase_courte("tete", [tete])],
                      auto=True, session={})
    for k, ph in enumerate(p.phases, 1):
        p.phase(ph, k, 2)
    assert {li["phase"] for li in p.lignes} == {"poursuite", "tete"}
    assert all(li["valide"] == 0 and np.isnan(li["gx"]) for li in p.lignes)   # regard jamais valide


def test_passation_echap_et_fenetre_fermee(fenetre):
    cfg, ecran, rendu = fenetre
    e = protocole.Essai("fixation", 0, 5.0, cible=protocole.CENTRE)
    p = app.Passation(cfg, ecran, FauxTracker(), rendu, [phase_courte("fixation", [e])], auto=True, session={})
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
    t0 = time.monotonic()
    with pytest.raises(app.Arret):
        p.phase(p.phases[0], 1, 1)
    assert time.monotonic() - t0 < 2.0
    pygame.event.post(pygame.event.Event(pygame.QUIT))
    with pytest.raises(app.Arret, match="fenêtre fermée"):
        p._evenements()


def test_attendre_une_touche(fenetre):
    cfg, ecran, rendu = fenetre
    p = app.Passation(cfg, ecran, FauxTracker(), rendu, [], auto=False, session={})
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_a))       # touche non attendue
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_c))
    assert p.attendre(["texte"], "Titre", touches=(pygame.K_SPACE, pygame.K_c)) == pygame.K_c
    auto = app.Passation(cfg, ecran, FauxTracker(), rendu, [], auto=True, session={})
    assert auto.attendre(["texte"], touches=(pygame.K_c, pygame.K_SPACE)) == pygame.K_c


def test_enregistrer_hors_essai_ignore(fenetre):
    cfg, ecran, rendu = fenetre
    tr = FauxTracker()
    p = app.Passation(cfg, ecran, tr, rendu, [], auto=True, session={})
    assert p._enregistrer() is None                                   # aucun essai affiché
    ph = phase_courte("fixation", [protocole.Essai("fixation", 0, 1.0, cible=protocole.CENTRE)])
    e = ph.essais[0]
    tr.step()
    e.debut = tr.now + 10.0                                           # pas encore apparu
    p.affiches.append((ph, e))
    assert p._enregistrer() is None
    e.debut, e.fin = tr.now - 5.0, tr.now - 1.0                       # terminé depuis plus de 0,2 s
    assert p._enregistrer() is None
    e.fin = tr.now - 0.1                                              # juste terminé : encore compté
    li = p._enregistrer()
    assert li is not None and li["valide"] == 1
    tr.last_valid = tr.now - 0.05                                     # regard de l'image précédente
    assert p._enregistrer()["valide"] == 0


class TrackerCalibration(FauxTracker):
    def __init__(self, resultats, **infos):
        super().__init__()
        self.resultats, self.calibrated = list(resultats), False
        for k, v in infos.items():
            setattr(self, k, v)

    def start_calibration(self):
        self.tentatives += 1
        self.calibrating = True

    def step(self):
        super().step()
        if self.calibrating:
            self.calibrating, self.calibrated = False, self.resultats.pop(0)
        return True

    def cancel_calibration(self):
        self.annulee = True


def test_calibrer_recommence_apres_un_echec(fenetre):
    cfg, ecran, rendu = fenetre
    tr = TrackerCalibration([False, True], message_calibration="Erreur 1,2°", erreur_calibration=np.float64(1.2))
    session = {"tracker": "faux"}            # (un dict vide serait remplacé par Passation)
    p = app.Passation(cfg, ecran, tr, rendu, [], auto=True, session=session)
    assert p.calibrer() == "faux"
    assert tr.tentatives == 2
    assert session["message_calibration"] == "Erreur 1,2°" and session["erreur_calibration"] == 1.2
    assert type(session["erreur_calibration"]) is float               # sérialisable dans session.json


def test_calibrer_garde_les_parametres_du_modele(fenetre):
    cfg, ecran, rendu = fenetre
    tr = TrackerCalibration([False, True])
    tr.parametres_calibration = lambda: {"params": np.arange(3.0), "f_ratio": np.array(0.87)} if tr.calibrated else None
    session = {"tracker": "faux"}
    app.Passation(cfg, ecran, tr, rendu, [], auto=True, session=session).calibrer()
    assert session["modele_calibration"] == {"params": [0.0, 1.0, 2.0], "f_ratio": 0.87}
    json.dumps(session)                                               # sérialisable dans session.json


def test_calibrer_sans_parametres_du_modele(fenetre):
    cfg, ecran, rendu = fenetre
    session = {"tracker": "faux"}                                     # tracker sans parametres_calibration
    app.Passation(cfg, ecran, TrackerCalibration([True]), rendu, [], auto=True, session=session).calibrer()
    assert "modele_calibration" not in session


def test_calibrer_a_refaire_mais_continuer(fenetre):
    cfg, ecran, rendu = fenetre
    tr = TrackerCalibration([True], calibration_a_refaire=True, message_calibration="Calibration moyenne\nRefaire ?")
    p = app.Passation(cfg, ecran, tr, rendu, [], auto=True, session={})
    assert p.calibrer() == "faux" and tr.tentatives == 1               # en auto : Espace (continuer)


def test_calibrer_annulee_par_echap(fenetre):
    cfg, ecran, rendu = fenetre

    class Bloque(TrackerCalibration):
        def step(self):
            FauxTracker.step(self)
            return True
    tr = Bloque([])
    p = app.Passation(cfg, ecran, tr, rendu, [], auto=True, session={})
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
    with pytest.raises(app.Arret, match="calibration annulée"):
        p.calibrer()
    assert tr.annulee


def test_tracker_souris(fenetre):
    tr = app.TrackerSourisBanc()
    assert tr.step() and tr.frame_id == 1 and tr.calibration_state() is None
    assert tr.usable == bool(pygame.mouse.get_focused())
    if tr.usable:
        assert tr.gaze_fresh(1.0) and len(tr.raw_hist) == 1 and (0 <= tr.gaze).all()


# --- ligne de commande --------------------------------------------------------------------------
def passation_enregistree(dossier, decalage_px=20):
    ph = protocole.construire(W, H, DISP, 2.0, graine=1)
    lignes, t = [], 10.0
    for e in ph[0].essais[:6]:
        e.debut = t
        while t < e.debut + e.duree:
            c = (e.cible[0] + decalage_px / W, e.cible[1])
            lignes.append(sim.ligne(t, "fixation", e.index, True, c, c, (0.0, 0.0, 0.0, 60.0)))
            t += 1 / 30
        e.fin = t
    session = protocole.nouvelle_session(ph, W, H, DISP, 2.0, 0.5, "v1", graine=1)
    analyse.enregistrer(dossier, session, lignes)
    return dossier


@pytest.fixture
def sans_navigateur(monkeypatch):
    monkeypatch.setattr(app.webbrowser, "open", lambda *a, **k: pytest.fail("navigateur ouvert"))


def test_main_analyser_avec_unites_forcees(tmp_path, capsys, sans_navigateur):
    dossier = passation_enregistree(tmp_path / "p1")
    app.main(["--analyser", str(dossier), "--sans-figures", "--ecran-cm", "40", "--distance-cm", "55"])
    res = json.loads((dossier / "resultats.json").read_text())
    assert res["unites"]["largeur_cm"] == 40 and res["unites"]["distance_cm"] == 55
    assert res["unites"]["source_distance"] == "option --distance-cm"
    assert (dossier / "rapport.html").exists()
    sortie = capsys.readouterr().out
    assert res["synthese"]["verdict"] in sortie and str(dossier) in sortie


def test_main_comparer(tmp_path, capsys, monkeypatch):
    ouverts = []
    monkeypatch.setattr(app.webbrowser, "open", ouverts.append)
    a, b = passation_enregistree(tmp_path / "a"), passation_enregistree(tmp_path / "b", decalage_px=60)
    app.main(["--comparer", str(a), str(b), "--sortie", str(tmp_path / "sortie")])
    page = tmp_path / "sortie" / "comparaison.html"
    assert page.exists() and "<th>a</th>" in page.read_text() and "<th>b</th>" in page.read_text()
    assert ouverts == [page.resolve().as_uri()]
    assert "Comparaison" in capsys.readouterr().out


def test_afficher_resume(capsys, tmp_path):
    r = {"synthese": dict(verdict="Confiance bonne.", conclusions=["une conclusion"], limites=["une limite"],
                          criteres=[dict(critere="Exactitude", valeur="20 px", libelle="bon")])}
    app.afficher_resume(r, tmp_path)
    out = capsys.readouterr().out
    assert "Confiance bonne." in out and "[        bon] Exactitude : 20 px" in out
    assert "  - une conclusion" in out and "  ! une limite" in out


@pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")   # essai de sélection de 0,3 s
def test_passation_simulee_complete_en_accelere(tmp_path, monkeypatch, capsys, sans_navigateur):
    """Ligne de commande de bout en bout : tracker simulé, fenêtre factice, protocole raccourci."""
    pytest.importorskip("mediapipe")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    vrai = protocole.construire

    def court(w, h, disp, duree_clic, graine=None):
        fix, pou, sel, tete = vrai(w, h, disp, duree_clic, graine=graine)
        fix.essais = fix.essais[:2]
        sel.essais = sel.essais[:1]
        for e in fix.essais + sel.essais:
            e.duree = 0.3
        return [fix, sel]
    monkeypatch.setattr(protocole, "construire", court)
    app.main([str(tmp_path / "absent.yaml"), "--simulation", "--fenetre", "--auto", "--sans-figures", "--sans-ouvrir",
              "--ecran-cm", "30", "--graine", "5", "--sortie", str(tmp_path / "res")])
    (dossier,) = (tmp_path / "res").iterdir()
    assert dossier.name.endswith("_simulation")
    assert {p.name for p in dossier.iterdir()} == {"mesures.csv", "session.json", "resultats.json", "rapport.html"}
    session, lignes = analyse.charger(dossier)
    assert session["graine"] == 5 and session["tracker"] == "simulation" and not session["interrompu"]
    assert session["calibration"] is None                             # pas de calibration en simulation
    assert session["ecran"]["largeur_cm"] == pytest.approx(30 * 1280 / 1024)   # ramenée à la fenêtre
    assert all(e["debut"] is not None for p in session["phases"] for e in p["essais"])
    assert lignes and {li["phase"] for li in lignes} == {"fixation", "selection"}
    assert "Résultats" in capsys.readouterr().out


# --- option --etapes ------------------------------------------------------------------------------
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_passation_simulee_d_une_seule_etape(tmp_path, monkeypatch, capsys, sans_navigateur):
    pytest.importorskip("mediapipe")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    vrai = protocole.construire

    def court(w, h, disp, duree_clic, graine=None):
        phases = vrai(w, h, disp, duree_clic, graine=graine)
        for p in phases:
            p.essais = p.essais[:2]
            for e in p.essais:
                e.duree = 0.3
        return phases
    monkeypatch.setattr(protocole, "construire", court)
    app.main([str(tmp_path / "absent.yaml"), "--simulation", "--fenetre", "--auto", "--sans-figures", "--sans-ouvrir",
              "--graine", "5", "--etapes", "tête,fixation", "--sortie", str(tmp_path / "res")])
    (dossier,) = (tmp_path / "res").iterdir()
    session, lignes = analyse.charger(dossier)
    assert [p["nom"] for p in session["phases"]] == ["fixation", "tete"]    # ordre du protocole
    assert session["etapes"] == ["fixation", "tete"] and not session["interrompu"]
    assert {li["phase"] for li in lignes} == {"fixation", "tete"}
    res = json.loads((dossier / "resultats.json").read_text())
    assert any("Passation partielle" in li for li in res["synthese"]["limites"])


def test_etapes_invalides_refusees(capsys):
    with pytest.raises(SystemExit) as e:
        app.main(["--simulation", "--etapes", "fixation,calibration"])
    assert e.value.code == 2
    assert "calibration" in capsys.readouterr().err


def test_contexte_ecran(drm):
    from eyetracker.ecran import contexte_ecran
    drm("card1-eDP-1", edid(345, 194))
    assert contexte_ecran((1920, 1080), True) == {"bureau_px": [1920, 1080], "plein_ecran": True,
                                                  "largeur_ecran_cm": 34.5, "source_largeur": "EDID de l'écran eDP-1"}
    c = contexte_ecran((1920, 1080), False, 40.0, "option --ecran-cm")   # largeur donnée : EDID non lu
    assert c["largeur_ecran_cm"] == 40.0 and c["source_largeur"] == "option --ecran-cm"


# --- option --no-calib ----------------------------------------------------------------------------
class TrackerRechargeable(FauxTracker):
    """Tracker « réel » factice : sait relire une calibration, ne doit pas être recalibré."""
    calibrating, calibrated, status = False, False, "non calibré"

    def __init__(self, refus=None):
        super().__init__()
        self.refus, self.charges, self.ferme = refus, [], False
        self.contexte = {}                                            # comme les vrais trackers

    def load_calibration(self, fichier):
        if self.refus:
            raise ValueError(self.refus)
        self.charges.append(fichier)
        self.calibrated, self.status = True, "CALIBRE (rechargee)"

    def start_calibration(self):
        raise AssertionError("la calibration ne doit pas être lancée")

    def close(self):
        self.ferme = True


def lancer_sans_calib(tmp_path, monkeypatch, tracker, *options):
    from eyetracker import main
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(main, "DOSSIER_CALIBRATION", tmp_path)
    monkeypatch.setattr(app, "_creer_tracker", lambda args, cfg: (tracker, "v2" if args.v2 else "v1"))
    monkeypatch.setattr(app.Passation, "phase", lambda self, ph, k, n: None)
    app.main([str(tmp_path / "absent.yaml"), "--no-calib", "--fenetre", "--auto", "--sortie",
              str(tmp_path / "res"), *options])


@pytest.mark.parametrize("options, version", [((), "v1"), (("--v2",), "v2")])
def test_no_calib_recharge_la_calibration_sauvegardee(tmp_path, monkeypatch, options, version):
    fichier = tmp_path / f"calibration_{version}.npz"
    fichier.write_bytes(b"x")
    tracker = TrackerRechargeable()
    lancer_sans_calib(tmp_path, monkeypatch, tracker, *options)
    assert tracker.charges == [fichier] and tracker.ferme
    assert tracker.contexte["origine"] == "banc"                      # archivé avec les calibrations
    assert tracker.contexte["ecran"]["plein_ecran"] is False          # --fenetre


@pytest.mark.parametrize("refus", [None, "autre caméra"])
def test_no_calib_sans_calibration_utilisable(tmp_path, monkeypatch, capsys, refus):
    if refus:
        (tmp_path / "calibration_v1.npz").write_bytes(b"x")
    tracker = TrackerRechargeable(refus)
    with pytest.raises(SystemExit) as e:
        lancer_sans_calib(tmp_path, monkeypatch, tracker)
    assert e.value.code == 1 and tracker.ferme
    assert (refus or "calibration_v1.npz") in capsys.readouterr().out


def test_le_banc_archive_ses_calibrations(monkeypatch):
    from eyetracker import main
    recu = {}
    monkeypatch.setattr(main, "creer_tracker", lambda av, v2, fichier=None, historique=None: recu.update(
        v2=v2, fichier=fichier, historique=historique))
    app._creer_tracker(SimpleNamespace(simulation=False, souris=False, v2=True), cfg_factice())
    assert recu == {"v2": True, "fichier": None, "historique": app.DOSSIER_HISTORIQUE}
