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
    vrai_path = app.Path
    monkeypatch.setattr(app, "Path", lambda p: racine if p == "/sys/class/drm" else vrai_path(p))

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


# --- calibration enregistrée, diagnostics, recalibration directe ----------------------------------------------
class TrackerEnregistrant(TrackerCalibration):
    """Tracker qui fournit tout ce que le banc sait enregistrer."""
    diag = dict(ap=0.3, fl=0.5, bv=0.1, lum=120.0)
    paupieres = (0.2, 0.25)
    controle_calibration = {"biais_y_deg": 0.4, "ok": True}

    def echantillons_calibration(self):
        return {"yaw": np.array([1.0, 3.0]), "pitch": np.array([-2.0, -4.0]), "dist": np.array([50.0, 52.0]),
                "ap": np.array([0.3, 0.5]), "cibles": np.zeros((2, 2))}

    def save_calibration(self, chemin):
        np.savez_compressed(chemin, p=np.arange(3))


def test_calibrer_enregistre_calibration_et_echantillons(fenetre, tmp_path):
    cfg, ecran, rendu = fenetre
    session = {"tracker": "faux"}
    p = app.Passation(cfg, ecran, TrackerEnregistrant([True]), rendu, [], auto=True, session=session,
                      dossier=tmp_path / "pass")
    p.calibrer()
    assert np.load(tmp_path / "pass" / "calibration.npz")["p"].tolist() == [0, 1, 2]
    ech = np.load(tmp_path / "pass" / "echantillons_calibration.npz")
    assert set(ech.files) == {"yaw", "pitch", "dist", "ap", "cibles"}
    assert session["calibration_moyennes"] == {"yaw": 2.0, "pitch": -3.0, "dist": 51.0, "ap": 0.4}
    assert session["controle_calibration"] == {"biais_y_deg": 0.4, "ok": True}
    json.dumps(session)


def test_calibrer_sans_rien_a_enregistrer(fenetre, tmp_path):
    cfg, ecran, rendu = fenetre
    session = {"tracker": "faux"}
    p = app.Passation(cfg, ecran, TrackerCalibration([True]), rendu, [], auto=True, session=session,
                      dossier=tmp_path / "pass")
    assert p.calibrer() == "faux"
    assert not (tmp_path / "pass").exists() and "calibration_moyennes" not in session

    class SansEchantillons(TrackerEnregistrant):
        def echantillons_calibration(self):
            return None
    p = app.Passation(cfg, ecran, SansEchantillons([True]), rendu, [], auto=True, session=session,
                      dossier=tmp_path / "pass2")
    p.calibrer()
    assert [f.name for f in (tmp_path / "pass2").iterdir()] == ["calibration.npz"]


def test_calibrer_ne_plante_pas_si_l_ecriture_echoue(fenetre, tmp_path, capsys):
    cfg, ecran, rendu = fenetre

    class Casse(TrackerEnregistrant):
        def save_calibration(self, chemin):
            raise OSError("disque plein")
    p = app.Passation(cfg, ecran, Casse([True]), rendu, [], auto=True, session={"tracker": "x"},
                      dossier=tmp_path / "pass")
    assert p.calibrer() == "faux"
    assert "disque plein" in capsys.readouterr().out


def test_moyennes_calibration_ignore_les_valeurs_absentes():
    assert app.moyennes_calibration({"yaw": np.array([1.0, np.nan, 3.0]), "autre": np.zeros(3)}) == {"yaw": 2.0}
    assert app.moyennes_calibration({}) == {}


def test_enregistrer_ajoute_les_diagnostics(fenetre):
    cfg, ecran, rendu = fenetre
    tr = TrackerEnregistrant([True])
    p = app.Passation(cfg, ecran, tr, rendu, [], auto=True, session={})
    ph = phase_courte("fixation", [protocole.Essai("fixation", 0, 1.0, cible=protocole.CENTRE)])
    tr.step()
    ph.essais[0].debut = tr.now - 0.1
    p.affiches.append((ph, ph.essais[0]))
    li = p._enregistrer()
    assert (li["ap"], li["fl"], li["lum"], li["paupiere_g"], li["paupiere_d"]) == (0.3, 0.5, 120.0, 0.2, 0.25)
    assert np.isnan(li["theta"])
    sans = FauxTracker()
    p2 = app.Passation(cfg, ecran, sans, rendu, [], auto=True, session={})
    sans.step()
    p2.affiches.append((ph, ph.essais[0]))
    ph.essais[0].debut = sans.now - 0.1
    assert np.isnan(p2._enregistrer()["ap"])


class TrackerRecal(FauxTracker):
    def __init__(self, regard):
        super().__init__(regard)
        self.points = []

    def add_calibration_point(self, cible, t, poids=1.0):
        self.points.append((cible, t, poids))


def test_recal_direct_appelle_add_calibration_point(fenetre):
    cfg, ecran, rendu = fenetre
    rc = rendu.d.cartes[0]
    regard = (rc.centerx / 640, rc.centery / 400)
    tr = TrackerRecal(regard)
    e = protocole.Essai("selection", 0, 0.3 + protocole.SELECTION_MARGE_MAX, cible=regard, zone=0)
    session = {"duree_clic": 0.3, "delai_perte_regard": 0.5}
    p = app.Passation(cfg, ecran, tr, rendu, [phase_courte("selection", [e])], auto=True, session=session,
                      recal_direct=True)
    p.phase(p.phases[0], 1, 1)
    assert len(tr.points) == 1
    (x, y), t, poids = tr.points[0]
    assert x == pytest.approx(rc.centerx / 639, abs=2e-3) and y == pytest.approx(rc.centery / 399, abs=2e-3)
    assert poids == pytest.approx(1.0)
    # sans l'option : rien
    tr2 = TrackerRecal(regard)
    e2 = protocole.Essai("selection", 0, 0.3 + protocole.SELECTION_MARGE_MAX, cible=regard, zone=0)
    p2 = app.Passation(cfg, ecran, tr2, rendu, [phase_courte("selection", [e2])], auto=True, session=dict(session))
    p2.phase(p2.phases[0], 1, 1)
    assert tr2.points == []


def test_recal_direct_ignore_les_regards_loin_du_centre_et_les_trackers_sans_methode(fenetre):
    cfg, ecran, rendu = fenetre
    rc = rendu.d.cartes[0]
    tr = TrackerRecal((0.5, 0.5))
    p = app.Passation(cfg, ecran, tr, rendu, [], auto=True, session={}, recal_direct=True)
    tr.gaze = np.array([(rc.right - 1) / 639, (rc.bottom - 1) / 399])    # au bord de la case : poids nul
    p._recalibrer(0)
    p._recalibrer("gauche")
    assert tr.points == []
    p3 = app.Passation(cfg, ecran, FauxTracker(), rendu, [], auto=True, session={}, recal_direct=True)
    p3._recalibrer(0)                                                     # pas de add_calibration_point


# --- options de ligne de commande -------------------------------------------------------------------------------
def test_main_analyser_avec_disposition(tmp_path, capsys, sans_navigateur):
    session, lignes = passation_selection_parfaite()
    dossier = tmp_path / "p"
    analyse.enregistrer(dossier, session, lignes)
    app.main(["--analyser", str(dossier), "--sans-figures", "--disposition", "grille=2x2,zone_morte=30x20"])
    res = json.loads((dossier / "resultats.json").read_text())
    assert res["selection"]["variantes"]["disposition"]["reussis"] == 20
    assert "autre disposition" in (dossier / "rapport.html").read_text()


def passation_selection_parfaite():
    import test_banc_analyse
    return test_banc_analyse.passation(actives=("fixation", "selection"))


def test_options_disposition_et_derive_mal_utilisees(capsys):
    with pytest.raises(SystemExit):
        app.main(["--disposition", "grille=2x2"])
    assert "--analyser" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        app.main(["--analyser", "x", "--disposition", "grille=abc"])
    assert "grille" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        app.main(["--derive-y", "300"])
    assert "--simulation" in capsys.readouterr().err


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_passation_simulee_avec_derive_et_recal_direct(tmp_path, monkeypatch, capsys, sans_navigateur):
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
              "--graine", "5", "--etapes", "fixation", "--derive-y", "600", "--recal-direct",
              "--sortie", str(tmp_path / "res")])
    (dossier,) = (tmp_path / "res").iterdir()
    session, lignes = analyse.charger(dossier)
    assert session["recal_direct"] is True
    assert "ap" in (dossier / "mesures.csv").read_text().splitlines()[0]
    assert any(np.isfinite(li["fl"]) for li in lignes)


class TrackerLandmarks(FauxTracker):
    """Tracker v2 : diag porte les landmarks utiles de l'image."""
    def step(self):
        super().step()
        lmk = np.full((5, 3), float(self.frame_id), dtype=np.float32)
        self.diag = dict(ap=0.3, bv=0.1, lum=100.0, ox=1.0, oy=-2.0, roll=0.5, lmk=lmk)
        return True


def test_landmarks_d_usage_enregistres(fenetre, tmp_path):
    cfg, ecran, rendu = fenetre
    tr = TrackerLandmarks((0.3, 0.6))
    essais = [protocole.Essai("fixation", 0, 0.1, cible=(0.3, 0.6))]
    p = app.Passation(cfg, ecran, tr, rendu, [phase_courte("fixation", essais)], auto=True, session={},
                      dossier=tmp_path / "pass")
    p.phase(p.phases[0], 1, 1)
    assert p.lignes and len(p.landmarks) == len(p.lignes)
    assert (p.lignes[-1]["ox"], p.lignes[-1]["oy"], p.lignes[-1]["roll"]) == (1.0, -2.0, 0.5)
    p.sauver_landmarks()
    d = np.load(tmp_path / "pass" / "landmarks_usage.npz")
    assert d["landmarks"].shape == (len(p.lignes), 5, 3) and d["landmarks"].dtype == np.float32
    np.testing.assert_allclose(d["t"], [li["t"] for li in p.lignes])
    assert d["bv"][0] == pytest.approx(0.1) and d["ap"][0] == pytest.approx(0.3)
    assert len(d["indices"]) > 0


def test_landmarks_d_usage_absents_sans_tracker_v2(fenetre, tmp_path):
    cfg, ecran, rendu = fenetre
    essais = [protocole.Essai("fixation", 0, 0.05, cible=(0.3, 0.6))]
    p = app.Passation(cfg, ecran, FauxTracker(), rendu, [phase_courte("fixation", essais)], auto=True,
                      session={}, dossier=tmp_path / "pass")
    p.phase(p.phases[0], 1, 1)
    p.sauver_landmarks()
    assert p.landmarks == [] and not (tmp_path / "pass" / "landmarks_usage.npz").exists()
