"""Actions HTTP, Telegram et synthèse vocale (Piper) : réseau et sous-processus sont simulés."""
import io
import json
import os
import queue
import subprocess
import urllib.error
from types import SimpleNamespace

import pytest

from eyetracker import actions


@pytest.fixture
def ctx():
    return SimpleNamespace(vers_interface=queue.Queue())


class Reponse:
    def __init__(self, corps=b""):
        self.corps, self.lu_avec = corps, None

    def read(self, n=-1):
        self.lu_avec = n
        return self.corps if n < 0 else self.corps[:n]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def erreur_http(code, corps=b""):
    return urllib.error.HTTPError("https://exemple", code, "erreur", {}, io.BytesIO(corps))


# --- HTTP --------------------------------------------------------------------------------------
@pytest.fixture
def http(monkeypatch):
    """Remplace l'opener HTTP (sans proxy) par un faux qui enregistre les requêtes."""
    etat = SimpleNamespace(requetes=[], reponse=Reponse(b"ok"))

    def ouvrir(req, timeout):
        etat.requetes.append((req, timeout))
        if isinstance(etat.reponse, BaseException):
            raise etat.reponse
        return etat.reponse
    monkeypatch.setattr(actions, "_http", SimpleNamespace(open=ouvrir))
    return etat


def test_http_get(http, ctx):
    actions.http_get(ctx, "192.168.1.20/relay/0?turn=on")
    ((req, delai),) = http.requetes
    assert req.full_url == "http://192.168.1.20/relay/0?turn=on"
    assert req.get_method() == "GET" and req.data is None
    assert req.get_header("User-agent") == "eye-tracker"
    assert not req.has_header("Content-type")
    assert delai == actions.HTTP_DELAI_S


def test_http_post_cle_valeur_en_json(http, ctx):
    actions.http_post(ctx, "https://lampe.local/api", "etat=on", "niveau=3")
    req, _ = http.requetes[0]
    assert req.full_url == "https://lampe.local/api" and req.get_method() == "POST"
    assert json.loads(req.data) == {"etat": "on", "niveau": 3}
    assert req.get_header("Content-type") == "application/json"


def test_http_post_sans_contenu(http, ctx):
    actions.http_post(ctx, "192.168.1.20/api")
    req, _ = http.requetes[0]
    assert req.get_method() == "POST" and req.data is None


def test_http_put_texte_brut(http, ctx):
    actions.http_put(ctx, "192.168.1.20/api", "bonjour", "le", "monde")
    req, _ = http.requetes[0]
    assert req.get_method() == "PUT" and req.data == b"bonjour le monde"
    assert req.get_header("Content-type") == "text/plain; charset=utf-8"


@pytest.mark.parametrize("erreur, message", [
    (erreur_http(404), "192.168.1.20 a répondu erreur 404"),
    (erreur_http(500), "erreur 500"),
    (urllib.error.URLError("refused"), "192.168.1.20 injoignable"),
    (TimeoutError(), "injoignable"),
    (ConnectionResetError(), "injoignable"),
])
def test_http_erreurs_reseau(http, ctx, erreur, message):
    http.reponse = erreur
    with pytest.raises(actions.ErreurAction, match=message):
        actions.http_get(ctx, "192.168.1.20:8080/on")


@pytest.mark.parametrize("corps, nom, attendu", [
    (b"21.5", None, "21.5"),
    (b"  21.5\n  degres \r\n", "Salon", "Salon : 21.5 degres"),
    (b"", None, "(réponse vide)"),
    (b"x" * 100, None, "x" * 57 + "..."),
    (b"x" * 60, None, "x" * 60),
    ("café".encode() + b"\xff", None, "café�"),          # octets invalides remplacés
])
def test_http_lire_affiche_la_reponse_sur_une_ligne(http, ctx, corps, nom, attendu):
    http.reponse = Reponse(corps)
    actions.http_lire(ctx, "192.168.1.30/temperature", nom)
    assert ctx.vers_interface.get_nowait() == ("message", attendu)


def test_http_lire_taille_limitee(http, ctx):
    http.reponse = Reponse(b"a" * (actions.HTTP_TAILLE_MAX + 10))
    actions.http_lire(ctx, "192.168.1.30/t")
    assert http.reponse.lu_avec == actions.HTTP_TAILLE_MAX


# --- Telegram ----------------------------------------------------------------------------------
JETON = "123456:SECRET-jeton"


@pytest.fixture
def telegram(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    actions.configurer(telegram={"jeton": JETON, "destinataires": {"Famille": 111, "Canal": "@mon_canal"}})
    etat = SimpleNamespace(requetes=[], reponses=[])

    def urlopen(req, timeout):
        etat.requetes.append((req, timeout))
        r = etat.reponses.pop(0) if etat.reponses else Reponse(b'{"ok": true}')
        if isinstance(r, BaseException):
            raise r
        return r
    monkeypatch.setattr(actions.urllib.request, "urlopen", urlopen)
    return etat


def corps(req):
    return json.loads(req.data)


def test_telegram_premier_destinataire_par_defaut(telegram, ctx):
    actions.telegram(ctx, "Bonjour")
    ((req, delai),) = telegram.requetes
    assert req.full_url == f"https://api.telegram.org/bot{JETON}/sendMessage"
    assert req.get_method() == "POST" and req.get_header("Content-type") == "application/json"
    assert corps(req) == {"chat_id": 111, "text": "Bonjour"}
    assert delai == actions.TELEGRAM_DELAI_S
    assert ctx.vers_interface.get_nowait() == ("message", "Message envoyé")


def test_telegram_destinataire_nomme(telegram, ctx):
    actions.telegram(ctx, "Coucou", "Canal")
    assert corps(telegram.requetes[0][0]) == {"chat_id": "@mon_canal", "text": "Coucou"}


def test_telegram_tous(telegram, ctx):
    actions.telegram(ctx, "Alerte", "tous")
    assert [corps(r)["chat_id"] for r, _ in telegram.requetes] == [111, "@mon_canal"]
    assert ctx.vers_interface.get_nowait() == ("message", "Message envoyé (2)")


def test_telegram_jeton_de_l_environnement(telegram, ctx, monkeypatch):
    actions.configurer(telegram={"jeton": ""})
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "999:env")
    actions.telegram(ctx, "Bonjour")
    assert telegram.requetes[0][0].full_url == "https://api.telegram.org/bot999:env/sendMessage"


@pytest.mark.parametrize("code, message", [
    (401, "jeton du bot refusé"),
    (404, "jeton du bot refusé"),
    (400, "destinataire injoignable"),
    (403, "destinataire injoignable"),
    (429, "Telegram : erreur 429"),
])
def test_telegram_erreurs_http(telegram, ctx, capsys, code, message):
    telegram.reponses.append(erreur_http(code, b'{"ok": false, "description": "Detail de l\'API"}'))
    with pytest.raises(actions.ErreurAction, match=message):
        actions.telegram(ctx, "Bonjour")
    sortie = capsys.readouterr().out
    assert f"erreur {code} : Detail de l'API" in sortie
    assert JETON not in sortie                        # le jeton ne doit jamais apparaître
    assert ctx.vers_interface.empty()


def test_telegram_erreur_http_corps_non_json(telegram, ctx):
    telegram.reponses.append(erreur_http(502, b"<html>Bad gateway</html>"))
    with pytest.raises(actions.ErreurAction, match="erreur 502"):
        actions.telegram(ctx, "Bonjour")


@pytest.mark.parametrize("erreur", [urllib.error.URLError("Name or service not known"), TimeoutError(), OSError()])
def test_telegram_injoignable(telegram, ctx, capsys, erreur):
    telegram.reponses.append(erreur)
    with pytest.raises(actions.ErreurAction, match="Telegram injoignable"):
        actions.telegram(ctx, "Bonjour")
    assert JETON not in capsys.readouterr().out


def test_telegram_tous_s_arrete_au_premier_echec(telegram, ctx):
    telegram.reponses.append(erreur_http(403))
    with pytest.raises(actions.ErreurAction):
        actions.telegram(ctx, "Alerte", "tous")
    assert len(telegram.requetes) == 1


# --- Synthèse vocale (Piper) ---------------------------------------------------------------------
@pytest.fixture
def voix(monkeypatch, tmp_path):
    """Piper « installé » (shutil.which le trouve), modèle présent, subprocess.run simulé :
    l'appel à piper crée le .wav demandé (sauf si `etat.creer_wav` est faux)."""
    modele = tmp_path / "fr.onnx"
    modele.write_bytes(b"")
    actions.configurer(voix={"piper": "piper", "modele": str(modele), "vitesse": 1.0, "lecteur": "aplay -q"})
    monkeypatch.setattr(actions, "_piper_simule", None)
    etat = SimpleNamespace(appels=[], modele=str(modele), creer_wav=True, piper=None, lecteur=None,
                           installes={"piper", "pw-play", "paplay", "aplay"})
    monkeypatch.setattr(actions.shutil, "which", lambda nom: f"/usr/bin/{nom}" if nom in etat.installes else None)

    def run(argv, **kw):
        etat.appels.append((argv, kw))
        if "-f" in argv:                               # piper
            if isinstance(etat.piper, BaseException):
                raise etat.piper
            if etat.creer_wav:
                with open(argv[argv.index("-f") + 1], "wb") as f:
                    f.write(b"RIFF")
            return etat.piper or subprocess.CompletedProcess(argv, 0, "", "")
        if isinstance(etat.lecteur, BaseException):
            raise etat.lecteur
        return subprocess.CompletedProcess(argv, 0)
    monkeypatch.setattr(actions.subprocess, "run", run)
    return etat


def test_parler_synthetise_puis_joue(voix, ctx, capsys):
    actions.configurer(voix={"vitesse": 2.0})
    actions.parler(ctx, "Bonjour à tous")
    (piper, kw_piper), (lecteur, kw_lecteur) = voix.appels
    wav = piper[piper.index("-f") + 1]
    assert piper == ["piper", "-m", voix.modele, "-f", wav, "--length_scale", "0.500"]
    assert kw_piper["input"] == "Bonjour à tous" and kw_piper["timeout"] == actions.PIPER_DELAI_S
    assert lecteur == ["aplay", "-q", wav] and kw_lecteur["check"] is True
    assert not os.path.exists(wav)                   # dossier temporaire supprimé
    assert "[VOIX] 'Bonjour à tous'" in capsys.readouterr().out


def test_parler_commande_piper_avec_arguments(voix, ctx):
    actions.configurer(voix={"piper": "python -m piper"})
    voix.installes.add("python")                     # seul le premier mot est cherché dans le PATH
    actions.parler(ctx, "a")
    assert voix.appels[0][0][:3] == ["python", "-m", "piper"]


def test_parler_sans_piper_simule(voix, ctx, capsys):
    voix.installes.discard("piper")
    actions.parler(ctx, "Bonjour")
    actions.parler(ctx, "Encore")
    assert voix.appels == [] and actions._piper_simule is True
    sortie = capsys.readouterr().out
    assert sortie.count("piper non installé") == 1
    assert "[VOIX simulée] 'Encore'" in sortie


def test_parler_piper_disparu_au_lancement_simule(voix, ctx, capsys):
    voix.piper = FileNotFoundError("piper")
    actions.parler(ctx, "Bonjour")
    assert actions._piper_simule is True
    assert "[VOIX simulée] 'Bonjour'" in capsys.readouterr().out


def test_parler_modele_vide(voix, ctx):
    actions.configurer(voix={"modele": ""})
    with pytest.raises(actions.ErreurAction, match="voix.modele vide"):
        actions.parler(ctx, "Bonjour")


def test_parler_modele_introuvable(voix, ctx, tmp_path):
    actions.configurer(voix={"modele": str(tmp_path / "absent.onnx")})
    with pytest.raises(actions.ErreurAction, match="modèle Piper introuvable"):
        actions.parler(ctx, "Bonjour")


def test_parler_piper_ne_repond_pas(voix, ctx):
    voix.piper = subprocess.TimeoutExpired("piper", 30)
    with pytest.raises(actions.ErreurAction, match="Piper ne répond pas"):
        actions.parler(ctx, "Bonjour")


def test_parler_echec_de_piper(voix, ctx, capsys):
    voix.piper = subprocess.CompletedProcess([], 1, "", "Traceback\nRuntimeError: modèle corrompu\n")
    voix.creer_wav = False
    with pytest.raises(actions.ErreurAction, match="échec de la synthèse"):
        actions.parler(ctx, "Bonjour")
    assert "[VOIX] piper : RuntimeError: modèle corrompu" in capsys.readouterr().out


def test_parler_piper_sans_fichier_wav(voix, ctx):
    voix.creer_wav = False                            # code 0 mais aucun fichier produit
    with pytest.raises(actions.ErreurAction, match="échec de la synthèse"):
        actions.parler(ctx, "Bonjour")
    assert len(voix.appels) == 1


@pytest.mark.parametrize("erreur", [subprocess.CalledProcessError(1, "aplay"), FileNotFoundError("aplay")])
def test_parler_lecture_impossible(voix, ctx, erreur):
    voix.lecteur = erreur
    with pytest.raises(actions.ErreurAction, match="lecture audio impossible"):
        actions.parler(ctx, "Bonjour")


@pytest.mark.xfail(strict=True, reason="bug: voix.piper vide (accepté par config) -> shlex.split('')[0] lève "
                                       "IndexError dans parler (actions.py:681) au lieu d'une erreur lisible")
def test_parler_commande_piper_vide(voix, ctx):
    actions.configurer(voix={"piper": ""})
    try:
        actions.parler(ctx, "Bonjour")
    except actions.ErreurAction:
        pass


def test_lecteur_configure(voix):
    actions.configurer(voix={"lecteur": "paplay --volume 30000"})
    assert actions._lecteur() == ["paplay", "--volume", "30000"]


@pytest.mark.parametrize("installes, attendu", [
    ({"pw-play", "paplay", "aplay"}, ["pw-play"]),
    ({"paplay", "aplay"}, ["paplay"]),
    ({"aplay"}, ["aplay"]),
])
def test_lecteur_automatique_par_ordre_de_preference(voix, installes, attendu):
    actions.configurer(voix={"lecteur": ""})
    voix.installes = installes
    assert actions._lecteur() == attendu


def test_aucun_lecteur_audio(voix):
    actions.configurer(voix={"lecteur": ""})
    voix.installes = set()
    with pytest.raises(actions.ErreurAction, match="Aucun lecteur audio"):
        actions._lecteur()
