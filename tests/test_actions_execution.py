"""Exécution des actions de base (clavier, lancer, attendre, interface) et de l'Executeur.

Rien de réel : clavier, sous-processus et attente sont remplacés par des enregistreurs."""
import queue
import subprocess
from types import SimpleNamespace

import pytest

from eyetracker import actions


@pytest.fixture
def ctx():
    return SimpleNamespace(vers_interface=queue.Queue())


def messages(q):
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return out


# --- Clavier -----------------------------------------------------------------------------------
def test_touches_envoie_chaque_raccourci_en_majuscules(monkeypatch, ctx):
    envoyes = []
    monkeypatch.setattr(actions, "envoyer_combo", envoyes.append)
    actions.touches(ctx, "ctrl+a", "CTRL+C", "F5")
    assert envoyes == [["CTRL", "A"], ["CTRL", "C"], ["F5"]]


def test_ecrire_envoie_le_texte_tel_quel(monkeypatch, ctx):
    envoyes = []
    monkeypatch.setattr(actions, "envoyer_texte", envoyes.append)
    actions.ecrire(ctx, "Bonjour, ça va ?")
    assert envoyes == ["Bonjour, ça va ?"]


def test_placeholders_clavier_affichent_dans_la_console(capsys):
    actions.envoyer_combo(["CTRL", "C"])
    actions.envoyer_texte("é")
    sortie = capsys.readouterr().out
    assert "[CLAVIER] combo CTRL+C" in sortie
    assert "[CLAVIER] texte 'é'" in sortie


# --- lancer / attendre -------------------------------------------------------------------------
def test_lancer_detache_le_programme(monkeypatch, ctx):
    appels = []
    monkeypatch.setattr(actions.subprocess, "Popen", lambda argv, **kw: appels.append((argv, kw)))
    actions.lancer(ctx, "firefox --new-window", "https://exemple.org")
    ((argv, kw),) = appels
    assert argv == ["firefox", "--new-window", "https://exemple.org"]
    assert kw["start_new_session"] is True
    assert kw["stdout"] is subprocess.DEVNULL and kw["stderr"] is subprocess.DEVNULL


def test_lancer_respecte_les_guillemets(monkeypatch, ctx):
    appels = []
    monkeypatch.setattr(actions.subprocess, "Popen", lambda argv, **kw: appels.append(argv))
    actions.lancer(ctx, 'notify-send "Bonjour le monde"')
    assert appels == [["notify-send", "Bonjour le monde"]]


def test_attendre_dort_le_nombre_de_secondes(monkeypatch, ctx):
    durees = []
    monkeypatch.setattr(actions, "time", SimpleNamespace(sleep=durees.append))
    actions.attendre(ctx, "1.5")
    assert durees == [1.5]


# --- Interface ---------------------------------------------------------------------------------
@pytest.mark.parametrize("f, args, commande", [
    (actions.afficher, ["Coucou"], ("message", "Coucou")),
    (actions.ouvrir, ["Raccourcis"], ("ouvrir", "Raccourcis")),
    (actions.retour, [], ("retour",)),
    (actions.accueil, [], ("accueil",)),
    (actions.calibrer, [], ("calibrer",)),
])
def test_actions_d_interface_postent_une_commande(ctx, f, args, commande):
    f(ctx, *args)
    assert messages(ctx.vers_interface) == [commande]


def test_actions_enregistrees_avec_leur_aide():
    for nom, f in actions.ACTIONS.items():
        assert f.nom == nom
        assert f.aide, f"l'action {nom} n'a pas de message d'aide"


def test_decorateur_action_enregistre(monkeypatch):
    monkeypatch.setattr(actions, "ACTIONS", dict(actions.ACTIONS))

    @actions.action("essai", "essai X", verifier=lambda args, menus: "refusé" if args[0] == "non" else None)
    def essai(ctx, x):
        pass

    assert actions.ACTIONS["essai"] is essai
    assert actions.analyser("essai oui", []) == ("essai", ["oui"])
    with pytest.raises(ValueError, match='"essai non" : refusé'):
        actions.analyser("essai non", [])
    with pytest.raises(ValueError, match="Usage : essai X"):
        actions.analyser("essai", [])


# --- Executeur ---------------------------------------------------------------------------------
SENTINELLE = [("afficher", ["fin"])]


def attendre_fin(executeur, delai=5.0):
    """Messages postés vers l'interface jusqu'au message « fin » (séquence sentinelle)."""
    out = []
    while True:
        m = executeur.vers_interface.get(timeout=delai)
        if m == ("message", "fin"):
            return out
        out.append(m)


@pytest.fixture
def actions_essai(monkeypatch):
    """Actions factices enregistrées pour la durée du test, et journal de leurs appels."""
    journal = []

    def note(ctx, texte):
        journal.append(texte)

    def echec(ctx):
        raise actions.ErreurAction("Lampe injoignable")

    def plante(ctx):
        raise RuntimeError("inattendu")

    for nom, f in (("note", note), ("echec", echec), ("plante", plante)):
        monkeypatch.setitem(actions.ACTIONS, nom, f)
    return journal


def test_executeur_enchaine_les_etapes_dans_l_ordre(actions_essai):
    ex = actions.Executeur()
    ex.lancer([("note", ["a"]), ("ouvrir", ["Raccourcis"]), ("note", ["b"])])
    ex.lancer(SENTINELLE)
    assert attendre_fin(ex) == [("ouvrir", "Raccourcis")]
    assert actions_essai == ["a", "b"]


def test_executeur_erreur_prevue_affiche_et_interrompt_la_sequence(actions_essai, capsys):
    ex = actions.Executeur()
    ex.lancer([("note", ["a"]), ("echec", []), ("note", ["jamais"])])
    ex.lancer(SENTINELLE)
    assert attendre_fin(ex) == [("message", "Lampe injoignable")]
    assert actions_essai == ["a"]
    assert "[ERREUR] action echec" in capsys.readouterr().out


def test_executeur_survit_a_une_action_qui_plante(actions_essai):
    ex = actions.Executeur()
    ex.lancer([("plante", [])])
    ex.lancer([("note", ["après"])])   # la séquence suivante s'exécute quand même
    ex.lancer(SENTINELLE)
    assert attendre_fin(ex) == [("message", "Erreur : plante")]
    assert actions_essai == ["après"]


@pytest.mark.xfail(strict=True, reason="bug suspecté: Executeur._boucle (actions.py:100-102) n'interrompt pas "
                                       "la séquence après une exception inattendue, contrairement à ErreurAction "
                                       "(« on n'enchaîne pas la suite de la séquence après un échec »)")
def test_executeur_exception_inattendue_interrompt_la_sequence(actions_essai):
    ex = actions.Executeur()
    ex.lancer([("plante", []), ("note", ["jamais"])])
    ex.lancer(SENTINELLE)
    attendre_fin(ex)
    assert actions_essai == []
