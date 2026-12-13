"""Actions GPIO, KNX et CAN : gpiozero, knxtool et SocketCAN sont remplacés par des faux."""
import errno
import queue
import socket
import struct
import subprocess
import sys
from types import SimpleNamespace

import pytest

from eyetracker import actions


@pytest.fixture
def ctx():
    return SimpleNamespace(vers_interface=queue.Queue())


# --- GPIO --------------------------------------------------------------------------------------
class FauxAppareil:
    crees = []

    def __init__(self, broche):
        self.broche, self.value, self.appels, self.ferme = broche, 0, [], False
        FauxAppareil.crees.append(self)

    def on(self):
        self.appels.append("on")

    def off(self):
        self.appels.append("off")

    def toggle(self):
        self.appels.append("toggle")

    def blink(self, **kw):
        self.appels.append(("blink", kw))

    def close(self):
        self.ferme = True


class Sortie(FauxAppareil):
    pass


class Pwm(FauxAppareil):
    pass


class Entree(FauxAppareil):
    pass


class GPIOZeroError(Exception):
    pass


class BadPinFactory(GPIOZeroError):
    pass


class PinInUse(GPIOZeroError):
    pass


def faux_gpiozero(erreur=None):
    """Module gpiozero factice ; `erreur` est levée à la création des appareils si donnée."""
    def classe(base):
        if erreur is None:
            return base

        def fabrique(broche):
            raise erreur
        return fabrique
    return SimpleNamespace(DigitalOutputDevice=classe(Sortie), PWMOutputDevice=classe(Pwm),
                           DigitalInputDevice=classe(Entree), GPIOZeroError=GPIOZeroError,
                           BadPinFactory=BadPinFactory)


@pytest.fixture
def gpio(monkeypatch):
    """État GPIO vierge ; renvoie une fonction pour choisir le module (False = simulation)."""
    FauxAppareil.crees = []
    monkeypatch.setattr(actions, "_gpio_appareils", {})
    monkeypatch.setattr(actions, "_gpio_simule", {})

    def choisir(module):
        monkeypatch.setattr(actions, "_gpio_module", module)
    choisir(False)
    return choisir


def test_gpio_simule_allumer_eteindre_basculer(gpio, ctx, capsys):
    actions.gpio_allumer(ctx, "GPIO17")
    assert actions._gpio_simule[17] == 1
    actions.gpio_eteindre(ctx, "17")
    assert actions._gpio_simule[17] == 0
    actions.gpio_basculer(ctx, "17")
    assert actions._gpio_simule[17] == 1
    actions.gpio_basculer(ctx, "17")
    assert actions._gpio_simule[17] == 0
    assert "[GPIO simulé] GPIO17 allumée" in capsys.readouterr().out


def test_gpio_simule_basculer_une_broche_jamais_utilisee_l_allume(gpio, ctx):
    actions.gpio_basculer(ctx, "5")
    assert actions._gpio_simule[5] == 1


def test_gpio_simule_impulsion_et_intensite(gpio, ctx, capsys):
    actions.gpio_impulsion(ctx, "17", "0.5")
    assert actions._gpio_simule[17] == 0
    actions.gpio_intensite(ctx, "18", "40")
    assert actions._gpio_simule[18] == pytest.approx(0.4)
    sortie = capsys.readouterr().out
    assert "impulsion de 0.5 s" in sortie and "intensité 40 %" in sortie


def test_gpio_simule_lire(gpio, ctx):
    actions.gpio_lire(ctx, "4")
    actions.gpio_allumer(ctx, "4")
    actions.gpio_lire(ctx, "GPIO4", "Porte")
    assert ctx.vers_interface.get_nowait() == ("message", "GPIO4 : bas")
    assert ctx.vers_interface.get_nowait() == ("message", "Porte : haut")


def test_gpio_sans_gpiozero_passe_en_simulation(gpio, ctx, monkeypatch, capsys):
    gpio(None)                                        # pas encore essayé
    monkeypatch.setitem(sys.modules, "gpiozero", None)  # import gpiozero -> ImportError
    actions.gpio_allumer(ctx, "17")
    assert actions._gpio_module is False
    assert actions._gpio_simule == {17: 1}
    assert "gpiozero non installé" in capsys.readouterr().out


def test_gpio_charge_gpiozero_au_premier_usage(gpio, ctx, monkeypatch):
    gpio(None)
    module = faux_gpiozero()
    monkeypatch.setitem(sys.modules, "gpiozero", module)
    actions.gpio_allumer(ctx, "17")
    assert actions._gpio_module is module
    assert FauxAppareil.crees[0].appels == ["on"]


def test_gpio_reel_sortie(gpio, ctx):
    gpio(faux_gpiozero())
    actions.gpio_allumer(ctx, "17")
    actions.gpio_eteindre(ctx, "17")
    actions.gpio_basculer(ctx, "GPIO17")
    actions.gpio_impulsion(ctx, "17", "0.25")
    (app,) = FauxAppareil.crees                       # un seul objet, réutilisé
    assert isinstance(app, Sortie) and app.broche == 17
    assert app.appels == ["on", "off", "toggle",
                          ("blink", {"on_time": 0.25, "off_time": 0, "n": 1, "background": True})]
    assert actions._gpio_simule == {}


def test_gpio_reel_changement_d_usage_recree_l_appareil(gpio, ctx):
    gpio(faux_gpiozero())
    actions.gpio_allumer(ctx, "18")
    actions.gpio_intensite(ctx, "18", "40")
    sortie, pwm = FauxAppareil.crees
    assert sortie.ferme and isinstance(pwm, Pwm)
    assert pwm.value == pytest.approx(0.4)
    assert actions._gpio_appareils[18] == ("pwm", pwm)


def test_gpio_reel_lire(gpio, ctx):
    gpio(faux_gpiozero())
    actions.gpio_lire(ctx, "4")
    (entree,) = FauxAppareil.crees
    assert isinstance(entree, Entree)
    entree.value = 1
    actions.gpio_lire(ctx, "4", "Porte")
    assert ctx.vers_interface.get_nowait() == ("message", "GPIO4 : bas")
    assert ctx.vers_interface.get_nowait() == ("message", "Porte : haut")


def test_gpio_machine_sans_gpio_passe_en_simulation(gpio, ctx, capsys):
    gpio(faux_gpiozero(BadPinFactory("aucune")))
    actions.gpio_allumer(ctx, "17")
    assert actions._gpio_module is False
    assert actions._gpio_simule == {17: 1}
    assert "pas de GPIO sur cette machine" in capsys.readouterr().out


def test_gpio_broche_occupee_leve_erreur_action(gpio, ctx):
    gpio(faux_gpiozero(PinInUse("pin 17 is already in use")))
    with pytest.raises(actions.ErreurAction, match=r"GPIO17 indisponible \(pin 17 is already in use\)"):
        actions.gpio_allumer(ctx, "17")
    assert actions._gpio_appareils == {}


@pytest.mark.xfail(strict=True, reason="bug: actions.py:280 `e or type(e).__name__` ; une exception est toujours "
                                       "vraie, donc le nom de la classe n'est jamais affiché si le message est vide")
def test_gpio_erreur_sans_message_affiche_le_type(gpio, ctx):
    gpio(faux_gpiozero(PinInUse()))
    with pytest.raises(actions.ErreurAction, match=r"GPIO17 indisponible \(PinInUse\)"):
        actions.gpio_allumer(ctx, "17")


# --- KNX ---------------------------------------------------------------------------------------
@pytest.fixture
def knx(monkeypatch):
    """subprocess.run factice ; renvoie la liste des appels et une fonction pour fixer la réponse."""
    monkeypatch.setattr(actions, "_knx_simule", None)
    appels, reponse = [], {"valeur": subprocess.CompletedProcess([], 0, "", "")}

    def run(argv, **kw):
        appels.append((argv, kw))
        r = reponse["valeur"]
        if isinstance(r, BaseException):
            raise r
        return r
    monkeypatch.setattr(actions.subprocess, "run", run)
    return SimpleNamespace(appels=appels, repondre=lambda r: reponse.update(valeur=r))


def test_knx_allumer_eteindre_ecrire(knx, ctx, capsys):
    actions.knx_allumer(ctx, "6/0/8")
    actions.knx_eteindre(ctx, "06/0/08")
    actions.knx_ecrire(ctx, "31/7/255", "07")
    assert [a for a, _ in knx.appels] == [
        ["knxtool", "groupswrite", "ip:", "6/0/8", "1"],
        ["knxtool", "groupswrite", "ip:", "6/0/8", "0"],
        ["knxtool", "groupswrite", "ip:", "31/7/255", "7"],
    ]
    kw = knx.appels[0][1]
    assert kw["timeout"] == actions.KNX_DELAI_S and kw["capture_output"] is True
    assert "[KNX] 6/0/8 <- 1 (allumer)" in capsys.readouterr().out


def test_knx_url_configurable(knx, ctx, monkeypatch):
    monkeypatch.setattr(actions, "KNX_URL", "ip:192.168.1.50")
    actions.knx_allumer(ctx, "1/2/3")
    assert knx.appels[0][0][2] == "ip:192.168.1.50"


def test_knx_sans_knxtool_passe_en_simulation(knx, ctx, capsys):
    knx.repondre(FileNotFoundError("knxtool"))
    actions.knx_allumer(ctx, "6/0/8")
    assert actions._knx_simule is True
    actions.knx_eteindre(ctx, "6/0/8")
    assert len(knx.appels) == 1                      # on n'essaie plus knxtool
    sortie = capsys.readouterr().out
    assert "knxtool non installé" in sortie
    assert "[KNX simulé] 6/0/8 <- 0 (éteindre)" in sortie


def test_knx_pas_de_reponse_du_bus(knx, ctx):
    knx.repondre(subprocess.TimeoutExpired("knxtool", 3))
    with pytest.raises(actions.ErreurAction, match="KNX 6/0/8 : pas de réponse du bus"):
        actions.knx_allumer(ctx, "6/0/8")


def test_knx_bus_non_connecte(knx, ctx, capsys):
    knx.repondre(subprocess.CompletedProcess([], 1, "", "ligne 1\nConnection refused\n"))
    with pytest.raises(actions.ErreurAction, match="Bus KNX non connecté"):
        actions.knx_allumer(ctx, "6/0/8")
    assert "[KNX] 6/0/8 : Connection refused" in capsys.readouterr().out


def test_knx_echec_sans_message(knx, ctx, capsys):
    knx.repondre(subprocess.CompletedProcess([], 2, "", ""))
    with pytest.raises(actions.ErreurAction):
        actions.knx_allumer(ctx, "6/0/8")
    assert "[KNX] 6/0/8 : 2" in capsys.readouterr().out


# --- CAN ---------------------------------------------------------------------------------------
class FauxSocketCan:
    def __init__(self, recu=None, erreur_envoi=None):
        self.envoyes, self.options, self.delai, self.ferme = [], [], None, False
        self.recu, self.erreur_envoi = recu, erreur_envoi

    def send(self, trame):
        if self.erreur_envoi:
            raise self.erreur_envoi
        self.envoyes.append(trame)

    def recv(self, taille):
        if isinstance(self.recu, BaseException):
            raise self.recu
        return self.recu

    def setsockopt(self, *args):
        self.options.append(args)

    def settimeout(self, d):
        self.delai = d

    def close(self):
        self.ferme = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@pytest.fixture
def can(monkeypatch):
    """_can_socket factice : renvoie `etat.socket` (None = SocketCAN absent) et compte les ouvertures."""
    monkeypatch.setattr(actions, "_can_envoi", None)
    etat = SimpleNamespace(socket=FauxSocketCan(), ouvertures=0)

    def ouvrir():
        etat.ouvertures += 1
        return etat.socket
    monkeypatch.setattr(actions, "_can_socket", ouvrir)
    return etat


def trame(octets):
    return actions._CAN_TRAME.unpack(octets)


def test_can_envoyer_trame_standard(can, ctx, capsys):
    actions.can_envoyer(ctx, "123", "01", "FF", "00")
    (t,) = can.socket.envoyes
    assert trame(t) == (0x123, 3, b"\x01\xff\x00" + b"\0" * 5)
    assert "[CAN] can0 123#01FF00" in capsys.readouterr().out


def test_can_envoyer_syntaxe_cansend_et_identifiant_etendu(can, ctx):
    actions.can_envoyer(ctx, "1ABCDEF0#0102")
    actions.can_envoyer(ctx, "7FF#")
    t1, t2 = can.socket.envoyes
    assert trame(t1) == (0x1ABCDEF0 | actions._CAN_EFF, 2, b"\x01\x02" + b"\0" * 6)
    assert trame(t2) == (0x7FF, 0, b"\0" * 8)
    assert can.ouvertures == 1                       # socket réutilisé


def test_can_envoyer_sans_socketcan_simule(can, ctx, capsys):
    can.socket = None
    actions.can_envoyer(ctx, "123", "01")
    actions.can_envoyer(ctx, "123", "02")
    assert actions._can_envoi is False and can.ouvertures == 1
    sortie = capsys.readouterr().out
    assert "SocketCAN indisponible" in sortie and "[CAN simulé] can0 123#02" in sortie


def test_can_envoyer_echec_ferme_et_reessaie(can, ctx):
    tombe = FauxSocketCan(erreur_envoi=OSError(errno.ENOBUFS, "No buffer space available"))
    can.socket = tombe
    with pytest.raises(actions.ErreurAction, match=r"Bus CAN : envoi impossible \(No buffer space available\)"):
        actions.can_envoyer(ctx, "123", "01")
    assert tombe.ferme and actions._can_envoi is None
    can.socket = FauxSocketCan()
    actions.can_envoyer(ctx, "123", "01")            # nouvel essai : nouvelle ouverture
    assert can.ouvertures == 2 and len(can.socket.envoyes) == 1


@pytest.mark.skipif(not hasattr(socket, "SOL_CAN_RAW"), reason="SocketCAN absent sur cette plateforme")
def test_can_lire_affiche_les_octets_et_filtre_l_identifiant(can, ctx):
    can.socket = FauxSocketCan(recu=actions._CAN_TRAME.pack(0x123, 2, b"\x01\xff".ljust(8, b"\0")))
    actions.can_lire(ctx, "123", "Capteur")
    assert ctx.vers_interface.get_nowait() == ("message", "Capteur : 01 FF")
    ((niveau, option, filtre),) = can.socket.options
    assert (niveau, option) == (socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER)
    assert struct.unpack("=II", filtre) == (0x123, 0x7FF | actions._CAN_EFF)
    assert can.socket.delai == actions.CAN_DELAI_S and can.socket.ferme


@pytest.mark.skipif(not hasattr(socket, "SOL_CAN_RAW"), reason="SocketCAN absent sur cette plateforme")
def test_can_lire_identifiant_etendu_et_trame_vide(can, ctx):
    can.socket = FauxSocketCan(recu=actions._CAN_TRAME.pack(0x1ABCDEF0 | actions._CAN_EFF, 0, b"\0" * 8))
    actions.can_lire(ctx, "1ABCDEF0")
    assert ctx.vers_interface.get_nowait() == ("message", "CAN 1ABCDEF0 : (vide)")
    filtre = can.socket.options[0][2]
    assert struct.unpack("=II", filtre) == (0x1ABCDEF0 | actions._CAN_EFF, 0x1FFFFFFF | actions._CAN_EFF)


@pytest.mark.skipif(not hasattr(socket, "SOL_CAN_RAW"), reason="SocketCAN absent sur cette plateforme")
@pytest.mark.parametrize("erreur, message", [
    (socket.timeout(), "Capteur : aucune trame reçue en 2 s"),
    (OSError(errno.ENETDOWN, "Network is down"), r"Bus CAN : lecture impossible \(Network is down\)"),
])
def test_can_lire_erreurs(can, ctx, erreur, message):
    can.socket = FauxSocketCan(recu=erreur)
    with pytest.raises(actions.ErreurAction, match=message):
        actions.can_lire(ctx, "123", "Capteur")
    assert can.socket.ferme


def test_can_lire_sans_socketcan_simule(can, ctx):
    can.socket = None
    actions.can_lire(ctx, "123")
    assert ctx.vers_interface.get_nowait() == ("message", "CAN 123 : (simulé)")


def test_can_socket_absent_sur_la_plateforme(monkeypatch):
    monkeypatch.setattr(actions, "socket", SimpleNamespace())   # pas d'AF_CAN (Windows, macOS)
    assert actions._can_socket() is None


def test_can_socket_interface_absente(monkeypatch):
    ouverts = []

    class Faux:
        def __init__(self, *args):
            ouverts.append(self)
            self.ferme = False

        def bind(self, adresse):
            assert adresse == ("can0",)
            raise OSError(errno.ENODEV, "No such device")

        def close(self):
            self.ferme = True

    monkeypatch.setattr(actions, "socket", SimpleNamespace(AF_CAN=29, SOCK_RAW=3, CAN_RAW=1, socket=Faux))
    with pytest.raises(actions.ErreurAction, match="Interface can0 absente"):
        actions._can_socket()
    assert ouverts[0].ferme


def test_can_socket_lie_a_l_interface(monkeypatch):
    lies = []

    class Faux:
        def __init__(self, *args):
            self.args = args

        def bind(self, adresse):
            lies.append(adresse)

    monkeypatch.setattr(actions, "socket", SimpleNamespace(AF_CAN=29, SOCK_RAW=3, CAN_RAW=1, socket=Faux))
    monkeypatch.setattr(actions, "CAN_INTERFACE", "vcan0")
    s = actions._can_socket()
    assert s.args == (29, 3, 1) and lies == [("vcan0",)]
