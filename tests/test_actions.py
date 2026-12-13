import pytest

from eyetracker import actions

MENUS = ["principal", "Raccourcis"]


@pytest.mark.parametrize("texte, attendu", [
    ("touches CTRL+C", ("touches", ["CTRL+C"])),
    ("touches CTRL+A CTRL+C", ("touches", ["CTRL+A", "CTRL+C"])),
    ('ecrire "Bonjour !"', ("ecrire", ["Bonjour !"])),
    ("ouvrir Raccourcis", ("ouvrir", ["Raccourcis"])),
    ("attendre 1.5", ("attendre", ["1.5"])),
    ("retour", ("retour", [])),
])
def test_analyser_actions_valides(texte, attendu):
    assert actions.analyser(texte, MENUS) == attendu


@pytest.mark.parametrize("texte, message", [
    ("", "action vide"),
    ("toucher CTRL+C", 'voulais-tu dire "touches"'),
    ("touches CTRL+ZZ", "inconnue"),
    ("ouvrir Inexistant", "n'existe pas"),
    ("attendre 120", "entre 0 et 60"),
    ("retour en_trop", "mauvais nombre d'arguments"),
    ('ecrire "non fermé', "guillemets mal fermés"),
])
def test_analyser_actions_invalides(texte, message):
    with pytest.raises(ValueError, match=message):
        actions.analyser(texte, MENUS)


def test_est_navigation():
    assert actions.est_navigation([("touches", ["CTRL+C"]), ("ouvrir", ["Raccourcis"])])
    assert not actions.est_navigation([("touches", ["CTRL+C"])])


def test_est_navigation_retour_et_accueil():
    assert actions.est_navigation([("retour", [])])
    assert actions.est_navigation([("attendre", ["1"]), ("accueil", [])])
    assert not actions.est_navigation([])


# --- Analyse : toutes les actions -------------------------------------------------------------
@pytest.mark.parametrize("texte, attendu", [
    ("touches ctrl+maj+t", ("touches", ["ctrl+maj+t"])),       # minuscules acceptées
    ("touches F12 ALTGR+E SUPER", ("touches", ["F12", "ALTGR+E", "SUPER"])),
    ("touches RETOUR_ARRIERE PAGE_BAS", ("touches", ["RETOUR_ARRIERE", "PAGE_BAS"])),
    ("lancer firefox", ("lancer", ["firefox"])),
    ('lancer "firefox --new-window"', ("lancer", ["firefox --new-window"])),
    ("lancer firefox --private-window", ("lancer", ["firefox", "--private-window"])),
    ("attendre 0", ("attendre", ["0"])),
    ("attendre 60", ("attendre", ["60"])),
    ('afficher "Salut à tous"', ("afficher", ["Salut à tous"])),
    ("accueil", ("accueil", [])),
    ("calibrer", ("calibrer", [])),
    ('parler "Bonjour"', ("parler", ["Bonjour"])),
    ('ouvrir "principal"', ("ouvrir", ["principal"])),
])
def test_analyser_autres_actions_valides(texte, attendu):
    assert actions.analyser(texte, MENUS) == attendu


@pytest.mark.parametrize("texte, message", [
    ("touches", "au moins un raccourci"),
    ("touches CTRL+", 'touche "" inconnue'),
    ("touches CTRL+C ALT+ZZ", 'touche "ZZ" inconnue'),
    ("attendre", "mauvais nombre d'arguments"),
    ("attendre abc", "entre 0 et 60"),
    ("attendre -1", "entre 0 et 60"),
    ("attendre 60.01", "entre 0 et 60"),
    ("ecrire", "mauvais nombre d'arguments"),
    ("ecrire deux mots", "mauvais nombre d'arguments"),
    ("lancer", "mauvais nombre d'arguments"),
    ("ouvrir", "mauvais nombre d'arguments"),
    ("ouvrir Racourcis", 'voulais-tu dire "Raccourcis"'),
    ("calibrer maintenant", "mauvais nombre d'arguments"),
    ("zzzzzz", "disponibles : "),
])
def test_analyser_autres_actions_invalides(texte, message):
    with pytest.raises(ValueError, match=message):
        actions.analyser(texte, MENUS)


def test_analyser_message_d_usage():
    with pytest.raises(ValueError, match="Usage : attendre 1.5"):
        actions.analyser("attendre", MENUS)


def test_analyser_valeur_non_texte():
    """Une action écrite comme un nombre dans le YAML (action: 5) donne une erreur lisible."""
    with pytest.raises(ValueError, match='action "5" inconnue'):
        actions.analyser(5, MENUS)


def test_action_inconnue_liste_les_actions_disponibles():
    with pytest.raises(ValueError) as e:
        actions.analyser("zzzzzz", MENUS)
    for nom in ("touches", "http_get", "gpio_allumer", "knx_allumer", "telegram", "parler"):
        assert nom in str(e.value)


# --- GPIO --------------------------------------------------------------------------------------
@pytest.mark.parametrize("texte", [
    "gpio_allumer 17", "gpio_allumer GPIO17", "gpio_allumer gpio4", "gpio_allumer 0", "gpio_allumer 27",
    "gpio_eteindre 17", "gpio_basculer 17",
    "gpio_impulsion 17 0.5", "gpio_impulsion 17 0.01", "gpio_impulsion 17 60",
    "gpio_intensite 18 0", "gpio_intensite 18 100", "gpio_intensite 18 42.5",
    "gpio_lire 4", 'gpio_lire 4 "Porte"',
])
def test_analyser_gpio_valide(texte):
    assert actions.analyser(texte, MENUS)[0] == texte.split()[0]


@pytest.mark.parametrize("texte, message", [
    ("gpio_allumer 28", "broche « 28 » invalide"),
    ("gpio_allumer GPIO-1", "invalide"),
    ("gpio_allumer abc", "invalide"),
    ("gpio_allumer 17.5", "invalide"),
    ("gpio_allumer 117", "invalide"),
    ("gpio_allumer", "mauvais nombre d'arguments"),
    ("gpio_allumer 17 18", "mauvais nombre d'arguments"),
    ("gpio_impulsion 17", "mauvais nombre d'arguments"),
    ("gpio_impulsion 17 0", "la durée doit être un nombre entre 0.01 et 60"),
    ("gpio_impulsion 17 61", "la durée"),
    ("gpio_impulsion 17 abc", "reçu « abc »"),
    ("gpio_impulsion 99 1", "broche"),
    ("gpio_intensite 18 101", "l'intensité doit être un nombre entre 0 et 100"),
    ("gpio_intensite 18 -1", "l'intensité"),
    ("gpio_intensite 18 nan", "l'intensité"),
    ("gpio_lire 4 Porte en_trop", "mauvais nombre d'arguments"),
])
def test_analyser_gpio_invalide(texte, message):
    with pytest.raises(ValueError, match=message):
        actions.analyser(texte, MENUS)


@pytest.mark.parametrize("texte, attendu", [("17", 17), ("GPIO17", 17), ("gpio3", 3), (" 05 ", 5), (4, 4)])
def test_broche(texte, attendu):
    assert actions._broche(texte) == attendu


# --- HTTP --------------------------------------------------------------------------------------
@pytest.mark.parametrize("texte", [
    "http_get 192.168.1.20/relay/0?turn=on",
    "http_get http://lampe.local/on",
    "http_get HTTPS://exemple.org/api",
    "http_get 192.168.1.20:8080/on",
    "http_post 192.168.1.20/api",
    "http_post 192.168.1.20/api etat=on niveau=3",
    """http_post 192.168.1.20/api '{"etat": "on"}'""",
    """http_post 192.168.1.20/api '[1, 2]'""",
    'http_post 192.168.1.20/api "un texte libre"',
    "http_put 192.168.1.20/api etat=off",
    "http_lire 192.168.1.30/temperature",
    'http_lire 192.168.1.30/temperature "Salon"',
])
def test_analyser_http_valide(texte):
    assert actions.analyser(texte, MENUS)[0] == texte.split()[0]


@pytest.mark.parametrize("texte, message", [
    ('http_get ""', "adresse «  » invalide"),
    ('http_get "192.168.1.20/a b"', "invalide"),
    ("http_get /chemin/seul", "invalide"),
    ("http_get http://", "invalide"),
    ("http_get", "mauvais nombre d'arguments"),
    ("http_get 192.168.1.20/on etat=on", "mauvais nombre d'arguments"),
    ("""http_post 192.168.1.20/api '{"etat": }'""", "le contenu JSON est invalide"),
    ("""http_put 192.168.1.20/api '{etat: "on"}'""", "JSON est invalide"),
    ("http_lire 192.168.1.30/t Salon en_trop", "mauvais nombre d'arguments"),
])
def test_analyser_http_invalide(texte, message):
    with pytest.raises(ValueError, match=message):
        actions.analyser(texte, MENUS)


@pytest.mark.xfail(strict=True, reason="bug: _verifier_http ne vérifie pas le port (urlsplit(...).port n'est "
                                       "jamais lu) ; l'adresse est acceptée puis échoue à chaque clic")
@pytest.mark.parametrize("adresse", ["192.168.1.20:abc/on", "192.168.1.20:99999/on"])
def test_analyser_http_port_invalide(adresse):
    with pytest.raises(ValueError, match="invalide"):
        actions.analyser(f"http_get {adresse}", MENUS)


@pytest.mark.parametrize("texte, attendu", [
    ("192.168.1.20/on", "http://192.168.1.20/on"),
    ("http://a.local", "http://a.local"),
    ("HTTPS://a.local", "HTTPS://a.local"),
])
def test_url_ajoute_http(texte, attendu):
    assert actions._url(texte) == attendu


@pytest.mark.parametrize("args, attendu", [
    ([], (None, None)),
    (['{"etat": "on"}'], (b'{"etat": "on"}', "application/json")),
    (['  [1, 2]'], (b'  [1, 2]', "application/json")),
    (["etat=on", "niveau=3", "actif=true", "x=null"],
     (b'{"etat": "on", "niveau": 3, "actif": true, "x": null}', "application/json")),
    (['nom="Le salon"'], (b'{"nom": "Le salon"}', "application/json")),
    (["url=a=b"], (b'{"url": "a=b"}', "application/json")),     # seul le premier « = » sépare
    (["bonjour", "le", "monde"], (b"bonjour le monde", "text/plain; charset=utf-8")),
    (["etat=on", "texte"], (b"etat=on texte", "text/plain; charset=utf-8")),  # mélange : texte brut
    (["été"], ("été".encode(), "text/plain; charset=utf-8")),
])
def test_corps(args, attendu):
    assert actions._corps(args) == attendu


def test_corps_json_invalide():
    with pytest.raises(ValueError):
        actions._corps(['{"a": }'])


@pytest.mark.xfail(strict=True, reason='bug: _corps teste `args[0].lstrip()[:1] in "{["` ; une chaîne vide '
                                       'est toujours « dans » une autre, donc "" est pris pour du JSON invalide')
@pytest.mark.parametrize("arg", ["", "   "])
def test_corps_texte_vide_n_est_pas_du_json(arg):
    assert actions._corps([arg]) == (arg.encode(), "text/plain; charset=utf-8")


# --- KNX ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("texte", [
    "knx_allumer 6/0/8", "knx_eteindre 6/0/8", "knx_allumer 0/0/0", "knx_allumer 31/7/255",
    "knx_ecrire 6/0/8 1", "knx_ecrire 6/0/8 0", "knx_ecrire 6/0/8 63",
])
def test_analyser_knx_valide(texte):
    assert actions.analyser(texte, MENUS)[0] == texte.split()[0]


@pytest.mark.parametrize("texte, message", [
    ("knx_allumer 32/0/0", "adresse de groupe KNX « 32/0/0 » invalide"),
    ("knx_allumer 6/8/0", "invalide"),
    ("knx_allumer 6/0/256", "invalide"),
    ("knx_allumer 6-0-8", "invalide"),
    ("knx_allumer 6/0", "invalide"),
    ("knx_allumer 6/0/8 1", "mauvais nombre d'arguments"),
    ("knx_ecrire 6/0/8", "mauvais nombre d'arguments"),
    ("knx_ecrire 6/0/8 64", "la valeur doit être un nombre entre 0 et 63"),
    ("knx_ecrire 6/0/8 -1", "la valeur"),
    ("knx_ecrire 6/0/8 1.5", "la valeur doit être un entier"),
    ("knx_ecrire 6/0/8 abc", "reçu « abc »"),
    ("knx_ecrire 40/0/8 1", "adresse de groupe"),
])
def test_analyser_knx_invalide(texte, message):
    with pytest.raises(ValueError, match=message):
        actions.analyser(texte, MENUS)


@pytest.mark.parametrize("texte, attendu", [("6/0/8", "6/0/8"), (" 06/0/008 ", "6/0/8"), ("31/7/255", "31/7/255")])
def test_groupe_knx_normalise(texte, attendu):
    assert actions._groupe_knx(texte) == attendu


# --- CAN ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("texte", [
    "can_envoyer 123", "can_envoyer 123 01 FF 00", "can_envoyer 0x123 01FF00", "can_envoyer 123#01FF00",
    "can_envoyer 123#", "can_envoyer 1ABCDEF0 01.02.03", "can_envoyer 7FF 01:02",
    "can_envoyer 123 01 02 03 04 05 06 07 08",
    "can_lire 123", 'can_lire 123 "Capteur"',
])
def test_analyser_can_valide(texte):
    assert actions.analyser(texte, MENUS)[0] == texte.split()[0]


@pytest.mark.parametrize("texte, message", [
    ("can_envoyer", "il faut au moins l'identifiant"),
    ("can_envoyer XYZ", "identifiant CAN « XYZ » invalide"),
    ("can_envoyer 0x", "invalide"),
    ("can_envoyer 20000000", "invalide"),                 # > 0x1FFFFFFF
    ("can_envoyer 123 01 02 03 04 05 06 07 08 09", "jusqu'à 8 octets"),
    ("can_envoyer 123 1FF", "données CAN invalides"),     # nombre impair de chiffres
    ("can_envoyer 123#0G", "données CAN invalides"),
    ("can_lire GG", "identifiant CAN"),
    ("can_lire", "mauvais nombre d'arguments"),
])
def test_analyser_can_invalide(texte, message):
    with pytest.raises(ValueError, match=message):
        actions.analyser(texte, MENUS)


@pytest.mark.parametrize("texte, attendu", [
    ("123", (0x123, False)), ("0x7FF", (0x7FF, False)), ("7ff", (0x7FF, False)),
    ("800", (0x800, True)),                   # > 0x7FF : étendu
    ("0123", (0x123, True)),                  # plus de 3 chiffres : étendu
    ("1FFFFFFF", (0x1FFFFFFF, True)),
])
def test_can_id(texte, attendu):
    assert actions._can_id(texte) == attendu


@pytest.mark.parametrize("args, attendu", [
    ([], b""), (["01", "FF", "00"], b"\x01\xff\x00"), (["01FF00"], b"\x01\xff\x00"),
    (["01.ff.00"], b"\x01\xff\x00"), (["01:FF"], b"\x01\xff"),
])
def test_can_donnees(args, attendu):
    assert actions._can_donnees(args) == attendu


@pytest.mark.xfail(strict=True, reason="bug suspecté: _can_donnees concatène les arguments avant de lire les "
                                       "octets ; « can_envoyer 123 1 2 » envoie l'octet 0x12 au lieu de 01 02")
def test_can_donnees_octets_d_un_chiffre():
    try:
        donnees = actions._can_donnees(["1", "2"])
    except ValueError:
        return  # refuser serait aussi acceptable
    assert donnees == b"\x01\x02"


@pytest.mark.parametrize("args, attendu", [
    (["123#01FF"], ["123", "01FF"]), (["123#01", "FF"], ["123", "01", "FF"]),
    (["123", "01"], ["123", "01"]), ([], []),
])
def test_can_args_syntaxe_cansend(args, attendu):
    assert list(actions._can_args(args)) == attendu


def test_hex():
    assert actions._hex(b"\x01\xff\x00") == "01 FF 00"
    assert actions._hex(b"") == ""


# --- Telegram ----------------------------------------------------------------------------------
@pytest.fixture
def telegram_configure(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    actions.configurer(telegram={"jeton": "123:abc", "destinataires": {"Famille": 111, "Groupe": -100}})


@pytest.mark.parametrize("texte", ['telegram "Bonjour"', 'telegram "Bonjour" Famille', 'telegram "Bonjour" tous'])
def test_analyser_telegram_valide(telegram_configure, texte):
    assert actions.analyser(texte, MENUS)[0] == "telegram"


@pytest.mark.parametrize("texte, message", [
    ('telegram "Bonjour" Familel', 'voulais-tu dire "Famille"'),
    ('telegram "Bonjour" Zzz', r"connus : Famille, Groupe, tous"),
    ('telegram "   "', "le message est vide"),
    ("telegram", "mauvais nombre d'arguments"),
    ('telegram "a" Famille en_trop', "mauvais nombre d'arguments"),
])
def test_analyser_telegram_invalide(telegram_configure, texte, message):
    with pytest.raises(ValueError, match=message):
        actions.analyser(texte, MENUS)


def test_analyser_telegram_sans_destinataire(monkeypatch):
    actions.configurer(telegram={"jeton": "123:abc", "destinataires": {}})
    with pytest.raises(ValueError, match="aucun destinataire"):
        actions.analyser('telegram "Bonjour"', MENUS)


def test_analyser_telegram_sans_jeton(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    actions.configurer(telegram={"jeton": "", "destinataires": {"Famille": 111}})
    with pytest.raises(ValueError, match="jeton du bot absent"):
        actions.analyser('telegram "Bonjour"', MENUS)


def test_analyser_telegram_jeton_par_variable_d_environnement(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "999:env")
    actions.configurer(telegram={"jeton": "", "destinataires": {"Famille": 111}})
    assert actions.analyser('telegram "Bonjour"', MENUS) == ("telegram", ["Bonjour"])
    assert actions._jeton_telegram() == "999:env"


def test_jeton_du_fichier_prioritaire_sur_l_environnement(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "999:env")
    actions.configurer(telegram={"jeton": "123:fichier"})
    assert actions._jeton_telegram() == "123:fichier"


# --- Réglages des actions ------------------------------------------------------------------------
def test_etat_est_une_copie():
    actions.configurer(voix={"vitesse": 1.0}, telegram={"jeton": ""})
    copie = actions.etat()
    copie["voix"]["vitesse"] = 3.0
    copie["telegram"]["jeton"] = "modifié"
    assert actions.etat()["voix"]["vitesse"] == 1.0
    assert actions.etat()["telegram"]["jeton"] == ""


def test_configurer_met_a_jour_partiellement():
    actions.configurer(voix={"vitesse": 2.0})
    etat = actions.etat()
    assert etat["voix"]["vitesse"] == 2.0
    assert set(etat["voix"]) == {"piper", "modele", "vitesse", "lecteur"}
    actions.configurer()  # rien à changer
    assert actions.etat() == etat
