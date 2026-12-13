import pytest

from eyetracker.azerty import ALTGR, MAJ, MORTES, TOUCHES, frappes, frappes_caractere

CIRC, TREMA = ((), "KEY_LEFTBRACE"), ((MAJ,), "KEY_LEFTBRACE")


@pytest.mark.parametrize("c, attendu", [
    ("a", [((), "KEY_Q")]), ("A", [((MAJ,), "KEY_Q")]), ("z", [((), "KEY_W")]), ("m", [((), "KEY_SEMICOLON")]),
    ("1", [((MAJ,), "KEY_1")]), ("é", [((), "KEY_2")]), ("è", [((), "KEY_7")]), ("à", [((), "KEY_0")]),
    ("ù", [((), "KEY_APOSTROPHE")]), ("ç", [((), "KEY_9")]), ("?", [((MAJ,), "KEY_M")]),
    (".", [((MAJ,), "KEY_COMMA")]), (",", [((), "KEY_M")]), (" ", [((), "KEY_SPACE")]),
    ("€", [((ALTGR,), "KEY_E")]), ("«", [((ALTGR,), "KEY_W")]), ("»", [((ALTGR,), "KEY_X")]),
    ("@", [((ALTGR,), "KEY_0")]), ("|", [((ALTGR,), "KEY_6")]), (">", [((MAJ,), "KEY_102ND")]),
    ("\n", [((), "KEY_ENTER")]),
    # touches mortes : ^ ¨ ` ´ puis la lettre de base
    ("ê", [CIRC, ((), "KEY_E")]), ("Ê", [CIRC, ((MAJ,), "KEY_E")]), ("ô", [CIRC, ((), "KEY_O")]),
    ("ë", [TREMA, ((), "KEY_E")]), ("ï", [TREMA, ((), "KEY_I")]), ("ÿ", [TREMA, ((), "KEY_Y")]),
    ("À", [((ALTGR,), "KEY_BACKSLASH"), ((MAJ,), "KEY_Q")]), ("É", [((ALTGR,), "KEY_M"), ((MAJ,), "KEY_E")]),
    ("¨", [TREMA, ((), "KEY_SPACE")]),
])
def test_caractere(c, attendu):
    assert frappes_caractere(c) == attendu


def contient(liste, sous):
    return any(liste[i:i + len(sous)] == sous for i in range(len(liste)))


def test_phrase_francaise_complete():
    texte = "Bonjour, ça va ? é è à ù ç œ € « »"
    f, manquants = frappes(texte)
    assert manquants == ["œ"]                     # absent de l'AZERTY de base : tapé « oe »
    assert len(f) == len(texte) + 1                # une frappe par caractère, deux pour « oe »
    assert f[:3] == [((MAJ,), "KEY_B"), ((), "KEY_O"), ((), "KEY_N")]
    assert contient(f, [((), "KEY_9"), ((), "KEY_Q")])                                     # ça
    assert contient(f, [((), "KEY_O"), ((), "KEY_E"), ((), "KEY_SPACE"), ((ALTGR,), "KEY_E")])  # oe €
    assert f[-3:] == [((ALTGR,), "KEY_W"), ((), "KEY_SPACE"), ((ALTGR,), "KEY_X")]


def test_replis():
    assert frappes("Ç")[0] == [((MAJ,), "KEY_C")]        # sans cédille : pas de touche morte en AZERTY
    assert frappes("ñ") == ([((), "KEY_N")], ["ñ"])
    assert frappes("…")[0] == [((MAJ,), "KEY_COMMA")] * 3
    assert frappes("a b")[0][1] == ((), "KEY_SPACE")
    assert frappes("😀") == ([], ["😀"])                   # introuvable : ignoré mais signalé


def test_texte_decompose_normalise():
    assert frappes("é")[0] == [((), "KEY_2")]       # e + accent combinant = é


def test_table_coherente():
    for touche, niveaux in TOUCHES.items():
        assert touche.startswith("KEY_") and 1 <= len(niveaux) <= 4
    assert all(m.startswith("KEY_") for mods, m in MORTES.values())
    # chaque caractère direct de la table se retrouve sur sa touche, au niveau annoncé
    for touche, niveaux in TOUCHES.items():
        for c in niveaux.replace("\0", ""):
            ((mods, t),) = frappes_caractere(c)
            assert TOUCHES[t][[(), (MAJ,), (ALTGR,), (ALTGR, MAJ)].index(mods)] == c


@pytest.mark.parametrize("c, attendu", [
    ("Ù", [((ALTGR,), "KEY_BACKSLASH"), ((MAJ,), "KEY_U")]),       # grave morte
    ("È", [((ALTGR,), "KEY_BACKSLASH"), ((MAJ,), "KEY_E")]),
    ("å", [((ALTGR, MAJ), "KEY_LEFTBRACE"), ((), "KEY_Q")]),        # rond en chef
    ("ă", [((ALTGR, MAJ), "KEY_BACKSLASH"), ((), "KEY_Q")]),        # brève
    ("ž", [((ALTGR, MAJ), "KEY_APOSTROPHE"), ((), "KEY_W")]),       # caron
    ("ą", [((ALTGR, MAJ), "KEY_EQUAL"), ((), "KEY_Q")]),            # ogonek
    ("ā", [((ALTGR, MAJ), "KEY_RIGHTBRACE"), ((), "KEY_Q")]),       # macron
    ("\t", [((), "KEY_TAB")]),
    ("$", [((), "KEY_RIGHTBRACE")]), ("£", [((MAJ,), "KEY_RIGHTBRACE")]),
    ("~", [((MAJ,), "KEY_GRAVE")]), ("#", [((ALTGR,), "KEY_3")]), ("{", [((ALTGR,), "KEY_4")]),
    ("\\", [((ALTGR,), "KEY_8")]), ("^", [((ALTGR,), "KEY_9")]), ("]", [((ALTGR,), "KEY_MINUS")]),
    ("<", [((), "KEY_102ND")]),                                      # niveau le plus simple
])
def test_caracteres_supplementaires(c, attendu):
    assert frappes_caractere(c) == attendu


@pytest.mark.parametrize("c", ["´", "˘", "˝", "ˇ", "˛", "¯"])
def test_diacritiques_seuls_morte_puis_espace(c):
    (morte, espace) = frappes_caractere(c)
    assert morte in MORTES.values() and espace == ((), "KEY_SPACE")


@pytest.mark.parametrize("c", ["😀", "ñ", "Ç", "œ", "日"])
def test_caractere_introuvable_renvoie_none(c):
    assert frappes_caractere(c) is None


@pytest.mark.parametrize("texte, attendu", [
    ("Œ", "OE"), ("a–b", "a-b"), ("a—b", "a-b"), ("a‐b", "a-b"), ("1−2", "1-2"),
    ("a :", "a :"), ("a ;", "a ;"), ("a b", "a b"),
])
def test_replis_typographiques(texte, attendu):
    f, manquants = frappes(texte)
    assert f == frappes(attendu)[0]
    assert len(manquants) == 1


def test_texte_vide():
    assert frappes("") == ([], [])


def test_manquants_dans_l_ordre_et_repetes():
    assert frappes("ñœñ")[1] == ["ñ", "œ", "ñ"]
