"""Texte -> suite de frappes sur un clavier AZERTY français (disposition xkb « fr », variante de base).

Sert au futur backend clavier bas niveau (uinput / python-evdev) : uinput envoie des codes de
touches PHYSIQUES, que le système traduit ensuite avec la disposition active. Pour taper « é »
il faut donc savoir que c'est la touche du 2 (KEY_2) en AZERTY. Les backends wtype et
`xdotool type` reçoivent directement le texte Unicode et n'ont pas besoin de cette table.

Une frappe est un couple (modificateurs, touche), avec les noms de python-evdev
(ecodes.KEY_xxx), ex : (("KEY_RIGHTALT",), "KEY_E") pour « € » (AltGr+E).

Caractères accentués absents du clavier (ê, ë, É, À...) : touche morte puis lettre de base
(^ puis e -> ê). Caractères introuvables : remplacement explicite (œ -> oe, … -> ...), sinon lettre
sans accent (Ç -> C, ñ -> n), sinon ignorés ; frappes() les signale pour un message dans la console.
"""
import unicodedata

MAJ, ALTGR = "KEY_LEFTSHIFT", "KEY_RIGHTALT"
NIVEAUX = ((), (MAJ,), (ALTGR,), (ALTGR, MAJ))   # normal, Maj, AltGr, AltGr+Maj

# Touche physique (nom evdev) -> caractères des 4 niveaux ; « \0 » = touche morte ou rien (voir MORTES).
# Repris de /usr/share/X11/xkb/symbols/fr (basic), qui inclut « latin » et « pc ».
TOUCHES = {
    "KEY_GRAVE": "²~¬¬",
    "KEY_1": "&1¹¡", "KEY_2": "é2~⅛", "KEY_3": '"3#£', "KEY_4": "'4{$", "KEY_5": "(5[⅜",
    "KEY_6": "-6|⅝", "KEY_7": "è7`⅞", "KEY_8": "_8\\™", "KEY_9": "ç9^±", "KEY_0": "à0@°",
    "KEY_MINUS": ")°]¿", "KEY_EQUAL": "=+}\0",
    "KEY_Q": "aAæÆ", "KEY_W": "zZ«<", "KEY_E": "eE€¢", "KEY_R": "rR¶®", "KEY_T": "tTŧŦ",
    "KEY_Y": "yY←¥", "KEY_U": "uU↓↑", "KEY_I": "iI→ı", "KEY_O": "oOøØ", "KEY_P": "pPþÞ",
    "KEY_LEFTBRACE": "\0\0\0\0", "KEY_RIGHTBRACE": "$£¤\0",
    "KEY_A": "qQ@Ω", "KEY_S": "sSßẞ", "KEY_D": "dDðÐ", "KEY_F": "fFđª", "KEY_G": "gGŋŊ",
    "KEY_H": "hHħĦ", "KEY_J": "jJ\0\0", "KEY_K": "kKĸ&", "KEY_L": "lLłŁ", "KEY_SEMICOLON": "mMµº",
    "KEY_APOSTROPHE": "ù%\0\0", "KEY_BACKSLASH": "*µ\0\0",
    "KEY_102ND": "<>|¦", "KEY_Z": "wWłŁ", "KEY_X": "xX»>", "KEY_C": "cC¢©", "KEY_V": "vV„‚",
    "KEY_B": "bB“‘", "KEY_N": "nN”’", "KEY_M": ",?\0\0", "KEY_COMMA": ";.•×", "KEY_DOT": ":/·÷",
    "KEY_SLASH": "!§\0\0",
    "KEY_SPACE": " ", "KEY_ENTER": "\n", "KEY_TAB": "\t",
}

# Touches mortes : diacritique combinant (Unicode) -> frappe qui le produit
MORTES = {
    "\u0302": ((), "KEY_LEFTBRACE"),                # ^  circonflexe
    "\u0308": ((MAJ,), "KEY_LEFTBRACE"),            # ¨  tréma
    "\u030a": ((ALTGR, MAJ), "KEY_LEFTBRACE"),      # °  rond (å)
    "\u0300": ((ALTGR,), "KEY_BACKSLASH"),          # `  grave (À, È, Ù)
    "\u0306": ((ALTGR, MAJ), "KEY_BACKSLASH"),      # ˘  brève
    "\u0301": ((ALTGR,), "KEY_M"),                  # ´  aigu (É)
    "\u030b": ((ALTGR, MAJ), "KEY_M"),              # ˝  double aigu
    "\u030c": ((ALTGR, MAJ), "KEY_APOSTROPHE"),     # ˇ  caron
    "\u0328": ((ALTGR, MAJ), "KEY_EQUAL"),          # ˛  ogonek
    "\u0304": ((ALTGR, MAJ), "KEY_RIGHTBRACE"),     # ¯  macron
    "\u0323": ((ALTGR,), "KEY_SLASH"),              # point souscrit
    "\u0307": ((ALTGR, MAJ), "KEY_SLASH"),          # point suscrit
}
ESPACANTS = {"¨": "\u0308", "´": "\u0301", "˘": "\u0306", "˝": "\u030b", "ˇ": "\u030c", "˛": "\u0328",
             "¯": "\u0304"}  # diacritique seul : touche morte puis espace

# Remplacements des caractères absents de la disposition (typographie courante)
REPLI = {"œ": "oe", "Œ": "OE", "…": "...", "–": "-", "—": "-", "‐": "-", "−": "-", "\u00a0": " ",
         "\u202f": " ", "\u2009": " "}

# Caractère -> frappe directe, au niveau le plus simple (> : Maj+< plutôt que AltGr+Maj+X)
DIRECT = {}
for _n, _mods in enumerate(NIVEAUX):
    for _touche, _niveaux in TOUCHES.items():
        if _n < len(_niveaux) and _niveaux[_n] != "\0":
            DIRECT.setdefault(_niveaux[_n], (_mods, _touche))


def frappes_caractere(c):
    """Frappes pour un caractère, ou None s'il ne peut pas être tapé tel quel."""
    if c in DIRECT:
        return [DIRECT[c]]
    if c in ESPACANTS:
        return [MORTES[ESPACANTS[c]], DIRECT[" "]]
    d = unicodedata.normalize("NFD", c)
    if len(d) == 2 and d[0] in DIRECT and d[1] in MORTES:
        return [MORTES[d[1]], DIRECT[d[0]]]
    return None


def frappes(texte):
    """Texte -> (liste de frappes, caractères approchés ou ignorés).

    Le texte est d'abord normalisé (NFC) : un « e » suivi d'un accent combinant devient « é »."""
    out, manquants = [], []
    for c in unicodedata.normalize("NFC", texte):
        f = frappes_caractere(c)
        if f is None:
            manquants.append(c)
            remplacement = REPLI.get(c)
            if remplacement is None:  # lettre sans son accent (Ç -> C), sinon rien
                base = unicodedata.normalize("NFD", c)[0]
                remplacement = base if base != c and base in DIRECT else ""
            f = [x for r in remplacement for x in frappes_caractere(r)]
        out.extend(f)
    return out, manquants
