"""Éditeur graphique (pygame) du fichier de configuration de l'interface eye tracker.

Lancement :
    eyetracker-editeur                     # ouvre config/config.yaml du dépôt (créé s'il manque)
    eyetracker-editeur mon_layout.toml     # autre fichier (YAML, TOML ou JSON, selon l'extension)
    eyetracker-editeur --echelle 2         # taille de l'interface (défaut : détectée)
    (équivalent : python -m eyetracker.editeur ...)

Les réglages sont validés en continu avec les mêmes règles que l'application (config.valider) ;
l'aperçu des menus est dessiné par le moteur de rendu de l'application (interface.Rendu).
Raccourcis : Ctrl+S enregistrer, Ctrl+Maj+S enregistrer sous, Ctrl+O ouvrir, Ctrl+N nouveau,
Tab / Maj+Tab champ suivant / précédent, molette pour faire défiler, Ctrl+ / Ctrl- / Ctrl+0 zoom.

Écrans à haute densité (4K...) : la taille de l'interface suit GDK_SCALE / QT_SCALE_FACTOR, ou à
défaut la définition de l'écran ; on peut la forcer avec --echelle 1.5 ou la variable
EYETRACKER_ECHELLE, et l'ajuster en direct avec Ctrl+ / Ctrl-.

L'interface est écrite en « mode immédiat » : à chaque image, chaque widget est redessiné et
renvoie sa valeur (éventuellement modifiée par la souris ou le clavier).
"""
import copy
import math
import os
import re
import shlex
import sys
import time
from collections import deque
from types import SimpleNamespace

import pygame

from . import actions, config
from . import editeur_modele as modele
from .chemins import DOSSIER_CONFIG
from .interface import Rendu, melanger

# --- Couleurs de l'éditeur -------------------------------------------------------------------
FOND = (17, 19, 24)
PANNEAU = (23, 26, 32)
CARTE = (34, 38, 47)
CARTE_SURVOL = (44, 49, 61)
CONTOUR = (52, 57, 70)
CHAMP = (20, 22, 28)
TEXTE = (236, 238, 243)
DOUX = (140, 146, 160)
ACCENT = (79, 142, 247)
ERREUR = (229, 72, 77)
SUCCES = (48, 164, 108)
ALERTE = (247, 160, 60)

HAUT_BARRE = 60
LARG_NAV = 210
ONGLETS = [("menus", "Menus"), ("ecran", "Écran"), ("reglages", "Comportement"), ("avance", "Avancé"),
           ("voix", "Synthèse vocale"), ("telegram", "Telegram")]
ECHELLE_DIALOGUES = [1.0]   # mis à jour par l'éditeur (boîtes de dialogue tkinter)
TYPES_CONFIG = [("Configuration", "*.yaml *.yml *.toml *.json"), ("Tous les fichiers", "*")]


# =============================================================================================
#  Boîte à outils d'interface (mode immédiat)
# =============================================================================================
def echelle_auto():
    """Facteur d'échelle de l'interface (2 = tout deux fois plus grand), pour les écrans à haute
    densité. Ordre : variable EYETRACKER_ECHELLE, puis GDK_SCALE / QT_SCALE_FACTOR (réglage du
    bureau), puis une estimation d'après la définition de l'écran (2160 lignes -> 2)."""
    try:
        return min(4.0, max(0.5, float(os.environ["EYETRACKER_ECHELLE"])))
    except (KeyError, ValueError):
        pass
    try:
        _, h = pygame.display.get_desktop_sizes()[0]
    except (pygame.error, IndexError):
        return 1.0
    for variable in ("GDK_SCALE", "QT_SCALE_FACTOR"):
        try:
            v = float(os.environ[variable])
        except (KeyError, ValueError):
            continue
        # si SDL voit déjà l'écran en pixels « logiques » (compositeur qui agrandit), ne pas doubler
        if v > 0 and h / v >= 700:
            return v
    return max(1.0, round(h / 1080 * 4) / 4) if h >= 1800 else 1.0


class Ui:
    """Toute la mise en page se fait en coordonnées « logiques » ; le dessin les multiplie par
    `e` (échelle) pour obtenir les pixels de l'écran. Les polices sont chargées directement à la
    taille physique : le texte reste net à toutes les échelles."""

    def __init__(self, echelle=1.0):
        self.e = echelle
        ECHELLE_DIALOGUES[0] = echelle
        noms = "dejavusans,notosans,liberationsans,freesans,arial"
        self.chemins_police = {False: pygame.font.match_font(noms), True: pygame.font.match_font(noms, bold=True)}
        self._polices, self._textes = {}, {}
        self.focus, self.tampon, self.curseur, self.decalage = None, None, 0, 0
        self.defilements = {}          # clé de zone -> [décalage, hauteur du contenu]
        self.bloque = False            # une fenêtre modale est ouverte : le fond ne réagit plus
        self.clip = None
        self._zones = []               # clips des zones défilantes ouvertes
        self.focus_neuf = False
        self._curseur_souris = None

    def changer_echelle(self, e):
        self.e = min(4.0, max(0.5, e))
        ECHELLE_DIALOGUES[0] = self.e
        self._polices.clear()
        self._textes.clear()
        self.decalage = 0

    # --- conversions logique -> pixels et primitives de dessin ---
    def P(self, r):
        """Rect logique -> Rect en pixels (bords arrondis séparément : pas de trou entre voisins)."""
        x, y, w, h = r if not isinstance(r, pygame.Rect) else (r.x, r.y, r.w, r.h)
        e = self.e
        x0, y0 = round(x * e), round(y * e)
        return pygame.Rect(x0, y0, round((x + w) * e) - x0, round((y + h) * e) - y0)

    def pt(self, p):
        return round(p[0] * self.e), round(p[1] * self.e)

    def ep(self, largeur):
        return max(1, round(largeur * self.e))

    def taille(self):
        w, h = self.ecran.get_size()
        return int(w / self.e), int(h / self.e)

    def rect(self, couleur, r, epaisseur=0, border_radius=0):
        pygame.draw.rect(self.ecran, couleur, self.P(r), self.ep(epaisseur) if epaisseur else 0,
                         border_radius=round(border_radius * self.e))

    def ligne(self, couleur, a, b, epaisseur=1):
        pygame.draw.line(self.ecran, couleur, self.pt(a), self.pt(b), self.ep(epaisseur))

    def lignes(self, couleur, ferme, points, epaisseur=1):
        pygame.draw.lines(self.ecran, couleur, ferme, [self.pt(p) for p in points], self.ep(epaisseur))

    def cercle(self, couleur, centre, rayon):
        pygame.draw.circle(self.ecran, couleur, self.pt(centre), max(1, round(rayon * self.e)))

    def polygone(self, couleur, points):
        pygame.draw.polygon(self.ecran, couleur, [self.pt(p) for p in points])

    def arc(self, couleur, r, debut, fin, epaisseur=1):
        pygame.draw.arc(self.ecran, couleur, self.P(r), debut, fin, self.ep(epaisseur))

    # --- texte ---
    def police(self, taille, gras=False):
        """Police à la taille logique `taille` (chargée à la taille physique)."""
        cle = (taille, gras)
        if cle not in self._polices:
            self._polices[cle] = pygame.font.Font(self.chemins_police[gras], max(6, round(taille * self.e)))
        return self._polices[cle]

    def largeur_texte(self, s, taille=14, gras=False):
        return self.police(taille, gras).size(s)[0] / self.e

    def hauteur_ligne(self, taille=14, gras=False):
        return self.police(taille, gras).get_linesize() / self.e

    def rendu_texte(self, s, taille=14, couleur=TEXTE, gras=False):
        cle = (s, taille, couleur, gras)
        if cle not in self._textes:
            if len(self._textes) > 3000:
                self._textes.clear()
            self._textes[cle] = self.police(taille, gras).render(s, True, couleur)
        return self._textes[cle]

    def ecrire(self, s, pos, taille=14, couleur=TEXTE, gras=False, ancre="topleft", largeur_max=None):
        s = str(s)
        if largeur_max is not None and self.largeur_texte(s, taille, gras) > largeur_max:
            while s and self.largeur_texte(s + "…", taille, gras) > largeur_max:
                s = s[:-1]
            s += "…"
        img = self.rendu_texte(s, taille, couleur, gras)
        rect = img.get_rect(**{ancre: self.pt(pos)})
        self.ecran.blit(img, rect)
        e = self.e
        return pygame.Rect(rect.x / e, rect.y / e, math.ceil(rect.w / e), math.ceil(rect.h / e))

    def couper(self, s, taille, largeur, gras=False):
        pol, lignes, largeur = self.police(taille, gras), [], largeur * self.e
        for para in str(s).split("\n"):
            cur = ""
            for mot in para.split(" "):
                essai = f"{cur} {mot}" if cur else mot
                if pol.size(essai)[0] <= largeur or not cur:
                    cur = essai
                else:
                    lignes.append(cur)
                    cur = mot
            lignes.append(cur)
        return lignes

    def paragraphe(self, s, x, y, largeur, taille=13, couleur=DOUX, gras=False):
        """Texte sur plusieurs lignes ; renvoie le y sous le dernier."""
        h = self.hauteur_ligne(taille, gras)
        for ligne in self.couper(s, taille, largeur, gras):
            self.ecrire(ligne, (x, y), taille, couleur, gras)
            y += h
        return y

    # --- cycle d'une image ---
    def debut(self, evenements, ecran):
        self.ecran = ecran
        mx, my = pygame.mouse.get_pos()
        self.souris = (int(mx / self.e), int(my / self.e))
        self.clic = False
        self.molette = 0.0
        self.touches, self.saisie = [], []
        for e in evenements:
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                self.clic = True
            elif e.type == pygame.MOUSEWHEEL:
                self.molette += getattr(e, "precise_y", e.y)
            elif e.type == pygame.KEYDOWN:
                self.touches.append(e)
            elif e.type == pygame.TEXTINPUT:
                self.saisie.append(e.text)
        self.clic_pris = False
        self.focus_neuf = False
        self.focus_vu = False
        self.focus_clic = False
        self.ids_champs = []
        self.tab = 0
        self.main = False
        self.ibeam = False
        self.infobulle = None

    def fin(self):
        if self.focus is not None and not self.focus_vu and not self.focus_neuf:
            self.focus = None
        if self.clic and not self.focus_clic and not self.focus_neuf:
            self.focus = None
        if self.tab and self.ids_champs:
            i = self.ids_champs.index(self.focus) if self.focus in self.ids_champs else -1
            self.focus = self.ids_champs[(i + self.tab) % len(self.ids_champs)]
            self.tampon = None
        voulu = (pygame.SYSTEM_CURSOR_HAND if self.main else
                 pygame.SYSTEM_CURSOR_IBEAM if self.ibeam else pygame.SYSTEM_CURSOR_ARROW)
        if voulu != self._curseur_souris:
            try:
                pygame.mouse.set_cursor(voulu)
            except pygame.error:
                pass
            self._curseur_souris = voulu

    def donner_focus(self, ident):
        """Active un champ par programme (il peut n'être dessiné qu'à l'image suivante)."""
        self.focus, self.tampon, self.focus_neuf = ident, None, True

    # --- souris ---
    def survol(self, rect):
        return (not self.bloque and rect.collidepoint(self.souris)
                and (self.clip is None or self.clip.collidepoint(self.souris)))

    def cliquer(self, rect):
        if self.clic and not self.clic_pris and self.survol(rect):
            self.clic_pris = True
            return True
        return False

    def avec_clip(self, rect):
        ui = self

        class _Clip:
            def __enter__(self):
                self.ancien_ecran, self.ancien_ui = ui.ecran.get_clip(), ui.clip
                ui.ecran.set_clip(self.ancien_ecran.clip(ui.P(rect)))
                ui.clip = pygame.Rect(rect) if ui.clip is None else ui.clip.clip(rect)

            def __exit__(self, *_):
                ui.ecran.set_clip(self.ancien_ecran)
                ui.clip = self.ancien_ui
        return _Clip()

    # --- zones défilantes ---
    def debut_zone(self, cle, rect):
        """Renvoie le y du haut du contenu (décalé du défilement). Appeler fin_zone ensuite."""
        etat = self.defilements.setdefault(cle, [0.0, 0])
        if self.survol(rect) and self.molette:
            etat[0] -= self.molette * 48
            self.molette = 0
        etat[0] = max(0.0, min(etat[0], max(0, etat[1] - rect.h)))
        clip = self.avec_clip(rect)
        clip.__enter__()
        self._zones.append(clip)
        return rect.y - round(etat[0])

    def fin_zone(self, cle, rect, y_fin):
        self._zones.pop().__exit__()
        etat = self.defilements[cle]
        etat[1] = y_fin - (rect.y - round(etat[0]))
        if etat[1] > rect.h:
            h = max(30, rect.h * rect.h / etat[1])
            y = rect.y + (rect.h - h) * etat[0] / (etat[1] - rect.h)
            self.rect(CONTOUR, (rect.right - 6, y, 4, h), border_radius=2)

    def remonter(self, cle):
        if cle in self.defilements:
            self.defilements[cle][0] = 0

    # --- widgets ---
    def bouton(self, rect, libelle, style="normal", actif=True, taille=14, info=None, gras=False):
        rect = pygame.Rect(rect)
        s = actif and self.survol(rect)
        if s:
            self.main = True
            if info:
                self.infobulle = info
        if style == "accent":
            fond, couleur = (melanger(ACCENT, (255, 255, 255), 0.12) if s else ACCENT), (255, 255, 255)
        elif style == "danger":
            fond, couleur = (ERREUR if s else CARTE), ((255, 255, 255) if s else ERREUR)
        elif style == "discret":
            fond, couleur = (CARTE if s else None), (TEXTE if s else DOUX)
        else:
            fond, couleur = (CARTE_SURVOL if s else CARTE), TEXTE
        if not actif:
            fond, couleur = (PANNEAU if style != "discret" else None), CONTOUR
        if fond is not None:
            self.rect(fond, rect, border_radius=6)
        if libelle.startswith("@"):
            self.icone(libelle[1:], rect.center, couleur)
        else:
            self.ecrire(libelle, rect.center, taille, couleur, gras, ancre="center", largeur_max=rect.w - 8)
        return actif and self.cliquer(rect)

    def icone(self, nom, centre, couleur, t=5):
        """Petites icônes dessinées (les polices du système n'ont pas toujours ✕ ✓ ↺ ⧉)."""
        x, y = centre
        if nom == "fermer":
            self.ligne(couleur, (x - t, y - t), (x + t, y + t), 2)
            self.ligne(couleur, (x - t, y + t), (x + t, y - t), 2)
        elif nom == "ok":
            self.lignes(couleur, False, [(x - t, y), (x - t / 3, y + t * 2 / 3), (x + t, y - t * 2 / 3)], 2)
        elif nom == "dupliquer":
            self.rect(couleur, (x - t, y - t + 3, t + 4, t + 4), 1, border_radius=2)
            self.rect(couleur, (x - t + 4, y - t - 1, t + 4, t + 4), 1, border_radius=2)
        elif nom == "reset":
            self.arc(couleur, (x - t - 2, y - t - 2, 2 * t + 4, 2 * t + 4), math.radians(-200), math.radians(110), 2)
            self.polygone(couleur, [(x - t - 5, y - 3), (x - t + 3, y - 3), (x - t - 1, y + 2)])

    def champ(self, ident, rect, valeur, valide=True, masque=False, indice="", taille=14):
        """Champ de texte d'une ligne. `valide` : booléen ou fonction(texte) -> booléen."""
        rect = pygame.Rect(rect)
        valeur = "" if valeur is None else str(valeur)
        self.ids_champs.append(ident)
        pol = self.police(taille)
        interieur = rect.inflate(-16, 0)
        a_le_focus = self.focus == ident and not self.bloque
        if a_le_focus:
            self.focus_vu = True
            if self.tampon is None:
                self.tampon, self.curseur, self.decalage = valeur, len(valeur), 0
        if self.survol(rect):
            self.ibeam = True
        if self.cliquer(rect):
            self.focus_clic = True
            if not a_le_focus:
                self.focus, self.tampon, self.decalage = ident, valeur, 0
                a_le_focus = True
                self.focus_vu = True
            x = (self.souris[0] - interieur.x) * self.e + self.decalage     # en pixels
            self.curseur = min(range(len(self.tampon) + 1), key=lambda i: abs(pol.size(self.tampon[:i])[0] - x))
        elif self.clic and a_le_focus and self.survol(rect):
            self.focus_clic = True

        if a_le_focus:
            self._editer()
            texte = self.tampon
        else:
            texte = valeur
        ok = valide(texte) if callable(valide) else valide

        bord = ACCENT if a_le_focus else (ERREUR if not ok else (DOUX if self.survol(rect) else CONTOUR))
        self.rect(CHAMP, rect, border_radius=6)
        self.rect(bord, rect, 1 if not (a_le_focus or not ok) else 2, border_radius=6)
        affiche = "•" * len(texte) if masque and not a_le_focus else texte
        pi, pr = self.P(interieur), self.P(rect)    # le défilement du texte se calcule en pixels
        with self.avec_clip(interieur):
            if not affiche and not a_le_focus and indice:
                self.ecrire(indice, (interieur.x, rect.centery), taille, CONTOUR, ancre="midleft")
            if a_le_focus:
                cx = pol.size(affiche[:self.curseur])[0]
                if cx - self.decalage > pi.w - 2:
                    self.decalage = cx - pi.w + 2
                elif cx - self.decalage < 0:
                    self.decalage = cx
            else:
                self.decalage = 0
            if affiche:
                img = self.rendu_texte(affiche, taille, TEXTE)
                self.ecran.blit(img, img.get_rect(midleft=(pi.x - (self.decalage if a_le_focus else 0),
                                                           pr.centery)))
            if a_le_focus and (time.monotonic() * 2) % 2 < 1.3:
                x = pi.x + cx - self.decalage
                d = taille * 0.7 * self.e
                self.ligne(TEXTE, (x, pr.centery - d), (x, pr.centery + d), self.ep(1))
        return texte

    def _editer(self):
        t, c = self.tampon, self.curseur
        for e in self.touches:
            ctrl = e.mod & pygame.KMOD_CTRL
            if e.key == pygame.K_BACKSPACE and c > 0:
                j = _debut_mot(t, c) if ctrl else c - 1
                t, c = t[:j] + t[c:], j
            elif e.key == pygame.K_DELETE and c < len(t):
                t = t[:c] + t[c + 1:]
            elif e.key == pygame.K_LEFT:
                c = _debut_mot(t, c) if ctrl else max(0, c - 1)
            elif e.key == pygame.K_RIGHT:
                c = _fin_mot(t, c) if ctrl else min(len(t), c + 1)
            elif e.key == pygame.K_HOME:
                c = 0
            elif e.key == pygame.K_END:
                c = len(t)
            elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_ESCAPE):
                self.focus = None
            elif e.key == pygame.K_TAB:
                self.tab = -1 if e.mod & pygame.KMOD_SHIFT else 1
            elif ctrl and e.key == pygame.K_v:
                colle = _presse_papiers_lire().replace("\r", "").replace("\n", " ")
                t, c = t[:c] + colle + t[c:], c + len(colle)
            elif ctrl and e.key == pygame.K_c:
                _presse_papiers_ecrire(t)
            elif ctrl and e.key == pygame.K_x:
                _presse_papiers_ecrire(t)
                t, c = "", 0
        for s in self.saisie:
            t, c = t[:c] + s + t[c:], c + len(s)
        self.touches, self.saisie = [], []
        self.tampon, self.curseur = t, c

    def interrupteur(self, rect, valeur):
        rect = pygame.Rect(rect)
        if self.survol(rect):
            self.main = True
        if self.cliquer(rect):
            valeur = not valeur
        self.rect(ACCENT if valeur else CONTOUR, rect, border_radius=rect.h // 2)
        r = rect.h // 2 - 3
        cx = rect.right - r - 3 if valeur else rect.x + r + 3
        self.cercle((255, 255, 255), (cx, rect.centery), r)
        self.ecrire("oui" if valeur else "non", (rect.right + 10, rect.centery), 13, DOUX, ancre="midleft")
        return valeur

    def segments(self, rect, options, valeur):
        rect = pygame.Rect(rect)
        self.rect(CHAMP, rect, border_radius=6)
        w = rect.w / len(options)
        for i, (val, libelle) in enumerate(options):
            r = pygame.Rect(round(rect.x + i * w) + 2, rect.y + 2, round(w) - 4, rect.h - 4)
            choisi = val == valeur
            s = self.survol(r)
            if s and not choisi:
                self.main = True
            if choisi or s:
                self.rect(ACCENT if choisi else CARTE, r, border_radius=5)
            self.ecrire(libelle, r.center, 14, (255, 255, 255) if choisi else TEXTE, ancre="center")
            if self.cliquer(r):
                valeur = val
        return valeur

    def nombre(self, ident, rect, valeur, lo, hi, entier=False, pas=1):
        """Champ numérique avec boutons − / +. Renvoie la valeur (inchangée si la saisie est invalide)."""
        rect = pygame.Rect(rect)

        def lire(t):
            t = t.strip().replace(",", ".")
            try:
                v = int(t) if re.fullmatch(r"-?\d+", t) else (None if entier else float(t))
            except ValueError:
                return None
            return v if v is not None and lo <= v <= hi else None

        rc = pygame.Rect(rect.x, rect.y, rect.w - 60, rect.h)
        texte = self.champ(ident, rc, _format_nombre(valeur), valide=lambda t: lire(t) is not None)
        if self.focus == ident:
            v = lire(texte)
            if v is not None:
                valeur = v
        for k, (signe, sens) in enumerate((("−", -1), ("+", 1))):
            rb = pygame.Rect(rc.right + 4 + k * 30, rect.y, 26, rect.h)
            if self.bouton(rb, signe, taille=16):
                v = valeur + sens * pas
                v = round(v) if entier else round(v, 4)
                if isinstance(valeur, int) and isinstance(pas, int):
                    v = int(v)
                valeur = min(hi, max(lo, v))
        return valeur


def _debut_mot(t, c):
    j = c
    while j > 0 and t[j - 1] == " ":
        j -= 1
    while j > 0 and t[j - 1] != " ":
        j -= 1
    return j


def _fin_mot(t, c):
    j = c
    while j < len(t) and t[j] == " ":
        j += 1
    while j < len(t) and t[j] != " ":
        j += 1
    return j


def _format_nombre(v):
    if isinstance(v, float):
        return repr(round(v, 6))
    return str(v)


def _presse_papiers_lire():
    try:
        return pygame.scrap.get_text() or ""
    except Exception:
        return ""


def _presse_papiers_ecrire(t):
    try:
        pygame.scrap.put_text(t)
    except Exception:
        pass


def dialogue_fichier(enregistrer, initial=None, types=TYPES_CONFIG, titre=None):
    """Boîte de dialogue du système (tkinter). Renvoie un chemin, "" si annulé, None si indisponible."""
    try:
        import tkinter
        from tkinter import filedialog
        racine = tkinter.Tk()
        racine.withdraw()
        racine.tk.call("tk", "scaling", ECHELLE_DIALOGUES[0] * 96 / 72)   # texte lisible en haute densité
        options = dict(filetypes=types, parent=racine)
        if initial:
            options["initialdir"] = os.path.dirname(initial) or "."
            options["initialfile"] = os.path.basename(initial)
        if titre:
            options["title"] = titre
        if enregistrer:
            chemin = filedialog.asksaveasfilename(defaultextension=".yaml", **options)
        else:
            chemin = filedialog.askopenfilename(**options)
        racine.destroy()
        return chemin or ""
    except Exception as e:
        print(f"Boîte de dialogue indisponible ({e}) : saisie du chemin à la main.")
        return None


# =============================================================================================
#  Éditeur
# =============================================================================================
class Editeur:
    def __init__(self, chemin, echelle=None):
        pygame.init()
        pygame.display.set_caption("Éditeur de configuration — eye tracker")
        self.modifie = False
        self.echelle_auto = echelle_auto()
        e = echelle or self.echelle_auto
        try:
            bw, bh = pygame.display.get_desktop_sizes()[0]
        except (pygame.error, IndexError):
            bw, bh = 10 ** 5, 10 ** 5
        taille = (min(round(1360 * e), int(bw * 0.92)), min(round(840 * e), int(bh * 0.88)))
        self.ecran = pygame.display.set_mode(taille, pygame.RESIZABLE)
        pygame.key.set_repeat(380, 35)
        pygame.key.start_text_input()
        try:
            pygame.scrap.init()
        except Exception:
            pass
        self.ui = Ui(e)
        self.horloge = pygame.time.Clock()
        self.onglet = "menus"
        self.modal = None
        self.toast = None
        self.montrer_jeton = False
        self.pages_apercu = {}
        self._apercu = (None, None)
        self.en_cours = True
        self.charger(chemin, premier=True)

    # --- fichier ---
    def charger(self, chemin, premier=False):
        self.chemin = os.path.abspath(chemin) if chemin else None
        avertissements = []
        if self.chemin and os.path.exists(self.chemin):
            try:
                self.doc, avertissements = modele.ouvrir(self.chemin)
                self.reference = self.doc.vers_brut()
            except config.ErreurConfig as e:
                self.doc = modele.Document.exemple()
                self.reference = None
                self.ouvrir_modal("Fichier illisible", [str(e), "",
                                  "L'éditeur démarre sur un exemple. En enregistrant, le fichier sera remplacé "
                                  "(l'ancien contenu est gardé dans un fichier .bak)."])
        else:
            self.doc = modele.Document.exemple()
            self.reference = None   # jamais enregistré : modifié d'office
            if premier and self.chemin:
                self.afficher_toast(f"{os.path.basename(self.chemin)} n'existe pas : exemple chargé", ALERTE)
        if avertissements:
            self.ouvrir_modal("Fichier chargé avec des remarques",
                              ["Ces éléments n'ont pas pu être repris et seront perdus à l'enregistrement :", ""]
                              + [f"• {a}" for a in avertissements])
        self.menu_sel, self.bouton_sel = "principal", (0 if self.doc.menu("principal")["boutons"] else None)
        self.pages_apercu = {}
        self.erreurs, self.brut_valide, self.t_modif, self.a_valider = [], None, 0.0, True
        self.commentaires_perdus = bool(self.chemin and os.path.exists(self.chemin) and self.reference is not None)
        self.ui.focus = None
        for cle in list(self.ui.defilements):
            self.ui.remonter(cle)

    def chemin_validation(self):
        return self.chemin or str(DOSSIER_CONFIG / "config.yaml")

    def dossier(self):
        return os.path.dirname(self.chemin_validation())

    def enregistrer(self, chemin=None, ensuite=None):
        chemin = chemin or self.chemin
        if chemin is None:
            return self.enregistrer_sous(ensuite)
        if os.path.splitext(chemin)[1].lower() not in config.FORMATS:
            chemin += ".yaml"
        brut = self.doc.vers_brut()
        self.valider(brut, force=True, chemin=chemin)
        try:
            sauvegarde = modele.enregistrer(brut, chemin)
        except (OSError, ValueError) as e:
            self.ouvrir_modal("Enregistrement impossible", [str(e)])
            return
        ancien = self.chemin
        self.chemin, self.reference = os.path.abspath(chemin), brut
        if ancien != self.chemin:
            self.a_valider = True    # chemins relatifs (icônes, voix) résolus depuis le nouveau dossier
        nom = os.path.basename(self.chemin)
        if self.erreurs:
            self.afficher_toast(f"{nom} enregistré, mais avec {len(self.erreurs)} erreur(s) : "
                                f"l'application garde son ancienne configuration", ALERTE, 5)
        elif sauvegarde and self.commentaires_perdus:
            self.afficher_toast(f"{nom} enregistré (version précédente, avec ses commentaires : {nom}.bak)", SUCCES, 4)
        else:
            self.afficher_toast(f"{nom} enregistré", SUCCES)
        self.commentaires_perdus = False
        if ensuite:
            ensuite()

    def enregistrer_sous(self, ensuite=None):
        initial = self.chemin or str(DOSSIER_CONFIG / "config.yaml")
        chemin = dialogue_fichier(True, initial)
        if chemin is None:
            self.demander_chemin("Enregistrer sous", initial, lambda c: self.enregistrer(c, ensuite))
        elif chemin:
            self.enregistrer(chemin, ensuite)

    def ouvrir_fichier(self):
        def choisir():
            initial = self.chemin or str(DOSSIER_CONFIG / "config.yaml")
            chemin = dialogue_fichier(False, initial)
            if chemin is None:
                self.demander_chemin("Ouvrir", initial, self.charger)
            elif chemin:
                self.charger(chemin)
        self.si_modifie(choisir)

    def nouveau(self):
        def faire():
            self.charger(None)
            self.afficher_toast("Nouvelle configuration (exemple) : choisis où l'enregistrer avec Ctrl+S")
        self.si_modifie(faire)

    def quitter(self):
        self.si_modifie(lambda: setattr(self, "en_cours", False))

    def si_modifie(self, action):
        """Exécute `action`, après confirmation s'il y a des modifications non enregistrées."""
        if not self.modifie:
            action()
            return
        self.ouvrir_modal("Modifications non enregistrées",
                          ["Les modifications seront perdues si tu continues sans enregistrer."],
                          [("Annuler", "normal", None), ("Ne pas enregistrer", "danger", action),
                           ("Enregistrer", "accent", lambda: self.enregistrer(ensuite=action))])

    # --- modales et messages ---
    def ouvrir_modal(self, titre, lignes, boutons=None, champ=None):
        self.ui.focus = None
        self.modal = {"titre": titre, "lignes": lignes, "boutons": boutons or [("OK", "accent", None)],
                      "champ": champ}

    def demander_chemin(self, titre, initial, suite):
        self.ouvrir_modal(titre, ["Chemin du fichier (.yaml, .toml ou .json) :"],
                          [("Annuler", "normal", None), ("Valider", "accent", lambda: suite(self.modal_valeur))],
                          champ=initial)
        self.ui.donner_focus("modal")

    def afficher_toast(self, texte, couleur=SUCCES, duree=2.5):
        self.toast = (texte, couleur, time.monotonic() + duree)

    # --- boucle ---
    def executer(self):
        while self.en_cours:
            evenements = pygame.event.get()
            for e in evenements:
                if e.type == pygame.QUIT:
                    if self.modal is None:
                        self.quitter()
                elif e.type == pygame.KEYDOWN:
                    self.raccourci(e)
            self.ecran = pygame.display.get_surface()
            self.ui.debut(evenements, self.ecran)
            brut = self.doc.vers_brut()
            self.modifie = brut != self.reference
            self.valider(brut)

            self.ui.bloque = self.modal is not None
            self.dessiner()
            if self.modal is not None:
                self.ui.bloque = False
                self.dessiner_modal()
            self.dessiner_toast()
            self.dessiner_infobulle()
            self.ui.fin()
            pygame.display.flip()
            self.horloge.tick(60)
        pygame.quit()

    def raccourci(self, e):
        ctrl = e.mod & pygame.KMOD_CTRL
        if self.modal is not None:
            if e.key == pygame.K_ESCAPE:
                self.fermer_modal(None)
            elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                accent = [b for b in self.modal["boutons"] if b[1] == "accent"]
                if accent:
                    self.fermer_modal(accent[-1][2])
            return
        if ctrl and e.key == pygame.K_s:
            if e.mod & pygame.KMOD_SHIFT:
                self.enregistrer_sous()
            else:
                self.enregistrer()
        elif ctrl and e.key == pygame.K_o:
            self.ouvrir_fichier()
        elif ctrl and e.key == pygame.K_n:
            self.nouveau()
        elif ctrl and e.key == pygame.K_q:
            self.quitter()
        elif ctrl and e.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
            self.zoomer(self.ui.e + 0.25)
        elif ctrl and e.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.zoomer(self.ui.e - 0.25)
        elif ctrl and (e.key in (pygame.K_0, pygame.K_KP0) or getattr(e, "scancode", None) == pygame.KSCAN_0):
            self.zoomer(self.echelle_auto)

    def zoomer(self, e):
        self.ui.changer_echelle(round(e * 4) / 4)
        self._apercu = (None, None)
        self.afficher_toast(f"Zoom {round(self.ui.e * 100)} %  (Ctrl+0 : automatique, "
                            f"{round(self.echelle_auto * 100)} %)", ACCENT, 1.5)

    def valider(self, brut, force=False, chemin=None):
        """Valide avec les règles de l'application, au plus 0.25 s après la dernière modification."""
        now = time.monotonic()
        if brut != self.brut_valide:
            self.brut_valide, self.t_modif, self.a_valider = copy.deepcopy(brut), now, True
        if not force and (not self.a_valider or now - self.t_modif < 0.25):
            return
        self.a_valider = False
        try:
            config.valider(copy.deepcopy(brut), os.path.abspath(chemin or self.chemin_validation()))
            self.erreurs = []
        except config.ErreurConfig as e:
            self.erreurs = e.erreurs
        except Exception as e:  # un vérificateur qui plante ne doit pas fermer l'éditeur
            self.erreurs = [f"erreur inattendue pendant la validation : {e}"]
        # les vérificateurs des actions (telegram...) lisent ces réglages
        actions.configurer(telegram=copy.deepcopy(brut["telegram"]))

    # --- dessin général ---
    def dessiner(self):
        ui, ecran = self.ui, self.ecran
        w, h = ui.taille()
        ecran.fill(FOND)
        h_erreurs = min(170, 40 + 20 * len(self.erreurs)) if self.erreurs else 0
        contenu = pygame.Rect(LARG_NAV, HAUT_BARRE, w - LARG_NAV, h - HAUT_BARRE - h_erreurs)
        if self.onglet == "menus":
            self.page_menus(contenu)
        else:
            self.page_reglages(contenu, self.onglet)
        if h_erreurs:
            self.panneau_erreurs(pygame.Rect(LARG_NAV, h - h_erreurs, w - LARG_NAV, h_erreurs))
        self.barre(pygame.Rect(0, 0, w, HAUT_BARRE))
        self.navigation(pygame.Rect(0, HAUT_BARRE, LARG_NAV, h - HAUT_BARRE))

    def barre(self, r):
        ui = self.ui
        self.ui.rect(PANNEAU, r)
        self.ui.ligne(CONTOUR, (r.x, r.bottom - 1), (r.right, r.bottom - 1))
        ui.ecrire("Éditeur de configuration", (18, 10), 17, TEXTE, gras=True)
        nom = self.chemin or "nouvelle configuration (pas encore enregistrée)"
        x = ui.ecrire(nom, (18, 34), 12, DOUX, largeur_max=r.w - 700).right
        if self.modifie:
            ui.ecrire("●  modifié", (x + 12, 34), 12, ALERTE)
        boutons = [("Enregistrer", "accent", self.enregistrer, "Ctrl+S"),
                   ("Enregistrer sous…", "normal", self.enregistrer_sous, "Ctrl+Maj+S"),
                   ("Ouvrir…", "normal", self.ouvrir_fichier, "Ctrl+O"),
                   ("Nouveau", "normal", self.nouveau, "Ctrl+N")]
        x = r.right - 16
        for libelle, style, f, raccourci in boutons:
            larg = ui.largeur_texte(libelle, 14) + 32
            x -= larg
            if ui.bouton((x, 13, larg, 34), libelle, style, info=raccourci):
                f()
            x -= 8

    def navigation(self, r):
        ui = self.ui
        self.ui.rect(PANNEAU, r)
        self.ui.ligne(CONTOUR, (r.right - 1, r.y), (r.right - 1, r.bottom))
        y = r.y + 14
        for cle, titre in ONGLETS:
            rb = pygame.Rect(r.x + 10, y, r.w - 20, 38)
            choisi = cle == self.onglet
            s = ui.survol(rb)
            if choisi or s:
                self.ui.rect(CARTE if choisi else (30, 33, 41), rb, border_radius=6)
            if choisi:
                self.ui.rect(ACCENT, (rb.x, rb.y + 8, 3, rb.h - 16), border_radius=2)
            if s and not choisi:
                ui.main = True
            ui.ecrire(titre, (rb.x + 16, rb.centery), 15, TEXTE if choisi else DOUX, gras=choisi, ancre="midleft")
            n = self.erreurs_de(cle)
            if n:
                ui.ecrire(str(n), (rb.right - 12, rb.centery), 12, ERREUR, gras=True, ancre="midright")
            if ui.cliquer(rb):
                self.onglet = cle
                ui.focus = None
            y += 42

        # état de la validation
        y = r.bottom - 110
        carte = pygame.Rect(r.x + 10, y, r.w - 20, 96)
        self.ui.rect(CARTE, carte, border_radius=8)
        if self.erreurs:
            ui.icone("fermer", (carte.x + 18, carte.y + 21), ERREUR)
            ui.ecrire(f"{len(self.erreurs)} erreur(s)", (carte.x + 32, carte.y + 12), 14, ERREUR, gras=True)
            ui.paragraphe("détails en bas de la fenêtre", carte.x + 12, carte.y + 36, carte.w - 24, 12)
        else:
            ui.icone("ok", (carte.x + 18, carte.y + 21), SUCCES)
            ui.ecrire("Configuration valide", (carte.x + 32, carte.y + 12), 14, SUCCES, gras=True)
            ui.paragraphe("l'application la recharge dès l'enregistrement", carte.x + 12, carte.y + 36,
                          carte.w - 24, 12)

    def erreurs_de(self, onglet):
        if onglet == "menus":
            return sum(1 for e in self.erreurs if e.startswith("menus"))
        return sum(1 for e in self.erreurs if e.startswith(onglet + ".") or e.startswith(onglet + " "))

    def panneau_erreurs(self, r):
        ui = self.ui
        self.ui.rect((30, 20, 24), r)
        self.ui.ligne(ERREUR, r.topleft, r.topright)
        ui.ecrire(f"{len(self.erreurs)} erreur(s) — le fichier peut quand même être enregistré, mais "
                  f"l'application gardera son ancienne configuration tant qu'elles ne sont pas corrigées",
                  (r.x + 20, r.y + 10), 13, ERREUR, gras=True, largeur_max=r.w - 40)
        zone = pygame.Rect(r.x, r.y + 34, r.w, r.h - 38)
        y = ui.debut_zone("erreurs", zone)
        for e in self.erreurs:
            ui.ecrire("• " + e, (r.x + 24, y), 13, TEXTE, largeur_max=r.w - 48)
            y += 20
        ui.fin_zone("erreurs", zone, y)

    # --- pages de réglages ---
    def page_reglages(self, zone, section):
        ui = self.ui
        larg_apercu = 0
        if section == "ecran" and zone.w >= 900:
            larg_apercu = min(480, int(zone.w * 0.42))
            ra = self.rect_apercu(pygame.Rect(zone.right - larg_apercu - 24, zone.y + 64, larg_apercu, 400))
            ui.ecrire("Aperçu du menu principal", (ra.x, zone.y + 34), 13, DOUX, gras=True)
            self.apercu(ra, "principal")
            larg_apercu += 24
        form = pygame.Rect(zone.x, zone.y, zone.w - larg_apercu, zone.h)
        y = ui.debut_zone(section, form) + 28
        x, largeur = form.x + 36, min(form.w - 72, 900)
        ui.ecrire(modele.TITRES_SECTIONS[section], (x, y), 22, TEXTE, gras=True)
        y += 48
        sous_vus = set()
        for chemin in modele.chemins_reglages(section):
            parent = chemin.rsplit(".", 1)[0]
            if parent != section and parent not in sous_vus:
                sous_vus.add(parent)
                y += 10
                ui.ecrire(modele.TITRES_SOUS_SECTIONS.get(parent, parent).upper(), (x, y), 12, ACCENT, gras=True)
                y += 26
            y = self.ligne_reglage(chemin, x, y, largeur)
        if section == "telegram":
            y = self.destinataires(x, y + 12, largeur)
        ui.fin_zone(section, form, y + 40)

    def ligne_reglage(self, chemin, x, y, largeur):
        ui, doc = self.ui, self.doc
        titre, aide = modele.REGLAGES.get(chemin, (chemin, ""))
        larg_widget = 330 if largeur > 640 else 250
        wx = x + largeur - larg_widget
        ui.ecrire(titre, (x, y + 6), 15, TEXTE, gras=True)
        y_aide = ui.paragraphe(aide, x, y + 28, wx - x - 60, 13) if aide else y + 28
        valeur = doc.lire(chemin)
        defaut = modele.defaut(chemin)
        nouvelle, h_widget = self.widget_reglage(chemin, wx, y, larg_widget, valeur)
        if nouvelle != valeur:
            doc.ecrire(chemin, nouvelle)
        if doc.lire(chemin) != defaut:
            if ui.bouton((wx - 40, y, 32, 32), "@reset", "discret",
                         info=f"Remettre la valeur par défaut : {modele.yaml_valeur(defaut)}"):
                doc.ecrire(chemin, copy.deepcopy(defaut))
        erreurs = [e for e in self.erreurs if e.startswith(chemin + " ")]
        y_fin = max(y_aide, y + h_widget) + 4
        for e in erreurs:
            y_fin = ui.paragraphe(e.split(" : ", 1)[-1], wx, y_fin, larg_widget, 12, ERREUR)
        y_fin += 14
        self.ui.ligne((30, 33, 41), (x, y_fin), (x + largeur, y_fin))
        return y_fin + 14

    def widget_reglage(self, chemin, x, y, larg, valeur):
        """Dessine le widget d'un réglage ; renvoie (nouvelle valeur, hauteur)."""
        ui = self.ui
        d = modele.defaut(chemin)
        if isinstance(d, bool):
            return ui.interrupteur((x, y + 4, 46, 24), valeur), 32
        if chemin == "ecran.theme":
            return ui.segments((x, y, larg, 32), [("sombre", "Sombre"), ("clair", "Clair")], valeur), 32
        if chemin == "ecran.grille":
            try:
                l, c = config._lire_grille(valeur)
            except ValueError:
                l, c = 2, 2
            mi = (larg - 30) // 2
            l = ui.nombre(chemin + ".l", (x, y, mi, 32), l, 1, 4, True, 1)
            ui.ecrire("×", (x + mi + 15, y + 16), 16, DOUX, ancre="center")
            c = ui.nombre(chemin + ".c", (x + mi + 30, y, mi, 32), c, 1, 4, True, 1)
            ui.ecrire(f"{l} ligne(s), {c} colonne(s) : {l * c} boutons par page", (x, y + 40), 12, DOUX)
            return f"{l}x{c}", 58
        if chemin == "ecran.couleur_accent":
            return self.selecteur_couleur(chemin, x, y, larg, valeur, aucune=False)
        if isinstance(d, list):
            entier = chemin in modele.ENTIERS
            mi = (larg - 30) // 2
            a = ui.nombre(chemin + ".0", (x, y, mi, 32), valeur[0], 1, 10000, entier, 10 if entier else 0.1)
            ui.ecrire("×", (x + mi + 15, y + 16), 16, DOUX, ancre="center")
            b = ui.nombre(chemin + ".1", (x + mi + 30, y, mi, 32), valeur[1], 1, 10000, entier, 10 if entier else 0.1)
            return [a, b], 32
        if isinstance(d, (int, float)):
            lo, hi = config.BORNES.get(chemin, (0, 100000))
            entier = chemin in modele.ENTIERS
            pas = {"ecran.taille_texte": 10, "avance.images_par_seconde": 5}.get(
                chemin, 1 if entier else (0.05 if hi <= 1 else 0.1 if hi <= 10 else 1))
            return ui.nombre(chemin, (x, y, larg, 32), valeur, lo, hi, entier, pas), 32
        # textes
        if chemin == "telegram.jeton":
            v = ui.champ(chemin, (x, y, larg - 76, 32), valeur, masque=not self.montrer_jeton,
                         indice="variable TELEGRAM_BOT_TOKEN")
            if ui.bouton((x + larg - 70, y, 70, 32), "Cacher" if self.montrer_jeton else "Voir", taille=13):
                self.montrer_jeton = not self.montrer_jeton
            if not v and not os.environ.get("TELEGRAM_BOT_TOKEN"):
                y_fin = ui.paragraphe("ni jeton ni variable d'environnement : les boutons « telegram » "
                                      "seront refusés", x, y + 38, larg, 12, ALERTE)
                return v, y_fin - y
            return v, 32
        if chemin in ("ecran.police", "voix.modele"):
            types = ([("Police TrueType", "*.ttf *.otf")] if chemin == "ecran.police"
                     else [("Voix Piper", "*.onnx")]) + [("Tous les fichiers", "*")]
            return self.champ_fichier(chemin, x, y, larg, valeur, types, relatif=(chemin == "voix.modele")), 32
        indice = {"voix.lecteur": "pw-play, paplay ou aplay"}.get(chemin, "")
        return ui.champ(chemin, (x, y, larg, 32), valeur, indice=indice), 32

    def champ_fichier(self, ident, x, y, larg, valeur, types, relatif=True):
        """Champ de chemin + bouton « … » ; relatif = chemin écrit relativement au fichier de config."""
        ui = self.ui
        base = self.dossier()

        def existe(t):
            return not t or os.path.isfile(os.path.join(base, os.path.expanduser(t)))
        v = ui.champ(ident, (x, y, larg - 42, 32), valeur, valide=existe, indice="aucun")
        if ui.bouton((x + larg - 36, y, 36, 32), "…", info="Choisir un fichier"):
            initial = os.path.join(base, v) if v else base + os.sep
            choisi = dialogue_fichier(False, initial, types, "Choisir un fichier")
            if choisi:
                v = os.path.relpath(choisi, base) if relatif else choisi
        return v

    def selecteur_couleur(self, ident, x, y, larg, valeur, aucune=True):
        """Pastilles des couleurs nommées + champ libre "#RRGGBB" ; renvoie (valeur, hauteur)."""
        ui = self.ui
        options = ([""] if aucune else []) + list(config.COULEURS)
        taille, ecart = 26, 6
        par_ligne = max(1, (larg + ecart) // (taille + ecart))
        for i, nom in enumerate(options):
            r = pygame.Rect(x + (i % par_ligne) * (taille + ecart), y + (i // par_ligne) * (taille + ecart),
                            taille, taille)
            choisi = valeur.strip().lower() == nom
            if nom:
                self.ui.rect(config.lire_couleur(nom), r, border_radius=6)
            else:
                self.ui.rect(CHAMP, r, border_radius=6)
                self.ui.ligne(ERREUR, (r.x + 6, r.bottom - 6), (r.right - 6, r.y + 6), 2)
            if choisi:
                self.ui.rect(TEXTE, r.inflate(4, 4), 2, border_radius=8)
            if ui.survol(r):
                ui.main = True
                ui.infobulle = nom or "aucune couleur"
            if ui.cliquer(r):
                valeur = nom
        lignes = math.ceil(len(options) / par_ligne)
        yc = y + lignes * (taille + ecart) + 2

        def valide(t):
            if not t and aucune:
                return True
            try:
                config.lire_couleur(t)
                return True
            except ValueError:
                return False
        valeur = ui.champ(ident + ".hex", (x + 40, yc, 140, 30), valeur, valide=valide,
                          indice="ou #RRGGBB" if aucune else "")
        try:
            apercu = config.lire_couleur(valeur) if valeur else None
        except ValueError:
            apercu = None
        r = pygame.Rect(x, yc, 30, 30)
        if apercu:
            self.ui.rect(apercu, r, border_radius=6)
        else:
            self.ui.rect(CONTOUR, r, 1, border_radius=6)
        return valeur, yc + 30 - y

    def destinataires(self, x, y, largeur):
        ui, doc = self.ui, self.doc
        ui.ecrire("DESTINATAIRES", (x, y), 12, ACCENT, gras=True)
        y = ui.paragraphe("Nom et identifiant Telegram (nombre, négatif pour un groupe, ou @nom_du_canal). "
                          "Le premier est le destinataire par défaut ; « telegram \"message\" Nom » vise un "
                          "destinataire précis, « tous » les vise tous.", x, y + 24, largeur, 13) + 12
        supprimer = monter = None
        noms = [n for n, _ in doc.destinataires]
        for i, (nom, ident) in enumerate(doc.destinataires):
            doc.destinataires[i][0] = ui.champ(("dest", i, 0), (x, y, 220, 32), nom, indice="Nom",
                                               valide=lambda t, i=i: bool(t.strip()) and noms.count(t) <= 1)
            doc.destinataires[i][1] = ui.champ(
                ("dest", i, 1), (x + 230, y, 240, 32), ident, indice="123456789",
                valide=lambda t: bool(re.fullmatch(r"-?\d+|@\w{4,}", t.strip())))
            if i == 0:
                ui.ecrire("par défaut", (x + 482, y + 16), 12, DOUX, ancre="midleft")
            elif ui.bouton((x + 480, y, 32, 32), "↑", "discret", info="Monter (le premier est le défaut)"):
                monter = i
            if ui.bouton((x + 556, y, 32, 32), "@fermer", "danger", info="Supprimer"):
                supprimer = i
            y += 40
        if monter is not None:
            d = doc.destinataires
            d[monter - 1], d[monter] = d[monter], d[monter - 1]
        if supprimer is not None:
            del doc.destinataires[supprimer]
            ui.focus = None
        if ui.bouton((x, y + 4, 220, 34), "+ Ajouter un destinataire"):
            doc.destinataires.append(["", ""])
            ui.donner_focus(("dest", len(doc.destinataires) - 1, 0))
        return y + 44

    # --- page des menus ---
    def page_menus(self, zone):
        c1 = pygame.Rect(zone.x, zone.y, 230, zone.h)
        c2 = pygame.Rect(c1.right, zone.y, 320, zone.h)
        c3 = pygame.Rect(c2.right, zone.y, zone.right - c2.right, zone.h)
        self.ui.rect((20, 22, 28), c1)
        self.ui.ligne(CONTOUR, (c1.right - 1, c1.y), (c1.right - 1, c1.bottom))
        self.ui.ligne(CONTOUR, (c2.right - 1, c2.y), (c2.right - 1, c2.bottom))
        if self.doc.menu(self.menu_sel) is None:
            self.menu_sel, self.bouton_sel = "principal", None
        self.colonne_liste_menus(c1)
        self.colonne_boutons(c2)
        self.colonne_edition(c3)

    def accessibles(self):
        """Chemin d'accès (liste de menus) depuis principal, par les actions « ouvrir »."""
        liens = {}
        for m in self.doc.menus:
            for b in m["boutons"]:
                for a in b["actions"]:
                    try:
                        mots = shlex.split(a)
                    except ValueError:
                        continue
                    if len(mots) == 2 and mots[0] == "ouvrir":
                        liens.setdefault(m["nom"], []).append(mots[1])
        chemins, file = {"principal": ["principal"]}, deque(["principal"])
        while file:
            m = file.popleft()
            for cible in liens.get(m, []):
                if cible not in chemins and self.doc.menu(cible) is not None:
                    chemins[cible] = chemins[m] + [cible]
                    file.append(cible)
        return chemins

    def colonne_liste_menus(self, c):
        ui, doc = self.ui, self.doc
        ui.ecrire("MENUS", (c.x + 18, c.y + 22), 12, DOUX, gras=True)
        if ui.bouton((c.right - 92, c.y + 14, 76, 28), "+ Menu", taille=13, info="Ajouter un menu"):
            nom = doc.nom_libre()
            doc.menus.append({"nom": nom, "boutons": []})
            self.menu_sel, self.bouton_sel = nom, None
            ui.donner_focus("nom_menu")
        acces = self.accessibles()
        zone = pygame.Rect(c.x, c.y + 54, c.w, c.h - 54)
        y = ui.debut_zone("liste_menus", zone)
        for m in doc.menus:
            r = pygame.Rect(c.x + 8, y, c.w - 16, 44)
            choisi = m["nom"] == self.menu_sel
            if choisi or ui.survol(r):
                self.ui.rect(CARTE if choisi else (28, 31, 39), r, border_radius=6)
            if choisi:
                self.ui.rect(ACCENT, (r.x, r.y + 10, 3, r.h - 20), border_radius=2)
            libelle = "principal  (accueil)" if m["nom"] == "principal" else m["nom"]
            ui.ecrire(libelle, (r.x + 14, r.y + 8), 14, TEXTE, gras=choisi, largeur_max=r.w - 50)
            n = len(m["boutons"])
            ui.ecrire(f"{n} bouton{'s' if n > 1 else ''}", (r.x + 14, r.y + 27), 11, DOUX)
            nerr = sum(1 for e in self.erreurs if e.startswith(f"menus.{m['nom']},") or e == f"menus.{m['nom']}")
            if nerr:
                ui.ecrire(str(nerr), (r.right - 12, r.centery), 12, ERREUR, gras=True, ancre="midright")
            elif m["nom"] not in acces:
                self.ui.cercle(ALERTE, (r.right - 16, r.centery), 4)
                if ui.survol(r):
                    ui.infobulle = "Aucun bouton n'ouvre ce menu (action « ouvrir » manquante)"
            if ui.survol(r):
                ui.main = not choisi
            if ui.cliquer(r):
                if not choisi:
                    self.menu_sel = m["nom"]
                    self.bouton_sel = 0 if m["boutons"] else None
                    ui.focus = None
            y += 48
        ui.fin_zone("liste_menus", zone, y + 8)

    def colonne_boutons(self, c):
        ui, doc = self.ui, self.doc
        menu = doc.menu(self.menu_sel)
        x, larg = c.x + 16, c.w - 32
        if menu["nom"] == "principal":
            ui.ecrire("principal", (x, c.y + 14), 17, TEXTE, gras=True)
            ui.ecrire("menu affiché au démarrage", (x, c.y + 38), 12, DOUX)
        else:
            def valide(t):
                return bool(t.strip()) and (t == menu["nom"] or doc.menu(t) is None)
            nom = ui.champ("nom_menu", (x, c.y + 12, larg - 44, 34), menu["nom"], valide=valide, taille=15)
            if nom != menu["nom"] and valide(nom) and doc.renommer_menu(menu["nom"], nom):
                self.pages_apercu[nom] = self.pages_apercu.pop(self.menu_sel, 0)
                self.menu_sel = nom
            if ui.bouton((c.right - 52, c.y + 12, 36, 34), "@fermer", "danger",
                         info="Supprimer ce menu"):
                self.supprimer_menu(menu["nom"])
                return
        zone = pygame.Rect(c.x, c.y + 60, c.w, c.h - 60)
        y = ui.debut_zone(("boutons", menu["nom"]), zone)
        if menu["nom"] != "principal":
            r = pygame.Rect(x, y, larg, 40)
            self.ui.rect(CARTE, r, 1, border_radius=6)
            ui.ecrire(doc.valeurs["reglages"]["texte_retour"], (r.x + 14, r.centery), 13, DOUX, ancre="midleft",
                      largeur_max=r.w - 120)
            ui.ecrire("automatique", (r.right - 12, r.centery), 11, CONTOUR, ancre="midright")
            if ui.survol(r):
                ui.infobulle = "Ajouté automatiquement à chaque sous-menu (texte : onglet Comportement)"
            y += 48
        action_sur = None
        noms = doc.noms_menus()
        for i, b in enumerate(menu["boutons"]):
            r = pygame.Rect(x, y, larg, 56)
            choisi = i == self.bouton_sel
            s = ui.survol(r)
            self.ui.rect(CARTE_SURVOL if (s and not choisi) else CARTE, r, border_radius=6)
            if choisi:
                self.ui.rect(ACCENT, r, 2, border_radius=6)
            try:
                couleur = config.lire_couleur(b["couleur"]) if b["couleur"] else None
            except ValueError:
                couleur = None
            if couleur:
                self.ui.rect(couleur, (r.x + 6, r.y + 10, 4, r.h - 20), border_radius=2)
            larg_txt = r.w - 30 - (116 if s else 0)
            ui.ecrire(b["texte"] or "(sans texte)", (r.x + 18, r.y + 9), 14, TEXTE if b["texte"] else DOUX,
                      gras=True, largeur_max=larg_txt)
            resume = " ; ".join(a for a in b["actions"] if a.strip()) or "aucune action"
            invalide = any(_erreur_action(a, noms) for a in b["actions"]) or not b["actions"]
            ui.ecrire(resume, (r.x + 18, r.y + 31), 12, ERREUR if invalide else DOUX, largeur_max=larg_txt)
            if s:
                for k, (sym, quoi, info) in enumerate((("↑", "monter", "Monter"), ("↓", "descendre", "Descendre"),
                                                       ("@dupliquer", "dupliquer", "Dupliquer"),
                                                       ("@fermer", "supprimer", "Supprimer"))):
                    rb = pygame.Rect(r.right - 4 - 28 * (4 - k), r.centery - 13, 26, 26)
                    if ui.bouton(rb, sym, "danger" if quoi == "supprimer" else "discret", taille=14, info=info):
                        action_sur = (quoi, i)
            if ui.cliquer(r):
                self.choisir_bouton(i)
            y += 62
        if ui.bouton((x, y + 2, larg, 38), "+ Ajouter un bouton"):
            menu["boutons"].append(modele.nouveau_bouton())
            self.choisir_bouton(len(menu["boutons"]) - 1)
            ui.donner_focus("texte_bouton")
        ui.fin_zone(("boutons", menu["nom"]), zone, y + 52)

        if action_sur:
            quoi, i = action_sur
            liste = menu["boutons"]
            if quoi == "monter" and i > 0:
                liste[i - 1], liste[i] = liste[i], liste[i - 1]
                self.choisir_bouton(i - 1)
            elif quoi == "descendre" and i < len(liste) - 1:
                liste[i + 1], liste[i] = liste[i], liste[i + 1]
                self.choisir_bouton(i + 1)
            elif quoi == "dupliquer":
                liste.insert(i + 1, copy.deepcopy(liste[i]))
                self.choisir_bouton(i + 1)
            elif quoi == "supprimer":
                del liste[i]
                self.choisir_bouton(min(i, len(liste) - 1) if liste else None)

    def choisir_bouton(self, i):
        self.bouton_sel = i
        self.ui.focus = None
        if i is not None:
            l, c = self.grille()
            decalage = 0 if self.menu_sel == "principal" else 1
            self.pages_apercu[self.menu_sel] = (i + decalage) // (l * c)

    def supprimer_menu(self, nom):
        refs = [(m["nom"], b["texte"]) for m in self.doc.menus for b in m["boutons"]
                if any(_cible_ouvrir(a) == nom for a in b["actions"])]

        def faire():
            self.doc.menus = [m for m in self.doc.menus if m["nom"] != nom]
            self.menu_sel, self.bouton_sel = "principal", None
        lignes = [f"Le menu « {nom} » et ses {len(self.doc.menu(nom)['boutons'])} bouton(s) seront supprimés."]
        if refs:
            lignes += ["", "Ces boutons l'ouvrent encore (ils seront signalés en erreur) :"]
            lignes += [f"• {m} › {t}" for m, t in refs]
        self.ouvrir_modal("Supprimer le menu ?", lignes,
                          [("Annuler", "normal", None), ("Supprimer", "danger", faire)])

    def colonne_edition(self, c):
        ui, doc = self.ui, self.doc
        menu = doc.menu(self.menu_sel)
        # aperçu en haut (non défilant)
        larg_ap = min(c.w - 48, 620)
        ra = self.rect_apercu(pygame.Rect(c.x + 24, c.y + 40, larg_ap, int(c.h * 0.42)))
        ui.ecrire("APERÇU", (c.x + 24, c.y + 16), 12, DOUX, gras=True)
        ui.ecrire("clic sur une case : la modifier · bandes : changer de page", (ra.right, c.y + 17), 11, CONTOUR,
                  ancre="topright")
        clique = self.apercu(ra, menu["nom"], self.bouton_sel)
        if clique is not None:
            self.choisir_bouton(clique)

        zone = pygame.Rect(c.x, ra.bottom + 16, c.w, c.bottom - ra.bottom - 16)
        self.ui.ligne(CONTOUR, (c.x, zone.y - 1), (c.right, zone.y - 1))
        if self.bouton_sel is None or self.bouton_sel >= len(menu["boutons"]):
            self.bouton_sel = None
            ui.paragraphe("Sélectionne un bouton dans la liste (ou dans l'aperçu), ou ajoute-en un.",
                          c.x + 24, zone.y + 24, c.w - 48, 14)
            return
        b = menu["boutons"][self.bouton_sel]
        cle_zone = ("edition", menu["nom"], self.bouton_sel)
        y = ui.debut_zone(cle_zone, zone) + 18
        x, larg = c.x + 24, min(c.w - 48, 620)

        ui.ecrire("Texte", (x, y), 13, DOUX, gras=True)
        b["texte"] = ui.champ("texte_bouton", (x, y + 20, larg, 34), b["texte"], taille=15,
                              valide=lambda t: bool(t.strip()) or bool(b["icone"]), indice="texte affiché")
        y += 70

        y = self.editeur_actions(b, x, y, larg)

        ui.ecrire("Couleur", (x, y), 13, DOUX, gras=True)
        b["couleur"], h = self.selecteur_couleur("couleur_bouton", x, y + 22, larg, b["couleur"])
        y += 22 + h + 18

        ui.ecrire("Icône", (x, y), 13, DOUX, gras=True)
        ui.ecrire("image affichée au-dessus du texte (chemin relatif au fichier de configuration)",
                  (x + 52, y + 1), 12, CONTOUR, largeur_max=larg - 52)
        b["icone"] = self.champ_fichier("icone_bouton", x, y + 22, larg, b["icone"],
                                        [("Images", "*.png *.jpg *.jpeg *.bmp *.gif *.webp"),
                                         ("Tous les fichiers", "*")])
        y += 22 + 32 + 18

        ui.ecrire("Durée du clic", (x, y), 13, DOUX, gras=True)
        perso = ui.interrupteur((x, y + 24, 46, 24), b["duree_clic"] is not None)
        if perso and b["duree_clic"] is None:
            b["duree_clic"] = doc.valeurs["reglages"]["duree_clic"]
        elif not perso:
            b["duree_clic"] = None
        if perso:
            b["duree_clic"] = ui.nombre("duree_bouton", (x + 100, y + 20, 200, 32), b["duree_clic"], 0.2, 30, False, 0.5)
            ui.ecrire("secondes de fixation pour ce bouton", (x + 312, y + 36), 12, DOUX, ancre="midleft")
        else:
            ui.ecrire(f"réglage général ({_format_nombre(doc.valeurs['reglages']['duree_clic'])} s)",
                      (x + 100, y + 36), 12, DOUX, ancre="midleft")
        y += 70

        # erreurs du bouton qui ne sont pas déjà affichées sous une action
        deja = {_erreur_action(a, doc.noms_menus()) for a in b["actions"]}
        for e in self.erreurs:
            if e.startswith(f"menus.{menu['nom']}, bouton {self.bouton_sel + 1} "):
                message = e.split(" : ", 1)[-1]
                if message not in deja and "il manque « action" not in message:
                    y = ui.paragraphe(message, x, y, larg, 12, ERREUR) + 2
        ui.fin_zone(cle_zone, zone, y + 30)

    def editeur_actions(self, b, x, y, larg):
        ui, doc = self.ui, self.doc
        noms = doc.noms_menus()
        ui.ecrire("Actions", (x, y), 13, DOUX, gras=True)
        ui.ecrire("exécutées dans l'ordre ; si l'une échoue, la suite est annulée", (x + 64, y + 1), 12, CONTOUR,
                  largeur_max=larg - 64)
        y += 22
        if not b["actions"]:
            ui.ecrire("aucune action : ajoute-en une ci-dessous", (x, y + 4), 13, ERREUR)
            y += 28
        op = None
        for i, a in enumerate(b["actions"]):
            larg_champ = larg - 3 * 32
            erreur = _erreur_action(a, noms)
            b["actions"][i] = ui.champ(("action", i), (x, y, larg_champ, 32), a, valide=erreur is None,
                                       indice='ex : touches CTRL+C   ou   ecrire "Bonjour"')
            for k, (sym, quoi, info) in enumerate((("↑", "monter", "Monter"), ("↓", "descendre", "Descendre"),
                                                   ("@fermer", "supprimer", "Supprimer"))):
                if ui.bouton((x + larg_champ + 4 + 32 * k, y, 28, 32), sym,
                             "danger" if quoi == "supprimer" else "discret", info=info):
                    op = (quoi, i)
            y += 36
            erreur = _erreur_action(b["actions"][i], noms)
            if erreur:
                y = ui.paragraphe(erreur, x + 4, y, larg_champ - 4, 12, ERREUR) + 2
                cible = _cible_ouvrir(b["actions"][i])
                if cible and doc.menu(cible) is None:
                    if ui.bouton((x, y, 260, 28), f"Créer le menu « {cible} »", taille=13):
                        doc.menus.append({"nom": cible, "boutons": []})
                    y += 32
                y += 4
        if op:
            quoi, i = op
            l = b["actions"]
            if quoi == "monter" and i > 0:
                l[i - 1], l[i] = l[i], l[i - 1]
            elif quoi == "descendre" and i < len(l) - 1:
                l[i + 1], l[i] = l[i], l[i + 1]
            elif quoi == "supprimer":
                del l[i]
            ui.focus = None

        # modèles d'actions
        ui.ecrire("Ajouter :", (x, y + 8), 12, DOUX)
        cx, cy = x + 66, y + 2
        for nom in actions.ACTIONS:
            lw = ui.largeur_texte(nom, 12) + 18
            if cx + lw > x + larg:
                cx, cy = x + 66, cy + 30
            if ui.bouton((cx, cy, lw, 26), nom, taille=12, info=actions.ACTIONS[nom].aide):
                exemple = modele.exemple_action(nom)
                if nom == "ouvrir":
                    autres = [n for n in noms if n not in ("principal", self.menu_sel)]
                    exemple = f"ouvrir {shlex.quote(autres[0])}" if autres else "ouvrir NomDuMenu"
                b["actions"].append(exemple)
                ui.donner_focus(("action", len(b["actions"]) - 1))
            cx += lw + 6
        return cy + 30 + 22

    # --- aperçu (moteur de rendu de l'application) ---
    def grille(self):
        try:
            return config._lire_grille(self.doc.valeurs["ecran"]["grille"])
        except ValueError:
            return 2, 2

    def taille_virtuelle(self):
        """Taille de l'écran simulé : celle de la fenêtre, ou de l'écran en plein écran."""
        e = self.doc.valeurs["ecran"]
        if e["plein_ecran"]:
            try:
                return pygame.display.get_desktop_sizes()[0]
            except (pygame.error, IndexError):
                pass
        w, h = e["taille_fenetre"]
        return max(320, int(w)), max(200, int(h))

    def rect_apercu(self, cadre):
        """Plus grand rectangle aux proportions de l'écran simulé, dans `cadre` (calé en haut à gauche)."""
        w, h = self.taille_virtuelle()
        k = min(cadre.w / w, cadre.h / h)
        return pygame.Rect(cadre.x, cadre.y, max(1, int(w * k)), max(1, int(h * k)))

    def cfg_apercu(self):
        e, val = self.doc.valeurs["ecran"], config.BORNES

        def borne(chemin, v):
            lo, hi = val.get(chemin, (None, None))
            return v if lo is None else min(hi, max(lo, v))
        try:
            accent = config.lire_couleur(e["couleur_accent"])
        except ValueError:
            accent = config.lire_couleur(config.DEFAUTS["ecran"]["couleur_accent"])
        police = e["police"] if e["police"] and os.path.isfile(e["police"]) else ""
        zm = e["zone_morte"]
        ecran = SimpleNamespace(
            grille=self.grille(), largeur_bandes=borne("ecran.largeur_bandes", e["largeur_bandes"]),
            zone_morte=SimpleNamespace(**{k: borne(f"ecran.zone_morte.{k}", v) for k, v in zm.items()}),
            theme=e["theme"] if e["theme"] in ("sombre", "clair") else "sombre", couleur_accent=accent,
            taille_texte=borne("ecran.taille_texte", e["taille_texte"]), police=police, animations=False)
        return SimpleNamespace(ecran=ecran)

    def boutons_apercu(self, nom):
        base = self.dossier()
        liste = []
        if nom != "principal":
            liste.append(config.Bouton(self.doc.valeurs["reglages"]["texte_retour"], [("retour", [])], est_retour=True))
        for b in self.doc.menu(nom)["boutons"]:
            try:
                couleur = config.lire_couleur(b["couleur"]) if b["couleur"] else None
            except ValueError:
                couleur = None
            icone = os.path.join(base, b["icone"]) if b["icone"] else None
            if icone and not os.path.isfile(icone):
                icone = None
            liste.append(config.Bouton(b["texte"], [], icone, None, couleur))
        return liste

    def apercu(self, rect, nom, selection=None):
        """Dessine la page de `nom` qui contient la sélection ; renvoie l'index du bouton cliqué ou None."""
        ui = self.ui
        l, c = self.grille()
        boutons = self.boutons_apercu(nom)
        taille_page = l * c
        npages = max(1, math.ceil(len(boutons) / taille_page))
        page = self.pages_apercu.get(nom, 0) % npages
        decalage = 0 if nom == "principal" else 1
        fil = "  ›  ".join("Accueil" if m == "principal" else m for m in self.accessibles().get(nom, [nom]))
        vw, vh = self.taille_virtuelle()
        recal = self.doc.valeurs["avance"]
        centres = recal["recalibration_clic"] and recal["afficher_centres"]
        cle = (repr(self.cfg_apercu()), repr([(b.texte, b.icone, b.couleur) for b in boutons]), page, fil,
               selection, ui.P(rect).size, (vw, vh), centres)
        if self._apercu[0] != cle:
            try:
                rendu = Rendu(self.cfg_apercu(), centres=centres)
                rendu.construire(pygame.Surface((vw, vh)))
                d = rendu.d
                contenu = boutons[page * taille_page:(page + 1) * taille_page]
                contenu += [None] * (taille_page - len(contenu))
                surf_page = rendu._page(("apercu", page), contenu)
                rendu._construire_fond(surf_page, page, npages, fil, None)
                image = rendu.fond.copy()
                if selection is not None:
                    k = selection + decalage - page * taille_page
                    if 0 <= k < taille_page and contenu[k] is not None:
                        image.blit(rendu._survol(("apercu", page), k, contenu[k]), d.cartes[k])
                if rendu.sprite_morte is not None:
                    image.blit(rendu.sprite_morte, rendu.pos_morte)
                image = pygame.transform.smoothscale(image, ui.P(rect).size)   # pixels réels : net
                kx, ky = rect.w / vw, rect.h / vh
                cartes = [pygame.Rect(round(r.x * kx), round(r.y * ky), round(r.w * kx), round(r.h * ky))
                          for r in d.cartes]
                bandes = {cote: pygame.Rect(round(r.x * kx), round(r.y * ky), round(r.w * kx), round(r.h * ky))
                          for cote, r in d.bandes.items()}
                self._apercu = (cle, (image, cartes, bandes))
            except Exception as e:   # réglage extrême : l'aperçu ne doit jamais faire planter l'éditeur
                print(f"Aperçu impossible : {e}")
                self._apercu = (cle, None)
        donnees = self._apercu[1]
        if donnees is None:
            self.ui.rect(CARTE, rect, border_radius=8)
            ui.ecrire("aperçu indisponible", rect.center, 13, DOUX, ancre="center")
            return None
        image, cartes, bandes = donnees
        self.ecran.blit(image, ui.P(rect))
        self.ui.rect(CONTOUR, rect.inflate(2, 2), 1, border_radius=3)

        # interactions : bandes = pages, cases = sélection
        for cote, r in bandes.items():
            r = r.move(rect.topleft)
            if npages > 1 and ui.survol(r):
                ui.main = True
                ui.infobulle = "Page précédente" if cote == "gauche" else "Page suivante"
                if ui.cliquer(r):
                    self.pages_apercu[nom] = (page + (-1 if cote == "gauche" else 1)) % npages
        for k, r in enumerate(cartes):
            i = page * taille_page + k - decalage
            r = r.move(rect.topleft)
            if 0 <= i < len(boutons) - decalage and ui.survol(r):
                ui.main = True
                if ui.cliquer(r):
                    return i
        return None

    # --- couches au-dessus ---
    def dessiner_modal(self):
        ui, m = self.ui, self.modal
        w, h = ui.taille()
        voile = pygame.Surface(self.ecran.get_size(), pygame.SRCALPHA)
        voile.fill((0, 0, 0, 150))
        self.ecran.blit(voile, (0, 0))
        larg = min(620, w - 40)
        lignes = [li for s in m["lignes"] for li in (ui.couper(s, 14, larg - 48) if s else [""])]
        haut = 70 + 20 * len(lignes) + (52 if m["champ"] is not None else 0) + 64
        r = pygame.Rect((w - larg) // 2, max(20, (h - haut) // 2), larg, min(haut, h - 40))
        self.ui.rect(PANNEAU, r, border_radius=12)
        self.ui.rect(CONTOUR, r, 1, border_radius=12)
        ui.ecrire(m["titre"], (r.x + 24, r.y + 22), 18, TEXTE, gras=True)
        y = r.y + 60
        for li in lignes:
            if y < r.bottom - 120:
                ui.ecrire(li, (r.x + 24, y), 14, TEXTE)
            y += 20
        y = min(y, r.bottom - 116)
        if m["champ"] is not None:
            m["champ"] = ui.champ("modal", (r.x + 24, y + 8, larg - 48, 34), m["champ"])
            self.modal_valeur = m["champ"]
        x = r.right - 24
        for libelle, style, f in reversed(m["boutons"]):
            lw = ui.largeur_texte(libelle, 14) + 36
            x -= lw
            if ui.bouton((x, r.bottom - 58, lw, 36), libelle, style):
                self.fermer_modal(f)
                return
            x -= 10

    def fermer_modal(self, f):
        if self.modal is not None and self.modal["champ"] is not None:
            self.modal_valeur = self.modal["champ"]
        self.modal = None
        self.ui.focus = None
        if f:
            f()

    def dessiner_toast(self):
        if not self.toast:
            return
        texte, couleur, fin = self.toast
        if time.monotonic() > fin:
            self.toast = None
            return
        ui = self.ui
        w, h = ui.taille()
        r = pygame.Rect(0, 0, min(w - 20, ui.largeur_texte(texte, 14) + 36), ui.hauteur_ligne(14) + 20)
        r.midbottom = (LARG_NAV + (w - LARG_NAV) // 2, h - 24)
        r.clamp_ip(pygame.Rect(0, 0, w, h))
        ui.rect(CARTE, r, border_radius=r.h // 2)
        ui.rect(couleur, r, 2, border_radius=r.h // 2)
        ui.ecrire(texte, r.center, 14, TEXTE, ancre="center", largeur_max=r.w - 24)

    def dessiner_infobulle(self):
        texte = self.ui.infobulle
        if not texte:
            return
        ui = self.ui
        w, h = ui.taille()
        lignes = ui.couper(texte, 12, 420)
        lw = max(ui.largeur_texte(li, 12) for li in lignes) + 20
        r = pygame.Rect(ui.souris[0] + 14, ui.souris[1] + 20, lw, 18 * len(lignes) + 12)
        if r.right > w - 8:
            r.right = ui.souris[0] - 8
        if r.bottom > h - 8:
            r.bottom = ui.souris[1] - 8
        self.ui.rect((8, 9, 12), r, border_radius=6)
        self.ui.rect(CONTOUR, r, 1, border_radius=6)
        for i, li in enumerate(lignes):
            ui.ecrire(li, (r.x + 10, r.y + 6 + 18 * i), 12, TEXTE)


def _erreur_action(texte, noms_menus):
    if not texte.strip():
        return "action vide"
    try:
        actions.analyser(texte, noms_menus)
    except ValueError as e:
        return str(e)
    return None


def _cible_ouvrir(texte):
    try:
        mots = shlex.split(texte)
    except ValueError:
        return None
    return mots[1] if len(mots) == 2 and mots[0] == "ouvrir" else None


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if any(a in ("-h", "--help") for a in args):
        print(__doc__)
        return
    echelle = None
    if "--echelle" in args:
        i = args.index("--echelle")
        try:
            echelle = float(args[i + 1].replace(",", "."))
        except (IndexError, ValueError):
            sys.exit("--echelle attend un nombre, ex : --echelle 1.5")
        del args[i:i + 2]
    chemin = args[0] if args else config.chercher(DOSSIER_CONFIG)
    Editeur(chemin, echelle).executer()


if __name__ == "__main__":
    main()
