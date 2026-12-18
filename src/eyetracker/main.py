"""Interface de sélection par le regard, décrite par un fichier YAML, TOML ou JSON.

Lancement :
    eyetracker                      # utilise config/config.yaml (ou .yml / .toml / .json) du dépôt
    eyetracker mon_layout.toml      # autre fichier de configuration (format déduit de l'extension)
    eyetracker --v2                 # eye tracker 3D de utils_v2 (robuste aux mouvements de tête)
                                    # au lieu du tracker v1 de utils
    eyetracker --souris             # le regard est remplacé par la souris (tester un layout sans caméra)
    (équivalent : python -m eyetracker ...)

Touches : C = calibrer | Espace = recentrer (regarde le centre) | R = oublier la calibration |
          F = plein écran | D = image caméra (debug) | Échap = quitter (ou annuler la calibration)
"""
import math
import sys
import time

import pygame

from . import actions
from . import config
from .chemins import DOSSIER_CALIBRATION, DOSSIER_CONFIG
from .confiance import Confiance, Qualite, ecart_au_dela
from .fixation import Fixation
from .interface import DROITE, GAUCHE, MORTE, Rendu

# Période de grâce du Selecteur : une sortie de case plus brève ne remet pas le chrono à zéro. Un
# clignement non détecté ou un passage dans la marge entre deux cases dure ~0,1 s (banc du 9/12 :
# un pic de 0,1 s a annulé 1,9 s de fixation) ; une vraie saccade vers une autre case, elle, dure.
GRACE_SORTIE = 0.2
DUREE_CONSEIL_S = 8.0   # durée d'affichage d'un message de fin de calibration qui conseille de recommencer
# Recalibration au clic : écart entre le regard et le centre de la case, en fraction de la demi-case
# (0 = centre, 1 = bord). Un regard loin du centre signale peut-être une erreur de case : apprendre
# le centre de cette case renforcerait l'erreur. Poids plein jusqu'à RECAL_ECART_PLEIN, nul au-delà
# de RECAL_ECART_MAX, linéaire entre les deux.
RECAL_ECART_PLEIN = 0.5
RECAL_ECART_MAX = 0.9


class Navigation:
    """Pile de menus ouverts ; chaque menu est découpé en pages fixes (la dernière complétée par du vide)."""

    def __init__(self, menus, taille_page):
        self.menus, self.taille_page = menus, taille_page
        self.pile = [["principal", 0]]

    @property
    def menu(self):
        return self.pile[-1][0]

    @property
    def page(self):
        return self.pile[-1][1]

    @property
    def npages(self):
        return max(1, math.ceil(len(self.menus[self.menu]) / self.taille_page))

    def boutons(self):
        b, debut = self.menus[self.menu], self.page * self.taille_page
        return [b[i] if i < len(b) else None for i in range(debut, debut + self.taille_page)]

    def defiler(self, sens):
        self.pile[-1][1] = (self.page + sens) % self.npages

    def ouvrir(self, menu):
        if menu in self.menus:  # un « ouvrir » en attente peut viser un menu supprimé au rechargement
            self.pile.append([menu, 0])

    def remplacer(self, menus, taille_page):
        """Rechargement de la configuration : on reste dans le même menu s'il existe encore (sinon dans
        le plus proche parent encore présent), à la même page si elle existe encore."""
        self.menus, self.taille_page = menus, taille_page
        self.pile = [p for p in self.pile if p[0] in menus] or [["principal", 0]]
        for p in self.pile:
            p[1] = min(p[1], max(1, math.ceil(len(menus[p[0]]) / taille_page)) - 1)

    def retour(self):
        if len(self.pile) > 1:
            self.pile.pop()

    def accueil(self):
        del self.pile[1:]

    def fil(self):
        return "  ›  ".join("Accueil" if m == "principal" else m for m, _ in self.pile)


class Selecteur:
    """Déclenche une cible quand le regard y reste `duree` secondes.
    Après un déclenchement il faut quitter la cible, sauf si `repeter` (bandes de défilement).

    Période de grâce : une sortie de la cible de moins de `grace` secondes (pic du regard pendant un
    clignement, passage dans la marge entre deux cases, regard brièvement hors de l'écran) ne remet
    pas le chrono à zéro et ne compte pas comme l'avoir quittée. Le temps passé dehors compte, mais
    la cible ne se déclenche que quand le regard est dessus. Si le regard reste ailleurs plus
    longtemps, la nouvelle cible prend la suite avec un chrono parti de l'instant où le regard y est
    arrivé (la grâce ne retarde donc pas le clic suivant). La grâce ne concerne que les cibles
    déclenchables (durée non nulle) : quitter la zone morte ou une case vide est immédiat.
    grace=0 : comportement sans tolérance (toute sortie remet le chrono à zéro)."""

    def __init__(self, grace=GRACE_SORTIE):
        self.grace = grace
        self.reset()

    def reset(self):
        self.cible, self.depuis, self.bloque = None, 0.0, False
        self._garde = False     # la cible actuelle est déclenchable : ses sorties brèves sont tolérées
        self._sortie = None     # instant où le regard a quitté la cible (sortie en cours) ou None
        self._autre = None      # (cible regardée pendant la sortie, depuis quand)

    def bloquer(self):
        """Empêche la cible actuelle de se déclencher tant qu'on ne l'a pas quittée."""
        self.bloque = True

    def update(self, cible, now, duree, repeter=False):
        if cible == self.cible:
            self._sortie = self._autre = None
            self._garde = duree is not None
        else:
            if self._sortie is None:
                self._sortie = now
            if self._autre is None or self._autre[0] != cible:
                self._autre = (cible, now)
            if self._garde and now - self._sortie < self.grace:
                return False    # sortie brève : on garde la cible et son chrono
            (self.cible, self.depuis), self.bloque = self._autre, False
            self._sortie = self._autre = None
            self._garde = duree is not None
        if duree is None or self.bloque:
            return False
        if now - self.depuis >= duree:
            if repeter:
                self.depuis = now
            else:
                self.bloque = True
            return True
        return False

    def progression(self, now, duree):
        if duree is None or self.bloque or self.cible is None or self._sortie is not None:
            return 0.0
        return min((now - self.depuis) / duree, 1.0)


def creer_fixation(av):
    """Détecteur de fixation de la configuration (section `avance`), ou None si `fixation_mediane` est
    désactivé : la boucle utilise alors le regard filtré, comme avant. Les seuils sont en largeurs
    d'écran (voir Visee)."""
    if not av.fixation_mediane:
        return None
    return Fixation(methode=av.fixation_methode, vitesse=av.fixation_vitesse,
                    dispersion=av.fixation_dispersion, duree_min=av.fixation_duree_min)


class Visee:
    """Position (en pixels) qui décide du survol d'une case.

    Sans détecteur de fixation : le regard filtré (One Euro), tronqué à l'écran. Avec : la médiane de
    la fixation établie, et le regard filtré tant qu'il n'y en a pas (début de fixation, saccade).

    Le détecteur reçoit le regard **brut** (avant le One Euro, qui étale les saccades), **une fois par
    image de caméra** : `brut` = (instant de capture, (x, y) normalisé), tel que `tracker.regard_brut`.
    Une image déjà vue (même instant) n'est pas redonnée : la boucle d'affichage ne tourne pas au rythme
    de la caméra. Sans images (souris, `brut` None), le regard filtré sert d'échantillon à chaque tour,
    daté de `maintenant`.

    Unités du détecteur : la largeur de l'écran vaut 1 sur les deux axes (y est mis à l'échelle de
    la largeur), donc les seuils `fixation_vitesse` (largeurs/s) et `fixation_dispersion` (largeurs)
    ne dépendent ni de la résolution ni du rapport largeur / hauteur."""

    def __init__(self, fixation, w, h):
        self.fixation = fixation
        self.taille = (w, h)
        self._t_brut = None

    def reset(self):
        self._t_brut = None
        if self.fixation is not None:
            self.fixation.reset()

    def update(self, regard, brut=None, maintenant=None):
        w, h = self.taille
        gx = min(max(float(regard[0]), 0.0), 1.0) * (w - 1)
        gy = min(max(float(regard[1]), 0.0), 1.0) * (h - 1)
        f = self.fixation
        if f is None:
            return gx, gy
        echelle = (h - 1) / max(w - 1, 1)        # y en largeurs d'écran
        if brut is None:
            if maintenant is not None:
                f.update(maintenant, float(regard[0]), float(regard[1]) * echelle)
        elif brut[0] != self._t_brut:
            self._t_brut = brut[0]
            f.update(brut[0], float(brut[1][0]), float(brut[1][1]) * echelle)
        pos = f.position
        if pos is None:
            return gx, gy
        return (min(max(pos[0], 0.0), 1.0) * (w - 1), min(max(pos[1] / echelle, 0.0), 1.0) * (h - 1))


def poids_recalibration(regard, case):
    """Poids (0 à 1) du point de recalibration au clic : `regard` (x, y) en pixels au moment du
    clic, `case` = pygame.Rect de la case déclenchée. Voir RECAL_ECART_PLEIN / RECAL_ECART_MAX."""
    ecart = max(abs(regard[0] - case.centerx) / max(case.w / 2, 1),
                abs(regard[1] - case.centery) / max(case.h / 2, 1))
    return min(max((RECAL_ECART_MAX - ecart) / (RECAL_ECART_MAX - RECAL_ECART_PLEIN), 0.0), 1.0)


class ModeSafe:
    """Mode « safe » : l'utilisateur regarde en dehors de l'écran.

    La zone autorisée est l'écran agrandi à `zone` % de sa taille, autour de son centre
    (110 % = 5 % de marge de chaque côté). Dès que le regard en sort, aucune cible n'est visée ;
    s'il y reste `delai` secondes, le mode safe s'active (écran voilé). Il se désactive dès que
    le regard revient dans la zone : la fixation repart alors de zéro."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.actif, self.depuis = False, None

    @staticmethod
    def hors_zone(gaze, zone):
        m = (zone / 100 - 1) / 2
        return not all(-m <= g <= 1 + m for g in gaze)

    def update(self, gaze, now, zone, delai):
        """Retourne True si le regard est hors de la zone (même avant l'activation du mode safe)."""
        if not self.hors_zone(gaze, zone):
            self.reset()
            return False
        if self.depuis is None:
            self.depuis = now
        if now - self.depuis >= delai:
            self.actif = True
        return True


CLIN_MAX_S = 1.0   # un œil fermé plus longtemps ne compte pas comme un clin d'œil


class VerrouYeux:
    """Mode safe par les yeux : l'utilisateur ferme les deux yeux pour se reposer.

    Les deux paupières fermées (score > seuil) pendant `delai` secondes : le mode safe s'active.
    Il reste actif quand les yeux se rouvrent : pour en sortir, il faut deux clins d'œil du même
    œil en moins de `fenetre` secondes (du début du premier à la fin du second). Un clin d'œil
    = cet œil se ferme puis se rouvre en moins de CLIN_MAX_S, l'autre restant ouvert tout du
    long ; si l'autre se ferme aussi, c'est un clignement ordinaire et il ne compte pas.
    paupieres = (gauche, droite) du tracker, ou None (pas de visage : rien ne change)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.actif, self.ferme_depuis = False, None
        self._debut = [None, None]     # début du clin en cours de chaque œil
        self._clins = [[], []]         # débuts des clins terminés de chaque œil

    def update(self, paupieres, now, seuil, delai, fenetre):
        """Retourne True tant que le mode safe par les yeux est actif."""
        if paupieres is None:
            self.ferme_depuis, self._debut = None, [None, None]
            return self.actif
        fermes = [p > seuil for p in paupieres]
        if not self.actif:
            if all(fermes):
                if self.ferme_depuis is None:
                    self.ferme_depuis = now
                if now - self.ferme_depuis >= delai:
                    self.actif, self.ferme_depuis = True, None
                    self._debut, self._clins = [None, None], [[], []]
            else:
                self.ferme_depuis = None
            return self.actif
        for i in (0, 1):
            if fermes[i] and fermes[1 - i]:
                self._debut[i] = None                      # les deux yeux fermés : pas un clin d'œil
            elif fermes[i]:
                if self._debut[i] is None:
                    self._debut[i] = now
            elif self._debut[i] is not None:               # l'œil se rouvre : fin du clin
                debut, self._debut[i] = self._debut[i], None
                if now - debut <= CLIN_MAX_S:
                    clins = self._clins[i] = [d for d in self._clins[i] if now - d <= fenetre] + [debut]
                    if len(clins) >= 2:
                        self.reset()
                        return False
        return self.actif


SEUIL_PRECISION = 0.5      # précision jugée insuffisante quand l'incertitude dépasse cette part de la demi-case
DELAI_RECENTRAGE_RETOUR_S = 2.0   # confiance revenue : la proposition disparaît après ce délai
PAUSE_RECENTRAGE_S = 20.0  # après un recentrage, pas de nouvelle proposition pendant ce délai
MSG_DECALE, MSG_PRECISION = "Le regard s'est décalé", "Précision faible"


class RetourConfiance:
    """Retour de confiance du suivi : alimente `Confiance` avec ce que le tracker publie (valeurs
    simples, lues sans verrou), choisit le message et le halo, et pilote la proposition de recentrage.
    Vit dans la boucle principale : il ne modifie jamais l'état du tracker, sauf `recenter()` (une
    commande mise en file) après une fixation volontaire du centre.

    Le recentrage proposé se valide en fixant la zone morte (au centre de l'écran, là où il n'y a aucun
    bouton) pendant `duree_fixation` : c'est justement ce que `recenter` demande de regarder."""

    def __init__(self, delai_recentrage, duree_fixation):
        self.confiance = Confiance(delai_baisse=delai_recentrage)
        self.duree_fixation = duree_fixation
        self.stable = Qualite()
        self.propose, self._depuis_ok, self._debut_fixation, self._pause = False, None, None, 0.0
        self._t_brut = None

    def reset(self):
        self.confiance.reset()
        self.stable = Qualite()
        self.propose, self._depuis_ok, self._debut_fixation = False, None, None

    def maj(self, tracker, now, w, h, case, qualite):
        """Image suivante. case = demi-côté de la plus petite case (px) : l'échelle de ce qui est
        « assez précis ». qualite = alerte du tracker. Renvoie le texte à afficher dans l'en-tête."""
        c = self.confiance
        brut = getattr(tracker, "regard_brut", None)
        if brut is not None and brut[0] != self._t_brut:
            self._t_brut = brut[0]
            c.ajouter_brut(brut[0], brut[1][0], brut[1][1])
        pose = getattr(tracker, "head_pose", None)
        diag = getattr(tracker, "diag", None)
        c.maj(now, visage=diag is not None or qualite is None, lum=None if diag is None else diag.get("lum"),
              angles=None if pose is None else pose[:2], angles_max=getattr(tracker, "angles_max", (1.0, 1.0)),
              erreur_calibration=getattr(tracker, "erreur_calibration", None))
        rayon = c.rayon_px(w, h)
        faible = rayon is not None and rayon > SEUIL_PRECISION * case
        if qualite:
            mesure = qualite
        elif c.decalage_message(now):
            mesure = MSG_DECALE
        else:
            mesure = MSG_PRECISION if faible else None
        return self.stable.update(mesure, now)

    def halo(self, w, h, case):
        """(rayon px, alerte) du halo, ou None (visage perdu, pas encore de mesure, ou souris)."""
        r = self.confiance.rayon_px(w, h)
        return None if r is None else (r, r > SEUIL_PRECISION * case)

    def clic(self, now, gx, gy, case_rect, w, h):
        """Enregistre l'écart du regard au centre de la case cliquée (au-delà de l'écart naturel : on ne
        vise jamais le centre exact)."""
        demi = min(case_rect.w, case_rect.h) / 2
        ex, ey = ecart_au_dela(gx - case_rect.centerx, gy - case_rect.centery, SEUIL_PRECISION * demi)
        self.confiance.ecart_clic(now, ex / w, ey / h)

    def proposition(self, now, w, h, case, dans_zone, regard_ok, actif, tracker):
        """Gère la proposition de recentrage. Renvoie la progression de la fixation (0 à 1) quand elle
        est proposée, sinon None. `dans_zone` : le regard est dans la zone morte. Après `duree_fixation`
        de regard dans la zone, recentre le tracker."""
        c = self.confiance
        if not actif or now < self._pause:
            self.propose, self._debut_fixation = False, None
            return None
        if not self.propose:
            if c.baisse_durable(now, SEUIL_PRECISION * case, w, h):
                self.propose = True
                print("[SUIVI] confiance basse : recentrage proposé au centre de l'écran")
        else:
            r = c.rayon_px(w, h)
            if r is not None and r <= SEUIL_PRECISION * case:
                self._depuis_ok = self._depuis_ok or now
                if now - self._depuis_ok >= DELAI_RECENTRAGE_RETOUR_S:
                    self.propose, self._depuis_ok = False, None
            else:
                self._depuis_ok = None
        if not self.propose:
            self._debut_fixation = None
            return None
        if not (dans_zone and regard_ok):
            self._debut_fixation = None
            return 0.0
        if self._debut_fixation is None:
            self._debut_fixation = now
        p = (now - self._debut_fixation) / self.duree_fixation
        if p >= 1:
            tracker.recenter()
            print("[SUIVI] recentrage validé par fixation du centre")
            self.propose, self._debut_fixation, self._pause = False, None, now + PAUSE_RECENTRAGE_S
            self.confiance.reset()
            return 1.0   # une dernière image : la boucle principale confirme par un message
        return p


class TrackerSouris:
    """Remplace le GazeTracker par la souris (option --souris)."""
    calibrating, calibrated, alive, status, frame, frame_id, qualite = False, True, True, "", None, 0, None
    paupieres = None   # pas de paupières : le mode safe par les yeux ne s'active jamais
    diag = None                    # pas de mesures de diagnostic (banc)
    controle_calibration = None    # pas de calibration, donc pas de contrôle de dérive
    regard_brut = None             # pas d'images : Visee prend le regard à chaque tour
    head_pose = None               # pas de tête : pas de retour de confiance (RetourConfiance)
    erreur_calibration = None
    angles_max = (1.0, 1.0)

    def __init__(self):
        self.gaze = (0.5, 0.5)

    def maj(self, w, h):
        x, y = pygame.mouse.get_pos()
        self.gaze = (x / w, y / h)

    def gaze_fresh(self, _):
        return pygame.mouse.get_focused()

    def calibration_state(self):
        return None

    def echantillons_calibration(self):
        return None

    def start(self):
        return self

    def close(self):
        pass

    start_calibration = cancel_calibration = recenter = reset = lambda self: None


def afficher_consigne(rendu, consigne):
    """Affiche la consigne de calibration (ex. « bouge doucement la tête ») sous le titre."""
    if not consigne:
        return
    img = rendu.texte(consigne, rendu.petit, rendu.t["texte"])
    zone = rendu.ecran.blit(img, img.get_rect(midtop=(rendu.d.w // 2, rendu.d.marge + 2 * rendu.petit)))
    pygame.display.update(zone)


def message_fin_calibration(rendu, tracker):
    """Message affiché à la fin d'une calibration : résultat (erreur en px), refus ou conseil de
    recommencer. Un conseil reste affiché plus longtemps (DUREE_CONSEIL_S)."""
    texte = getattr(tracker, "message_calibration", None)
    if not texte:
        texte = "Calibration terminée" if tracker.calibrated else "Calibration annulée"
    a_refaire = getattr(tracker, "calibration_a_refaire", False)
    rendu.message(texte, duree=DUREE_CONSEIL_S if a_refaire else None)


def fichier_calibration(av, v2):
    """Fichier de sauvegarde automatique de la calibration (un par version de tracker), ou None."""
    return DOSSIER_CALIBRATION / f"calibration_{'v2' if v2 else 'v1'}.npz" if av.sauvegarder_calibration else None


def charger_calibration(tracker, fichier):
    """Recharge la calibration sauvegardée, s'il y en a une. Retourne le message à afficher ou None."""
    if fichier is None or not hasattr(tracker, "load_calibration") or not fichier.exists():
        return None
    try:
        tracker.load_calibration(fichier)
    except ValueError as e:  # utils.ErreurCalibration : fichier illisible, autre version, autre caméra
        print(f"[CALIBRATION] {fichier} : {e}")
        return str(e)
    return "Calibration rechargée"


def creer_tracker(av, v2, fichier=None):
    """Tracker v1 (utils) par défaut, tracker 3D (utils_v2) avec --v2.
    `fichier` : sauvegarde automatique de la calibration (voir fichier_calibration).
    Import tardif : MediaPipe est long à charger."""
    if v2:
        from .utils_v2 import GazeTracker
    else:
        from .utils import GazeTracker
    kw = dict(cam_index=av.camera, resolution=tuple(int(v) for v in av.resolution_camera),
              blink_threshold=av.seuil_clignement, min_cutoff=av.filtre_stabilite,
              beta=av.filtre_reactivite, annotate=av.afficher_camera,
              recal_weight=av.recalibration_poids, recal_decay=av.recalibration_oubli,
              recal_max_points=int(av.recalibration_points_max),
              recal_window_s=av.recalibration_fenetre, calibration_file=fichier,
              exposure=av.exposition_camera, gain=int(av.gain_camera), cadence_fixe=av.cadence_fixe,
              iris_ellipse=av.iris_ellipse,
              recal_mise_en_place_s=av.recalibration_mise_en_place,
              recal_mise_en_place_facteur=av.recalibration_mise_en_place_facteur,
              controle_calibration=av.controle_calibration)
    if v2:
        kw["plisser"] = int(av.calibration_plisser)   # propre à la v2
    else:
        # le tracker v2 reçoit la coupure verticale par appliquer_au_tracker (il construit son filtre
        # sans ce paramètre)
        kw["min_cutoff_y"] = av.filtre_stabilite_vertical or None
    return GazeTracker(**kw)


def creer_rendu(cfg, ecran, tracker):
    """Les repères du centre des cases ne sont affichés que si la recalibration au clic est active."""
    rendu = Rendu(cfg, centres=(cfg.avance.recalibration_clic and cfg.avance.afficher_centres
                                and hasattr(tracker, "add_calibration_point")))
    rendu.construire(ecran)
    return rendu


def creer_fenetre(cfg, plein_ecran):
    if plein_ecran:
        return pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    return pygame.display.set_mode(tuple(int(v) for v in cfg.ecran.taille_fenetre), pygame.RESIZABLE)


def appliquer_au_tracker(tracker, av, fichier=None):
    """Réglages du tracker modifiables à chaud (camera et resolution_camera demandent un redémarrage)."""
    if hasattr(tracker, "calibration_file"):
        tracker.calibration_file = fichier
    if hasattr(tracker, "blink_threshold"):
        tracker.blink_threshold = av.seuil_clignement
    for axe, f in enumerate(getattr(tracker, "filters", ())):
        # axe y : sa propre coupure si filtre_stabilite_vertical > 0, sinon la même que x
        vertical = axe == 1 and av.filtre_stabilite_vertical > 0
        f.min_cutoff = av.filtre_stabilite_vertical if vertical else av.filtre_stabilite
        f.beta = av.filtre_reactivite
    if hasattr(tracker, "recal_weight"):
        tracker.recal_weight, tracker.recal_decay = av.recalibration_poids, av.recalibration_oubli
        tracker.recal_window_s = av.recalibration_fenetre
        if hasattr(tracker, "recal_mise_en_place_s"):
            tracker.recal_mise_en_place_s = av.recalibration_mise_en_place
            tracker.recal_mise_en_place_facteur = av.recalibration_mise_en_place_facteur
        if tracker.recal_points.maxlen != int(av.recalibration_points_max):
            tracker.recal_points = type(tracker.recal_points)(tracker.recal_points,
                                                              maxlen=int(av.recalibration_points_max))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    souris = "--souris" in sys.argv
    v2 = "--v2" in sys.argv
    chemin = args[0] if args else config.chercher(DOSSIER_CONFIG)
    try:
        cfg = config.charger(chemin)
    except config.ErreurConfig as e:
        print(e)
        sys.exit(1)

    pygame.init()
    pygame.display.set_caption("Eye Tracker")
    plein_ecran = cfg.ecran.plein_ecran
    ecran = creer_fenetre(cfg, plein_ecran)
    rendu = Rendu(cfg)
    rendu.construire(ecran)  # affiché pendant le chargement du tracker

    if souris:
        tracker, recharge = TrackerSouris(), None
    else:
        tracker = creer_tracker(cfg.avance, v2, fichier_calibration(cfg.avance, v2))
        appliquer_au_tracker(tracker, cfg.avance, tracker.calibration_file)  # coupure verticale du v2
        recharge = charger_calibration(tracker, tracker.calibration_file)  # avant start : pas d'état transitoire
    tracker.start()
    rendu = creer_rendu(cfg, ecran, tracker)
    if recharge:
        rendu.message(recharge)

    lignes, colonnes = cfg.ecran.grille
    nav = Navigation(cfg.menus, lignes * colonnes)
    selecteur = Selecteur(grace=cfg.reglages.tolerance_sortie)
    visee = Visee(creer_fixation(cfg.avance), *ecran.get_size())
    safe = ModeSafe()
    verrou = VerrouYeux()
    retour = RetourConfiance(cfg.avance.confiance_delai_recentrage, cfg.reglages.duree_clic)
    alerte = None   # texte d'alerte de l'en-tête : qualité du tracker ou cause de confiance basse
    executeur = actions.Executeur()
    surveillant = config.Surveillant(chemin)
    horloge = pygame.time.Clock()
    afficher_camera = cfg.avance.afficher_camera
    curseur, pop, etait_en_calibration, qualite = None, None, False, None
    print(__doc__)

    try:
        while tracker.alive:
            dt = horloge.tick(cfg.avance.images_par_seconde) / 1000
            now = time.monotonic()
            if hasattr(tracker, "taille_ecran"):  # erreur de calibration affichée en pixels
                tracker.taille_ecran = ecran.get_size()

            # --- évènements clavier / fenêtre ---
            quitter = False
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    quitter = True
                elif ev.type == pygame.VIDEORESIZE and not plein_ecran:
                    rendu.construire(pygame.display.get_surface())
                elif ev.type == pygame.KEYDOWN:
                    k = ev.key
                    if k == pygame.K_ESCAPE:
                        if tracker.calibrating:
                            tracker.cancel_calibration()
                        else:
                            quitter = True
                    elif k == pygame.K_c:
                        tracker.start_calibration()
                    elif k == pygame.K_SPACE:
                        tracker.recenter()
                    elif k == pygame.K_r:
                        tracker.reset()  # efface aussi la calibration sauvegardée
                        if not souris:
                            rendu.message("Calibration oubliée")
                    elif k == pygame.K_d:
                        afficher_camera = not afficher_camera
                        tracker.annotate = afficher_camera
                        rendu.tout = True
                    elif k == pygame.K_f:
                        plein_ecran = not plein_ecran
                        ecran = creer_fenetre(cfg, plein_ecran)
                        rendu.construire(ecran)
            if quitter:
                break

            # --- rechargement à chaud : le fichier de configuration a été modifié ---
            try:
                nouvelle = surveillant.verifier(now)
            except config.ErreurConfig as e:
                print(f"[CONFIG] modification ignorée, l'ancienne configuration reste active.\n{e}")
                rendu.message("Configuration invalide : voir la console")
                nouvelle = None
            if nouvelle is not None:
                ancienne, cfg = cfg, nouvelle
                if (cfg.ecran.plein_ecran != ancienne.ecran.plein_ecran
                        or (not plein_ecran and cfg.ecran.taille_fenetre != ancienne.ecran.taille_fenetre)):
                    plein_ecran = cfg.ecran.plein_ecran
                    ecran = creer_fenetre(cfg, plein_ecran)
                if cfg.avance.afficher_camera != ancienne.avance.afficher_camera:
                    afficher_camera = cfg.avance.afficher_camera
                    tracker.annotate = afficher_camera
                if (cfg.avance.camera != ancienne.avance.camera
                        or cfg.avance.resolution_camera != ancienne.avance.resolution_camera
                        or cfg.avance.exposition_camera != ancienne.avance.exposition_camera
                        or cfg.avance.cadence_fixe != ancienne.avance.cadence_fixe
                        or cfg.avance.gain_camera != ancienne.avance.gain_camera
                        or cfg.avance.iris_ellipse != ancienne.avance.iris_ellipse):
                    print("[CONFIG] camera / resolution_camera / exposition_camera / cadence_fixe / gain_camera / iris_ellipse : relancer le "
                          "programme pour les appliquer.")
                selecteur.grace = cfg.reglages.tolerance_sortie
                visee = Visee(creer_fixation(cfg.avance), *ecran.get_size())
                appliquer_au_tracker(tracker, cfg.avance, fichier_calibration(cfg.avance, v2))
                rendu = creer_rendu(cfg, ecran, tracker)
                lignes, colonnes = cfg.ecran.grille
                nav.remplacer(cfg.menus, lignes * colonnes)
                selecteur.bloquer()  # le bouton sous le regard a pu changer : il faut d'abord le quitter
                rendu.message("Configuration rechargée")
                print(f"[CONFIG] {chemin} rechargé.")

            # --- commandes venant des actions (navigation, messages) ---
            while not executeur.vers_interface.empty():
                cmd = executeur.vers_interface.get_nowait()
                if cmd[0] == "message":
                    rendu.message(cmd[1])
                    continue
                if cmd[0] == "calibrer":
                    tracker.start_calibration()
                    continue
                if cmd[0] == "ouvrir":
                    nav.ouvrir(cmd[1])
                elif cmd[0] == "retour":
                    nav.retour()
                elif cmd[0] == "accueil":
                    nav.accueil()
                selecteur.bloquer()  # le bouton sous le regard a changé : il faut d'abord le quitter

            # --- calibration ---
            if tracker.calibrating:
                retour.reset()
                rendu.dessiner_calibration(tracker.calibration_state())
                afficher_consigne(rendu, getattr(tracker, "calibration_hint", None))  # v2 uniquement
                selecteur.reset()
                visee.reset()
                verrou.reset()
                etait_en_calibration = True
                continue
            if etait_en_calibration:
                etait_en_calibration = False
                message_fin_calibration(rendu, tracker)

            # --- mode safe par les yeux : fermés 3 s -> verrouillé, 2 clins du même œil -> reprise ---
            etait_verrou = verrou.actif
            if cfg.avance.safe_yeux_fermes:
                verrou.update(getattr(tracker, "paupieres", None), now, cfg.avance.seuil_clignement,
                              cfg.avance.delai_yeux_fermes, cfg.avance.fenetre_clins)
            else:
                verrou.reset()
            if verrou.actif != etait_verrou:
                print("[SAFE] yeux fermés : sélection suspendue (deux clins d'œil du même œil pour reprendre)."
                      if verrou.actif else "[SAFE] clins d'œil reçus : sélection réactivée.")
            if verrou.actif:
                selecteur.reset()
                visee.reset()
                curseur = None
                rendu.dessiner_safe(yeux=True)
                continue

            # --- regard -> cible ---
            w, h = ecran.get_size()
            if souris:
                tracker.maj(w, h)
            regard_ok = tracker.gaze_fresh(cfg.avance.delai_perte_regard)

            # --- mode safe : regard hors de l'écran -> aucune sélection ---
            etait_safe = safe.actif
            if cfg.avance.mode_safe:
                hors_ecran = safe.update(tracker.gaze, now, cfg.avance.zone_safe, cfg.avance.delai_safe)
            else:
                safe.reset()
                hors_ecran = False
            if safe.actif != etait_safe:
                print("[SAFE] regard hors de l'écran : sélection suspendue." if safe.actif
                      else "[SAFE] regard revenu sur l'écran : sélection réactivée.")
            if safe.actif:
                selecteur.reset()
                visee.reset()
                curseur = None  # repart de la position du regard au retour
                rendu.dessiner_safe()
                continue

            gx = min(max(tracker.gaze[0], 0.0), 1.0) * (w - 1)
            gy = min(max(tracker.gaze[1], 0.0), 1.0) * (h - 1)
            # visée : médiane de la fixation en cours (si activée, sur le regard brut), sinon le regard
            # filtré ; le curseur affiché reste lissé sur le regard filtré (saccades, poursuites)
            visee.taille = (w, h)
            vx, vy = visee.update(tracker.gaze, getattr(tracker, "regard_brut", None), now) if regard_ok else (gx, gy)
            # curseur affiché lissé (l'écran tourne plus vite que la caméra) ; la détection utilise le regard brut
            if curseur is None:
                curseur = [gx, gy]
            k = 1 - math.exp(-dt / 0.05)
            curseur[0] += (gx - curseur[0]) * k
            curseur[1] += (gy - curseur[1]) * k

            boutons = nav.boutons()
            cible, duree, couleur = None, None, None
            if regard_ok and not hors_ecran:
                cible = rendu.d.zone_at(vx, vy)
                if cible in (GAUCHE, DROITE):
                    duree = cfg.reglages.duree_clic if nav.npages > 1 else None
                elif cible != MORTE and boutons[cible] is not None:
                    duree = boutons[cible].duree_clic or cfg.reglages.duree_clic
                    couleur = boutons[cible].couleur

            if selecteur.update(cible, now, duree, repeter=cible in (GAUCHE, DROITE)):
                pop = ((gx, gy), now)
                if cible in (GAUCHE, DROITE):
                    sens = -1 if cible == GAUCHE else 1
                    nav.defiler(sens)
                    rendu.glisser(sens)
                else:
                    bouton = boutons[cible]
                    if (cfg.avance.recalibration_clic and tracker.calibrated
                            and hasattr(tracker, "add_calibration_point")):  # pas en mode souris
                        # point de calibration entre le centre de la case et le regard au moment du clic,
                        # d'autant moins pris en compte que le regard est loin du centre
                        case = rendu.d.cartes[cible]
                        poids = poids_recalibration((gx, gy), case)
                        if poids > 0:
                            retour.clic(now, gx, gy, case, w, h)
                            a = cfg.avance.recalibration_part_centre
                            tracker.add_calibration_point(((a * case.centerx + (1 - a) * gx) / (w - 1),
                                                           (a * case.centery + (1 - a) * gy) / (h - 1)), now,
                                                          poids=poids)
                        else:
                            print("[RECALIBRATION] clic ignoré : regard loin du centre de la case")
                    executeur.lancer(bouton.etapes)
                    if not bouton.navigue:
                        rendu.message(bouton.texte or "Action")
                        if cfg.reglages.retour_apres_action and len(nav.pile) > 1:
                            executeur.lancer([("accueil", [])])  # après la fin de la séquence
                boutons = nav.boutons()

            statut = None if tracker.calibrated else "Non calibré · touche C"
            # --- retour de confiance : halo, cause de la baisse, proposition de recentrage ---
            halo, proposition = None, None
            if cfg.avance.confiance_halo and not souris and tracker.calibrated:
                demi = min(rendu.d.cw, rendu.d.ch) / 2
                retour.duree_fixation = cfg.reglages.duree_clic
                retour.confiance.delai_baisse = cfg.avance.confiance_delai_recentrage
                alerte = retour.maj(tracker, now, w, h, demi, tracker.qualite)
                halo = retour.halo(w, h, demi)
                if halo is not None:
                    marge = min(halo[0], 0.5 * min(rendu.d.a, rendu.d.b))
                    proposition = retour.proposition(
                        now, w, h, demi, rendu.d.a > 0 and rendu.d.dans_zone_morte(vx, vy, marge),
                        regard_ok and not hors_ecran, cfg.avance.confiance_recentrage, tracker)
                if proposition is not None and proposition >= 1:
                    rendu.message("Regard recentré")
            else:
                alerte = tracker.qualite
                retour.reset()
            if alerte != qualite:
                qualite = alerte
                print(f"[SUIVI] {qualite}" if qualite else "[SUIVI] qualité correcte")
            rendu.dessiner(nav.menu, nav.page, nav.npages, boutons, nav.fil(), statut, qualite=qualite,
                           halo=halo if regard_ok else None, proposition=proposition,
                           survol=cible if duree is not None else None,
                           progression=selecteur.progression(now, duree),
                           curseur=curseur, regard_ok=regard_ok, pop=pop, couleur_anneau=couleur,
                           camera=(tracker.frame, tracker.frame_id) if afficher_camera and not souris else None)
        else:  # sortie de boucle sans Échap ni fermeture de la fenêtre
            print("[CAMERA] la caméra ne donne plus d'image : arrêt du programme.")
    finally:
        tracker.close()
        pygame.quit()


if __name__ == "__main__":
    main()
