"""Protocole du banc de mesure : enchaînement des essais, trajectoires des cibles, unités physiques.

Le protocole est volontairement court (≈ 110 s de mesures, hors calibration et pauses) mais chaque
phase alimente plusieurs analyses :

  1. fixation  : 15 cibles fixes (dont le centre au début, au milieu et à la fin)
                 -> exactitude, stabilité, taille de cible fiable, dérive, ET réactivité (chaque
                    changement de cible est un échelon : latence, temps de montée, dépassement) ;
  2. poursuite : une cible en mouvement lent (Lissajous) puis rapide (cercle)
                 -> gain, erreur en mouvement, estimation du retard ;
  3. tete      : fixer le centre en tournant la tête, guidé par un repère « nez » qui parcourt les
                 bords de l'écran -> robustesse aux mouvements de tête (px par degré de rotation) ;
  4. selection : fixer le centre des vraies cases de l'interface (20 essais) -> clics réussis,
                 omissions et mauvaises cases avec la durée de fixation configurée (rejoué hors
                 ligne avec le Selecteur de l'application, sans et avec recalibration au clic).

L'ordre des cibles et la durée des fixations sont tirés au hasard à chaque passation (graine
enregistrée dans session.json) : l'utilisateur ne peut pas anticiper les sauts.

Hypothèse de base du banc : pendant la fenêtre de mesure, l'utilisateur regarde vraiment la cible.
Les fenêtres excluent le début de chaque essai (saccade, convergence du filtre) pour la rendre crédible.
"""
import math
import random
import unicodedata
from dataclasses import asdict, dataclass, field
from types import SimpleNamespace

# --- Fixations ----------------------------------------------------------------------------------
# Les passations réelles montrent un regard stabilisé ≈ 0,5–0,8 s après le saut (latence saccadique
# + convergence du filtre) : 0,9 s d'exclusion suffit. La fenêtre de mesure a une durée tirée au
# hasard (rythme légèrement variable : l'œil ne peut pas anticiper le saut suivant).
FIX_ETABLISSEMENT = 0.9        # s : saccade + convergence du filtre, exclus de l'exactitude / stabilité
FIX_MESURE = (1.0, 1.4)        # s : fenêtre de mesure, tirée uniformément dans cet intervalle
# 3x3 + 4 points intermédiaires, volontairement différents de la grille de calibration
# (0.05 / 0.35 / 0.65 / 0.95) : on mesure la généralisation, pas l'ajustement.
FIX_POSITIONS = ([(x, y) for y in (0.12, 0.5, 0.88) for x in (0.12, 0.5, 0.88)]
                 + [(x, y) for y in (0.31, 0.69) for x in (0.31, 0.69)])
CENTRE = (0.5, 0.5)

# --- Poursuite ----------------------------------------------------------------------------------
POURSUITE_DEPART = 1.0         # s : la cible reste immobile le temps que l'œil la rejoigne
POURSUITE_EXCLUSION = 0.6      # s après le départ : amorce de la poursuite oculaire, exclue
# amplitudes en fraction de la hauteur pour y, de la largeur pour x (le cercle est corrigé du rapport w/h)
# (le sens de parcours est tiré au hasard à chaque passation)
POURSUITES = [
    dict(nom="lente (Lissajous)", amplitude=(0.35, 0.30), freq=(0.2, 0.3), phase=(0.0, 0.0), duree=7.0),
    dict(nom="rapide (cercle)", amplitude=(None, 0.28), freq=(0.4, 0.4), phase=(math.pi / 2, 0.0), duree=5.0),
]

# --- Tête ---------------------------------------------------------------------------------------
# Les yeux restent sur le point central ; un repère « nez » parcourt l'écran et l'utilisateur pointe
# le nez dessus. Nez au bord de l'écran ≈ ±15–20° en yaw (écran de 30–35 cm à 40–60 cm), ±10–12° en
# pitch : l'amplitude ne dépend plus de l'utilisateur. Images clés (t en s, x, y normalisés).
TETE_EXCLUSION = 1.0           # s : repère au centre, pose de repos
TETE_BORD = 0.03               # position du repère au bord de l'écran
TETE_GUIDE = [(0.0, 0.5, 0.5), (1.0, 0.5, 0.5), (2.8, 1 - TETE_BORD, 0.5), (6.4, TETE_BORD, 0.5),
              (8.2, 0.5, 0.5), (9.4, 0.5, TETE_BORD), (11.8, 0.5, 1 - TETE_BORD), (13.0, 0.5, 0.5)]
TETE_DUREE = TETE_GUIDE[-1][0]

# --- Sélection ----------------------------------------------------------------------------------
# Chaque essai s'arrête SELECTION_APRES s après le déclenchement du clic (Selecteur rejoué en direct
# pendant la passation), et au plus tard duree_clic + SELECTION_MARGE_MAX s après l'apparition de la
# croix (les clics réussis des passations réelles prennent 2,3 à 3,2 s pour une fixation de 2 s).
# On garde ainsi la durée de fixation réelle de l'application tout en faisant 20 essais.
SELECTION_ESSAIS = 20          # bandes de défilement 2 fois chacune, les cases se partagent le reste
SELECTION_BANDES = 2
SELECTION_MARGE_MAX = 1.5      # s ajoutées à duree_clic : durée maximale d'un essai
SELECTION_APRES = 0.3          # s enregistrées après le déclenchement
SELECTION_TYPIQUE = 0.7        # s ajoutées à duree_clic pour un essai typique (durée prévue)


@dataclass
class Essai:
    phase: str                      # fixation | poursuite | tete | selection
    index: int                      # numéro dans la phase
    duree: float                    # s
    cible: tuple | None = None      # (x, y) normalisé dans la fenêtre (cible fixe)
    trajectoire: dict | None = None  # cible mobile (voir position_trajectoire)
    zone: object = None             # sélection : index de case ou "gauche" / "droite"
    exclusion: float = 0.0          # s exclues au début pour les mesures « en régime établi »
    debut: float | None = None      # instant réel d'apparition (renseigné pendant la passation)
    guide: list | None = None       # tête : images clés (t, x, y) du repère « nez »
    fin: float | None = None        # instant réel de fin (sélection : peut précéder debut + duree)

    def position(self, t):
        """Position (x, y) normalisée de la cible à l'instant absolu t."""
        if self.trajectoire is not None:
            return position_trajectoire(self.trajectoire, t - (self.debut or 0.0))
        return self.cible

    def vers_dict(self):
        return asdict(self)

    @classmethod
    def depuis_dict(cls, d):
        d = dict(d)
        for k in ("cible",):
            if d.get(k) is not None:
                d[k] = tuple(d[k])
        connus = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in connus})


@dataclass
class Phase:
    nom: str
    titre: str
    consigne: list
    essais: list = field(default_factory=list)

    @property
    def duree(self):
        """Durée maximale (s)."""
        return sum(e.duree for e in self.essais)

    def duree_prevue(self, duree_clic=None):
        """Durée attendue (s) : les essais de sélection s'arrêtent peu après le clic."""
        if self.nom != "selection" or duree_clic is None:
            return self.duree
        return sum(min(e.duree, duree_clic + SELECTION_TYPIQUE) for e in self.essais)


def position_trajectoire(tr, dt):
    """Position d'une cible mobile dt secondes après son apparition (immobile pendant tr['depart'])."""
    u = max(dt - tr["depart"], 0.0)
    (cx, cy), (ax, ay), (fx, fy), (px, py) = tr["centre"], tr["amplitude"], tr["freq"], tr["phase"]
    return (cx + ax * math.sin(2 * math.pi * fx * u + px),
            cy + ay * math.sin(2 * math.pi * fy * u + py))


def position_guide(guide, dt):
    """Position (x, y) du repère « nez » dt secondes après le début de l'essai (interpolation linéaire)."""
    if dt <= guide[0][0]:
        return tuple(guide[0][1:])
    for (t0, x0, y0), (t1, x1, y1) in zip(guide, guide[1:]):
        if dt <= t1:
            a = (dt - t0) / (t1 - t0) if t1 > t0 else 1.0
            return x0 + a * (x1 - x0), y0 + a * (y1 - y0)
    return tuple(guide[-1][1:])


def vitesse_trajectoire(tr, dt):
    """Vitesse (vx, vy) en fraction de fenêtre par seconde."""
    if dt < tr["depart"]:
        return 0.0, 0.0
    u = dt - tr["depart"]
    (ax, ay), (fx, fy), (px, py) = tr["amplitude"], tr["freq"], tr["phase"]
    return (ax * 2 * math.pi * fx * math.cos(2 * math.pi * fx * u + px),
            ay * 2 * math.pi * fy * math.cos(2 * math.pi * fy * u + py))


def disposition(w, h, params):
    """Découpage de l'écran de l'application (interface.Disposition) à partir de session['disposition']."""
    from ..interface import Disposition  # import tardif : pygame
    zm = params["zone_morte"]
    ecran = SimpleNamespace(grille=tuple(params["grille"]), largeur_bandes=params["largeur_bandes"],
                            zone_morte=SimpleNamespace(**zm))
    return Disposition(w, h, ecran)


def params_disposition(cfg_ecran):
    zm = cfg_ecran.zone_morte
    return {"grille": list(cfg_ecran.grille), "largeur_bandes": cfg_ecran.largeur_bandes,
            "zone_morte": {"largeur": zm.largeur, "hauteur": zm.hauteur,
                           "aplatissement_haut": zm.aplatissement_haut}}


def _melanger_sans_repetition(liste, rng, cle=lambda e: e):
    """Mélange en évitant deux éléments identiques consécutifs (quelques essais suffisent)."""
    for _ in range(200):
        rng.shuffle(liste)
        if all(cle(a) != cle(b) for a, b in zip(liste, liste[1:])):
            break
    return liste


def nouvelle_graine():
    """Graine aléatoire d'une passation (enregistrée dans session.json pour pouvoir la rejouer)."""
    return random.SystemRandom().randrange(2 ** 31)


def _cibles_selection(d, w, h, rng):
    """SELECTION_ESSAIS cibles : chaque bande SELECTION_BANDES fois, les cases se partagent le reste
    (aussi également que possible), dans un ordre aléatoire sans deux fois la même zone de suite."""
    cartes = [(i, (r.centerx / w, r.centery / h)) for i, r in enumerate(d.cartes)]
    bandes = [(k, (r.centerx / w, r.centery / h)) for k, r in d.bandes.items()] * SELECTION_BANDES
    n_cases = max(SELECTION_ESSAIS - len(bandes), len(cartes))
    cases = []
    while len(cases) < n_cases:
        tour = list(cartes)
        rng.shuffle(tour)
        cases += tour[:n_cases - len(cases)]
    return _melanger_sans_repetition(cases + bandes, rng, cle=lambda c: c[0])


def construire(w, h, params_disp, duree_clic, graine=None):
    """Liste des phases du protocole pour une fenêtre de w x h pixels.
    graine : ordre et rythme des cibles (None : tirée au hasard ; voir nouvelle_graine)."""
    rng = random.Random(nouvelle_graine() if graine is None else graine)

    # 1. fixations : centre, 6 cibles, centre, 6 cibles, centre (dérive : début / milieu / fin)
    autres = [p for p in FIX_POSITIONS if p != CENTRE]
    rng.shuffle(autres)
    ordre = [CENTRE] + autres[:6] + [CENTRE] + autres[6:] + [CENTRE]
    fix = Phase("fixation", "Fixations", [
        "Un point va apparaître à différents endroits de l'écran.",
        "Regarde-le dès qu'il apparaît et garde les yeux dessus jusqu'à ce qu'il se déplace.",
        "Garde la tête à peu près immobile."])
    fix.essais = [Essai("fixation", i, round(FIX_ETABLISSEMENT + rng.uniform(*FIX_MESURE), 3), cible=p,
                        exclusion=FIX_ETABLISSEMENT) for i, p in enumerate(ordre)]

    # 2. poursuite (sens de parcours aléatoire)
    pou = Phase("poursuite", "Poursuite", [
        "Le point va se déplacer : suis-le des yeux le plus fidèlement possible.",
        "Il reste d'abord immobile une seconde, puis démarre lentement, puis plus vite.",
        "Garde la tête à peu près immobile."])
    for i, p in enumerate(POURSUITES):
        ax, ay = p["amplitude"]
        if ax is None:  # cercle : même rayon en pixels sur les deux axes
            ax = ay * h / w
        ax *= rng.choice((-1, 1))
        tr = dict(nom=p["nom"], centre=CENTRE, amplitude=(ax, ay), freq=p["freq"], phase=p["phase"],
                  depart=POURSUITE_DEPART)
        pou.essais.append(Essai("poursuite", i, POURSUITE_DEPART + p["duree"], trajectoire=tr,
                                exclusion=POURSUITE_DEPART + POURSUITE_EXCLUSION))

    # 3. tête, guidée par le repère « nez »
    tete = Phase("tete", "Mouvements de tête", [
        f"Garde les yeux sur le point central pendant {TETE_DUREE:.0f} secondes.",
        "Un cercle « nez » va parcourir les bords de l'écran : tourne LENTEMENT la tête pour pointer",
        "ton nez vers ce cercle (gauche-droite, puis haut-bas), sans quitter le point des yeux."])
    tete.essais = [Essai("tete", 0, TETE_DUREE, cible=CENTRE, exclusion=TETE_EXCLUSION,
                         guide=[list(k) for k in TETE_GUIDE])]

    # 4. sélection : centre des vraies cases (et des bandes de défilement)
    d = disposition(w, h, params_disp)
    cibles = _cibles_selection(d, w, h, rng)
    sel = Phase("selection", "Sélection", [
        "Les cases de l'interface s'affichent. Une croix indique la case à « cliquer » :",
        f"regarde la croix jusqu'à ce qu'elle se déplace (≈ {duree_clic + SELECTION_TYPIQUE:.1f} s par case).",
        "C'est le test le plus proche de l'usage réel."])
    sel.essais = [Essai("selection", i, duree_clic + SELECTION_MARGE_MAX, cible=p, zone=z)
                  for i, (z, p) in enumerate(cibles)]
    return [fix, pou, sel, tete]  # la tête en dernier : ses mouvements ne déplacent pas la pose des autres phases


# --- Sous-ensemble des étapes (option --etapes) -----------------------------------------------------
ETAPES = ("fixation", "poursuite", "selection", "tete")   # noms des phases, dans l'ordre de construire


def _sans_accents(texte):
    return "".join(c for c in unicodedata.normalize("NFD", texte) if unicodedata.category(c) != "Mn")


def lire_etapes(texte):
    """« tete,fixation » -> ["fixation", "tete"] : noms séparés par des virgules (accents et majuscules
    tolérés), remis dans l'ordre du protocole, sans doublon. ValueError si un nom est inconnu ou si
    la liste est vide."""
    noms = [_sans_accents(n.strip()).lower() for n in texte.split(",")]
    noms = [n for n in noms if n]
    valides = ", ".join(ETAPES)
    inconnus = [n for n in noms if n not in ETAPES]
    if inconnus:
        raise ValueError(f"étape inconnue : {', '.join(inconnus)} (étapes possibles : {valides})")
    if not noms:
        raise ValueError(f"aucune étape donnée (étapes possibles : {valides})")
    return [e for e in ETAPES if e in noms]


def selectionner(phases, etapes):
    """Ne garde que les phases nommées dans etapes (None : toutes). Les phases sont construites en
    entier avant d'être filtrées : avec la même graine, une étape a les mêmes cibles et le même
    rythme que dans le protocole complet, ce qui permet de comparer les passations."""
    if etapes is None:
        return list(phases)
    return [p for p in phases if p.nom in etapes]


def duree_totale(phases, duree_clic=None):
    """Durée attendue des mesures (s), hors calibration et pauses. Sans duree_clic : durée maximale."""
    return sum(p.duree_prevue(duree_clic) for p in phases)


def duree_max(phases):
    return sum(p.duree for p in phases)


# --- Unités physiques ---------------------------------------------------------------------------
class Unites:
    """Conversion pixels -> cm -> degrés d'angle visuel (si la taille de l'écran et la distance sont connues)."""

    def __init__(self, w, h, largeur_cm=None, distance_cm=None):
        self.w, self.h = w, h
        self.diag = math.hypot(w, h)
        self.px_par_cm = w / largeur_cm if largeur_cm else None
        self.distance_cm = distance_cm

    @property
    def physique(self):
        return self.px_par_cm is not None

    @property
    def angulaire(self):
        return self.px_par_cm is not None and self.distance_cm is not None

    def cm(self, px):
        return None if self.px_par_cm is None else px / self.px_par_cm

    def deg(self, px):
        """Angle visuel sous-tendu par px pixels vus de face (centrés sur l'axe du regard)."""
        if not self.angulaire:
            return None
        return math.degrees(2 * math.atan(px / self.px_par_cm / (2 * self.distance_cm)))

    def px_depuis_deg(self, deg):
        if not self.angulaire:
            return None
        return 2 * self.distance_cm * math.tan(math.radians(deg) / 2) * self.px_par_cm

    def texte(self, px, decimales=1):
        """« 42 px · 0.8 cm · 0.7° » (selon ce qui est connu)."""
        if px is None or (isinstance(px, float) and math.isnan(px)):
            return "—"
        morceaux = [f"{px:.0f} px"]
        if self.physique:
            morceaux.append(f"{self.cm(px):.{decimales}f} cm")
        if self.angulaire:
            morceaux.append(f"{self.deg(px):.{decimales}f}°")
        return " · ".join(morceaux)


def nouvelle_session(phases, w, h, params_disp, duree_clic, delai_perte_regard, tracker, largeur_cm=None,
                     source_largeur=None, distance_cm=None, filtres=None, date=None, graine=None, selection=None,
                     safe=None, recalibration=None, etapes=None, fixation=None):
    """Description d'une passation (enregistrée dans session.json, relue par l'analyse).
    selection : paramètres du Selecteur (ex. période de grâce) ; safe : mode safe (actif, zone, délai) ;
    recalibration : paramètres de la recalibration au clic (pour le rejeu hors ligne) ;
    fixation : réglages de la position médiane de la fixation (actif, methode, vitesse, dispersion, duree_min) ;
    etapes : sous-ensemble des étapes passées (option --etapes), None pour le protocole complet."""
    return dict(version=2, tracker=tracker, date=date, graine=graine, etapes=etapes,
                ecran=dict(w=w, h=h, largeur_cm=largeur_cm, source_largeur=source_largeur),
                distance_cm=distance_cm, disposition=params_disp, duree_clic=duree_clic,
                delai_perte_regard=delai_perte_regard, filtres=filtres or {}, selection=selection or {},
                safe=safe, fixation=fixation, recalibration=recalibration or {}, calibration=None, interrompu=False,
                phases=[dict(nom=p.nom, titre=p.titre, consigne=p.consigne, essais=[e.vers_dict() for e in p.essais])
                        for p in phases])
