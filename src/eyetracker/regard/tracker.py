"""Tracker « modèle de regard » : la v2, dont la mesure des yeux vient d'un réseau préentraîné.

Tout le reste est celui de la v2 (`utils_v2.GazeTracker`) : MediaPipe, modèle de tête et pose,
rayon de regard intersecté avec l'écran, filtre, clignements, contrôle de dérive, recalibration au
clic, sauvegarde. Seuls changent :

- la mesure : à chaque image (ou une image sur `une_image_sur`), l'estimateur donne le regard dans
  le repère caméra ; il est converti en angles (θ, φ) œil/tête avec la pose de la tête et :
  - remplace les angles de l'iris (fusion « modele ») ;
  - ou seulement l'angle vertical φ (fusion « hybride » : θ de l'iris, φ du modèle) ;
  - ou s'ajoute à ceux de l'iris (fusion « fusion ») : les deux sources ont chacune leur
    calibration, et `fusion.FiltreFusion` combine leurs points selon leur fiabilité apprise à la
    calibration (`ModeleFusion`), image par image et fixation par fixation. Les images sans réseau
    gardent le regard de la v2 ;
- la calibration : 9 cibles fixes (grille 3 × 3) puis les cibles « tête en mouvement », et un
  ajustement court (`calibration.ajuster_court` : écran + offset et gain des angles, 10 paramètres).

Le regard estimé voyage avec les landmarks, comme une ligne supplémentaire du tableau (voir
`completer_landmarks`) : la calibration de la v2, qui ne garde que les landmarks des images, le
retrouve ainsi à la fin, quand le modèle de tête définitif est construit.

Avant la première calibration, la pose de tête nécessaire à la normalisation vient d'un modèle de tête
provisoire construit sur les premières images.
"""
from collections import deque

import numpy as np

from ..utils import CAL_MARGIN, ErreurCalibration
from ..utils_v2 import Calibration3D, GazeTracker, GeoGazeModel, HeadModel, ajuster_recalage, stack_obs
from . import fusion as fu
from . import geometrie as geo
from .calibration import ajuster_court
from .estimateurs import Visage

FUSIONS = ("modele", "hybride", "fusion")
IMAGES_TETE_PROVISOIRE = 30     # images pour le modèle de tête provisoire (avant toute calibration)
GRILLE_REGARD = 3               # grille de calibration GRILLE_REGARD × GRILLE_REGARD


class TeteRegard(HeadModel):
    """Modèle de tête dont l'observation prend les angles du modèle de regard (dernière ligne des
    landmarks : regard dans le repère caméra, NaN si l'estimateur n'a rien donné)."""
    fusion = "modele"

    def observe(self, lmk):
        o = super().observe(lmk)
        if o is None:
            return None
        g = np.asarray(lmk[-1], float)
        if self.fusion == "fusion":   # angles de l'iris, puis ceux du réseau (NaN sans réseau)
            ang = geo.angles_tete(g, o["R"]) if np.all(np.isfinite(g)) else np.full(2, np.nan)
            o["ang"] = np.concatenate([o["ang"], ang])
            return o
        if not np.all(np.isfinite(g)):
            return None
        ang = geo.angles_tete(g, o["R"])
        o["ang_iris"] = o["ang"]
        o["ang"] = np.array([o["ang"][0], ang[1]]) if self.fusion == "hybride" else ang
        return o


class CalibrationRegard(Calibration3D):
    """Grille 3 × 3 de cibles fixes, puis la phase « tête en mouvement » ; ajustement court."""
    min_points = 7

    def __init__(self, head_phase=True, classe_tete=TeteRegard):
        super().__init__(head_phase=head_phase, plisser=0)
        n = GRILLE_REGARD
        pas = (1 - 2 * CAL_MARGIN) / (n - 1)
        grille = [(CAL_MARGIN + pas * c, CAL_MARGIN + pas * r) for r in range(n) for c in range(n)]
        rng = np.random.default_rng()
        grille = [grille[i] for i in rng.permutation(len(grille))]
        self.steps = [(t, "fix") for t in grille] + [s for s in self.steps if s[1] == "head"]
        self.plisse = set()
        self.classe_tete = classe_tete

    @staticmethod
    def ajuster(obs, targets, weights, p0=None, iters=60, ap_ref=None):
        return ajuster_court(obs, targets, weights)


def _obs_source(obs, source):
    """Observations d'une source de la fusion : angles de l'iris (colonnes 0-1, avec bv et ap) ou du
    réseau (colonnes 2-3, sans les signaux de la v2, comme le modèle seul)."""
    if source == "v2":
        return dict(obs, ang=obs["ang"][:, :2])
    n = len(obs["ang"])
    return dict(obs, ang=obs["ang"][:, 2:4], bv=np.zeros(n), ap=np.zeros(n))


class ModeleFusion:
    """Deux modèles calibrés (v2 : angles de l'iris ; modele : angles du réseau) et les écarts-types
    appris à la calibration (`sys`, `bruit` : dict source -> (2,), en fraction de la fenêtre).

    `predict` fusionne image par image sans mémoire (calibration, contrôle de dérive) ; le tracker
    utilise en plus `fusion.FiltreFusion` d'une image à l'autre. `p` et `ap_ref` sont ceux de la v2
    (affichage de fin de calibration, sauvegarde)."""

    def __init__(self, v2, modele, sys, bruit):
        self.v2, self.modele, self.sys, self.bruit = v2, modele, sys, bruit

    @property
    def p(self):
        return self.v2.p

    @property
    def ap_ref(self):
        return self.v2.ap_ref

    def sources(self, obs):
        """Points (N, 2) de la v2 et du modèle (NaN là où le réseau n'a rien donné)."""
        p_v2 = self.v2.predict(_obs_source(obs, "v2"))
        p_m = np.full_like(p_v2, np.nan)
        ok = np.all(np.isfinite(obs["ang"][:, 2:4]), axis=1)
        if ok.any():
            p_m[ok] = self.modele.predict(_obs_source({k: np.asarray(v)[ok] for k, v in obs.items()}, "modele"))
        return p_v2, p_m

    def predict(self, obs):
        return fu.fusion_statique(*self.sources(obs), self.sys, self.bruit)

    def filtre(self):
        return fu.FiltreFusion(self.sys, self.bruit)


def _groupes_cibles(targets):
    """Un groupe par cible distincte (les images d'une même cible de calibration)."""
    _, groupes = np.unique(np.round(np.asarray(targets, float), 6), axis=0, return_inverse=True)
    return groupes.ravel()


def ajuster_fusion(obs, targets, weights, iters_loo=15):
    """Calibration de la fusion : ajustement court de chaque source, puis écarts-types appris par
    validation croisée par cible (sys) et dispersion des images de chaque cible (bruit), rétrécis
    vers leur moyenne commune (fusion.ecarts_types, fusion.a_priori_commun)."""
    targets, weights = np.asarray(targets, float), np.asarray(weights, float)
    groupes = _groupes_cibles(targets)
    modeles, loo, disp = {}, {}, {}
    for s in fu.SOURCES:
        o = _obs_source(obs, s)
        ok = np.all(np.isfinite(o["ang"]), axis=1)
        o = {k: np.asarray(v)[ok] for k, v in o.items()}
        t, w, g = targets[ok], weights[ok], groupes[ok]
        if len(set(g)) < 4:
            raise ValueError(f"fusion : trop peu de cibles mesurées par la source {s}")
        modeles[s] = ajuster_court(o, t, w)
        pred = modeles[s].predict(o)
        ecarts, residus = [], []
        for k in np.unique(g):
            m = g == k
            ecarts.append(pred[m] - pred[m].mean(axis=0))
            ww = w.copy()
            ww[m] = 0.0
            if ww.sum() <= 0:
                continue
            mk = ajuster_court(o, t, ww, iters=iters_loo)
            residus.append((mk.predict({kk: v[m] for kk, v in o.items()}) - t[m]).mean(axis=0))
        loo[s], disp[s] = np.array(residus), fu.ecart_type_robuste(np.vstack(ecarts))
    brut = {s: fu.ecarts_types(loo[s], disp[s])[0] for s in fu.SOURCES}
    ap = fu.a_priori_commun(brut["v2"], brut["modele"])
    sys, bruit = {}, {}
    for s in fu.SOURCES:
        sys[s], bruit[s] = fu.ecarts_types(loo[s], disp[s], ap)
    return ModeleFusion(modeles["v2"], modeles["modele"], sys, bruit)


class CalibrationFusion(CalibrationRegard):
    """Calibration du tracker « fusion » : mêmes cibles, deux ajustements et les écarts-types.

    Les réajustements rapides de la validation croisée de Calibration3D.fit (p0 donné) gardent les
    écarts-types de l'ajustement complet, pour ne pas refaire une validation croisée dans chacun."""

    def __init__(self, head_phase=True, classe_tete=TeteRegard):
        super().__init__(head_phase=head_phase, classe_tete=classe_tete)
        self._complet = None

    def ajuster(self, obs, targets, weights, p0=None, iters=60, ap_ref=None):
        if p0 is None or self._complet is None:
            self._complet = ajuster_fusion(obs, targets, weights)
            return self._complet
        m = {}
        for s in fu.SOURCES:
            o = _obs_source(obs, s)
            ok = np.all(np.isfinite(o["ang"]), axis=1) & (np.asarray(weights) > 0)
            m[s] = ajuster_court({k: np.asarray(v)[ok] for k, v in o.items()}, np.asarray(targets)[ok],
                                 np.asarray(weights)[ok], iters=max(iters, 10))
        return ModeleFusion(m["v2"], m["modele"], self._complet.sys, self._complet.bruit)


class GazeTrackerModele(GazeTracker):
    """Tracker v2 dont la mesure des yeux vient de `estimateur` (voir estimateurs.Estimateur).

    Même interface que utils_v2.GazeTracker ; en plus : `estimateur`, `fusion`, `une_image_sur`
    (le réseau ne tourne qu'une image sur N ; réglable à chaud ; sans fusion, sa dernière estimation
    est gardée entre deux, avec « fusion » la v2 assure ces images), `regard_modele` (dernier regard
    estimé, repère caméra, ou None) et, avec la fusion « fusion », `sources_regard` : dernier
    (instant, point v2, point modèle ou None, poids de la v2 par axe ou None) pour le banc."""

    def __init__(self, estimateur, fusion="modele", une_image_sur=1, **kw):
        if fusion not in FUSIONS:
            raise ValueError(f"fusion inconnue : {fusion} (choix : {', '.join(FUSIONS)})")
        kw.setdefault("plisser", 0)
        super().__init__(**kw)
        self.estimateur, self.fusion = estimateur, fusion
        self.une_image_sur = max(1, int(une_image_sur))
        self._images_visage = 0
        self._dernier_regard = None
        self._filtre, self._filtre_de = None, None
        self.sources_regard = None
        self.VERSION_CALIBRATION = f"regard-{estimateur.nom}-{fusion}"
        self.classe_tete = type(f"TeteRegard_{fusion}", (TeteRegard,), {"fusion": fusion})
        self.regard_modele = None
        self._tete_provisoire = None
        self._images_provisoires = deque(maxlen=IMAGES_TETE_PROVISOIRE)

    def nouvelle_calibration(self):
        classe = CalibrationFusion if self.fusion == "fusion" else CalibrationRegard
        return classe(head_phase=self.head_phase, classe_tete=self.classe_tete)

    def _tete_pour_pose(self, lmk):
        """Modèle de tête pour la normalisation : celui de la calibration, sinon un provisoire."""
        if self.head is not None:
            return self.head
        if self._tete_provisoire is None:
            self._images_provisoires.append(lmk)
            if len(self._images_provisoires) < IMAGES_TETE_PROVISOIRE or self.cam is None:
                return None
            try:
                self._tete_provisoire = HeadModel.build(list(self._images_provisoires), self.cam)
            except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
                self._images_provisoires.clear()
                return None
        return self._tete_provisoire

    def completer_landmarks(self, lmk, image):
        g = None
        tete = self._tete_pour_pose(lmk)
        lancer = self._images_visage % self.une_image_sur == 0
        self._images_visage += 1
        if tete is not None and lancer:
            try:
                pose = tete.pose(lmk)
                g = self.estimateur.estimer(Visage(image, lmk, self.cam, pose))
            except (np.linalg.LinAlgError, ValueError, ZeroDivisionError) as e:
                print(f"[REGARD] estimation impossible : {e}")
                g = None
            self._dernier_regard = g
        elif not lancer and self.fusion != "fusion":
            # sans fusion, rien d'autre ne donne le regard : la dernière estimation du réseau (repère
            # caméra) est gardée jusqu'à la suivante, la pose de la tête restant celle de l'image
            g = self._dernier_regard
        self.regard_modele = g
        ligne = np.full((1, 3), np.nan) if g is None else np.asarray(g, float).reshape(1, 3)
        return np.vstack([lmk, ligne])

    # --- fusion « fusion » : filtre temporel, recalibration, sauvegarde ---
    def predire(self, obs, bv, now):
        if not isinstance(self.model, ModeleFusion):
            return super().predire(obs, bv, now)
        if self._filtre is None or self._filtre_de is not self.model:
            self._filtre, self._filtre_de = self.model.filtre(), self.model
        p_v2, p_m = self.model.sources(stack_obs([obs], [bv]))
        p_v2 = p_v2[0] if np.all(np.isfinite(p_v2[0])) else None
        p_m = p_m[0] if np.all(np.isfinite(p_m[0])) else None
        r = self._filtre.update(now, p_v2, p_m)
        self.sources_regard = (now, p_v2, p_m, self._filtre.poids())
        if r is None:
            r = p_v2 if p_v2 is not None else p_m
        return np.asarray(r, float)

    def _reset_filters(self):
        super()._reset_filters()
        if getattr(self, "_filtre", None) is not None:
            self._filtre.reset(garder_biais=True)

    def _ajuster_recal(self, obs, targets, sw):
        if not isinstance(self.base_model, ModeleFusion):
            return super()._ajuster_recal(obs, targets, sw)
        base, actuel = self.base_model, self.model
        deltas = getattr(self, "_recal_deltas", None) or {s: np.zeros_like(self.recal_delta) for s in fu.SOURCES}
        modeles = {}
        for s, sous in (("v2", base.v2), ("modele", base.modele)):
            o = _obs_source(obs, s)
            ok = np.all(np.isfinite(o["ang"]), axis=1)
            if ok.sum() < 3:   # pas assez d'images de cette source : sa correction reste la même
                modeles[s] = actuel.v2 if s == "v2" else actuel.modele
                continue
            deltas[s], modeles[s] = ajuster_recalage(sous, {k: np.asarray(v)[ok] for k, v in o.items()},
                                                     targets[ok], sw[ok], deltas[s])
        self._recal_deltas = deltas
        self.recal_delta = deltas["v2"]
        self.model = ModeleFusion(modeles["v2"], modeles["modele"], base.sys, base.bruit)

    def _clear_recal(self):
        self._recal_deltas = None
        super()._clear_recal()

    def _tableaux_calibration(self):
        m = self.base_model
        if not isinstance(m, ModeleFusion):
            return {}
        return {"params_modele": m.modele.p, "sys_v2": m.sys["v2"], "sys_modele": m.sys["modele"],
                "bruit_v2": m.bruit["v2"], "bruit_modele": m.bruit["modele"]}

    def _modele_sauvegarde(self, d):
        v2 = super()._modele_sauvegarde(d)
        if self.fusion != "fusion":
            return v2
        cles = ("params_modele", "sys_v2", "sys_modele", "bruit_v2", "bruit_modele")
        if any(k not in d for k in cles) or d["params_modele"].shape != v2.p.shape:
            raise ErreurCalibration("Calibration d'une autre version : ignorée")
        if any(d[k].shape != (2,) for k in cles[1:]):
            raise ErreurCalibration("Calibration d'une autre version : ignorée")
        return ModeleFusion(v2, GeoGazeModel(d["params_modele"], 0.0),
                            {"v2": d["sys_v2"], "modele": d["sys_modele"]},
                            {"v2": d["bruit_v2"], "modele": d["bruit_modele"]})

    def close(self):
        super().close()
        self.estimateur.fermer()


def lire_choix(texte):
    """« NOM » ou « NOM:fusion » -> (nom, fusion)."""
    nom, _, fusion = texte.partition(":")
    return nom, fusion or "modele"
