"""Fusion de la v2 (iris) et d'un modèle de regard, selon leur fiabilité, par axe et dans le temps.

Chaque source donne un point de l'écran, après sa propre calibration. Son erreur a deux parts :

- une erreur **systématique**, propre à la direction regardée (calibration imparfaite, biais de la
  mesure de l'œil pour ce regard), constante pendant une fixation : écart-type `sys` ;
- un **bruit** d'une image à l'autre (landmarks, capteur) : écart-type `bruit`.

La v2 a en plus un **biais lent** (dérive verticale en usage : paupières qui se relâchent, posture).

`FiltreFusion` estime le regard fixation par fixation. Depuis la dernière saccade, il tient pour
chaque source une moyenne à oubli exponentiel (constante `TAU_FIXATION`) et le nombre effectif
d'images qu'elle résume. Le regard fusionné est la moyenne des deux, pondérée par l'inverse de leur
variance, sys² + bruit² / n, par axe. Ainsi :

- à chaque image, le bruit est moyenné, et les erreurs systématiques des deux sources, peu
  corrélées, se compensent en partie (pondération par l'inverse des variances) ;
- le poids d'une source ne dépend pas du nombre de ses images (le bruit se moyenne, pas l'erreur
  systématique) : le réseau lancé **une image sur N** garde presque tout son poids ;
- après une saccade, la v2 (à chaque image) place tout de suite le regard ; le réseau corrige dès
  qu'il donne une estimation ;
- le biais lent de la v2 est suivi par une moyenne lente (`TAU_BIAIS`) de l'écart v2 - modèle, et
  retiré de la v2 au-delà de son propre bruit (`biais_applique`) : le modèle corrige la dérive de la
  v2 ;
- si les deux sources sont en désaccord au-delà de `SEUIL_DESACCORD` écarts-types (erreur aberrante,
  fréquente avec l'iris), la variance de la v2 est gonflée d'autant pour la fixation : la v2 compte
  moins, sans être ignorée (queue lourde plutôt que rejet).

Saccade : nouvelle mesure à plus de `SEUIL_SACCADE` écarts-types (norme sur les 2 axes) de la
moyenne de sa source. Le modèle, plus fiable, décide quand il est là : si seule la v2 saute, c'est
une mesure aberrante de l'iris, ignorée pour cette image. Sur une image sans réseau, un saut de la v2
n'est une saccade que si l'image suivante le confirme (une image de retard) : une mesure aberrante
isolée ne déplace pas le regard. Une mesure qui ne saute pas est bornée à `BORNE_BRUIT` écarts-types
de la moyenne de la fixation avant d'y entrer.

Les écarts-types s'apprennent à la calibration (`variances_calibration`) : validation croisée par
cible pour la part systématique, dispersion intra-cible pour le bruit. La classe ne connaît pas les
unités (fraction de la fenêtre dans le tracker, px dans le banc d'arbitrage).
"""
import math

import numpy as np

TAU_FIXATION = 0.5      # s : oubli des moyennes d'une fixation (suit un regard qui glisse lentement)
TAU_BIAIS = 20.0        # s : moyenne lente de l'écart v2 - modèle (biais lent de la v2)
SEUIL_SACCADE = 4.0     # écarts-types (norme sur les 2 axes)
SEUIL_DESACCORD = 2.5   # écarts-types, par axe
BORNE_BRUIT = 2.5       # écarts-types : une mesure est bornée à cet écart de la moyenne de sa fixation
DUREE_FIXATION_TYPIQUE = 1.0   # s : sert à estimer le bruit de la moyenne lente du biais
SOURCES = ("v2", "modele")
# A priori des écarts-types (proportions entre sources), mélangé à l'estimation de la calibration
# comme POIDS_A_PRIORI cibles de plus. None : estimation de la calibration seule.
POIDS_A_PRIORI = 5.0
SYS_MIN = 1e-4          # plancher des écarts-types (évite une variance nulle)


class Source:
    """Moyenne à oubli exponentiel d'une source pendant la fixation en cours."""

    __slots__ = ("moyenne", "n", "t")

    def __init__(self):
        self.moyenne, self.n, self.t = None, 0.0, None

    def ajouter(self, t, z, tau):
        if self.moyenne is None:
            self.moyenne, self.n = z.copy(), 1.0
        else:
            self.n = self.n * math.exp(-max(t - self.t, 0.0) / tau) + 1.0
            self.moyenne = self.moyenne + (z - self.moyenne) / self.n
        self.t = t


class FiltreFusion:
    """Fusion temporelle de deux sources (v2, modèle) ; une source peut manquer à toute image.

    sys, bruit : dict source -> écart-type (2,) par axe ; une source absente du dict n'est jamais
    utilisée (filtre à une seule source, pour comparer à armes égales)."""

    def __init__(self, sys, bruit, tau_fixation=TAU_FIXATION, tau_biais=TAU_BIAIS,
                 seuil_saccade=SEUIL_SACCADE, seuil_desaccord=SEUIL_DESACCORD, corriger_biais=True):
        self.sources = [s for s in SOURCES if s in sys]
        if not self.sources:
            raise ValueError("au moins une source")
        self.sys = {s: np.maximum(np.asarray(sys[s], float), SYS_MIN) for s in self.sources}
        self.bruit = {s: np.maximum(np.asarray(bruit[s], float), SYS_MIN) for s in self.sources}
        self.tau_fixation, self.tau_biais = tau_fixation, tau_biais
        self.seuil_saccade, self.seuil_desaccord = seuil_saccade, seuil_desaccord
        self.corriger_biais = corriger_biais and len(self.sources) == 2
        self.reset()

    def reset(self, garder_biais=False):
        """Oublie la fixation en cours (et le biais lent, sauf garder_biais)."""
        self.fix = {s: Source() for s in self.sources}
        self.gonflement = np.ones(2)     # facteur de variance de la v2 pour la fixation (désaccord)
        self.saccades = 0
        self.regard = None
        self.candidat = None             # saut de la v2 en attente de confirmation (image suivante)
        if not garder_biais:
            self.biais = np.zeros(2)
            self.t_biais = None

    def _saute(self, s, z):
        f = self.fix[s]
        if f.moyenne is None:
            return False
        var = self.bruit[s] ** 2 * (1.0 + 1.0 / f.n)
        return float(np.sum((z - f.moyenne) ** 2 / var)) > self.seuil_saccade ** 2

    def _nouvelle_fixation(self):
        for s in self.sources:
            self.fix[s] = Source()
        self.gonflement = np.ones(2)
        self.saccades += 1

    def poids(self):
        """Poids (2,) de la v2 par axe dans le regard fusionné (0 : modèle seul), ou None."""
        v, m = self.fix.get("v2"), self.fix.get("modele")
        if v is None or m is None or v.moyenne is None or m.moyenne is None:
            return None
        var_v = (self.sys["v2"] ** 2 + self.bruit["v2"] ** 2 / v.n) * self.gonflement
        var_m = self.sys["modele"] ** 2 + self.bruit["modele"] ** 2 / m.n
        return var_m / (var_v + var_m)

    def update(self, t, v2=None, modele=None):
        """Mesures de l'image (point (2,) ou None par source) à l'instant t (s) -> regard fusionné (2,),
        ou None si aucune source n'a encore rien donné."""
        z = {"v2": v2, "modele": modele}
        z = {s: (None if z[s] is None else np.asarray(z[s], float)) for s in self.sources}
        z = {s: v for s, v in z.items() if v is not None and np.all(np.isfinite(v))}
        if not z:
            return self.regard
        if self.corriger_biais and len(z) == 2:
            self._suivre_biais(t, z["v2"] - z["modele"])
        if "v2" in z and self.corriger_biais:
            z["v2"] = z["v2"] - self.biais_applique()
        sauts = {s: self._saute(s, v) for s, v in z.items()}
        candidat, self.candidat = self.candidat, None
        if "modele" in z:
            if sauts["modele"]:
                self._nouvelle_fixation()
            elif sauts.get("v2") and self.fix["modele"].moyenne is not None:
                del z["v2"]                   # la v2 seule saute : mesure aberrante de l'iris
        elif sauts.get("v2"):
            # v2 seule : un saut n'est une saccade que si l'image suivante le confirme (une mesure
            # aberrante de l'iris est isolée, une saccade reste au même endroit)
            if candidat is not None and self._proches(candidat, z["v2"]):
                self._nouvelle_fixation()
                self.fix["v2"].ajouter(t, candidat, self.tau_fixation)
            else:
                self.candidat = z["v2"]
                return self.regard
        for s, v in z.items():
            self.fix[s].ajouter(t, self._borner(s, v), self.tau_fixation)
        self._desaccord()
        self.regard = self._estimer()
        return self.regard

    def _proches(self, a, b):
        var = 2.0 * self.bruit["v2"] ** 2
        return float(np.sum((a - b) ** 2 / var)) <= self.seuil_saccade ** 2

    def _borner(self, s, z):
        """Mesure ramenée à ± BORNE_BRUIT écarts-types de la moyenne de la fixation (robustesse aux
        mesures aberrantes trop petites pour passer pour une saccade)."""
        f = self.fix[s]
        if f.moyenne is None:
            return z
        lim = BORNE_BRUIT * self.bruit[s] * math.sqrt(1.0 + 1.0 / f.n)
        return f.moyenne + np.clip(z - f.moyenne, -lim, lim)

    def biais_applique(self):
        """Biais lent retiré de la v2 : l'estimation, diminuée de son bruit propre (zone morte d'un
        écart-type). Les erreurs systématiques des deux sources, différentes à chaque fixation, font
        fluctuer la moyenne lente ; seul un biais qui en sort clairement (une vraie dérive) est retiré."""
        sigma = np.sqrt((self.sys["v2"] ** 2 + self.sys["modele"] ** 2) * DUREE_FIXATION_TYPIQUE / (2.0 * self.tau_biais))
        return np.sign(self.biais) * np.maximum(np.abs(self.biais) - sigma, 0.0)

    def _suivre_biais(self, t, ecart):
        if self.t_biais is None:
            self.t_biais = t
            return    # premier couple : pas d'historique (le biais part de 0, calibration récente)
        a = 1.0 - math.exp(-max(t - self.t_biais, 0.0) / self.tau_biais)
        self.t_biais = t
        # écart borné : une mesure aberrante ne tire pas le biais (± 3 écarts-types attendus)
        lim = 3.0 * np.sqrt(self.sys["v2"] ** 2 + self.sys["modele"] ** 2)
        self.biais = self.biais + a * (np.clip(ecart, self.biais - lim, self.biais + lim) - self.biais)

    def _desaccord(self):
        if len(self.sources) < 2:
            return
        v, m = self.fix["v2"], self.fix["modele"]
        if v.moyenne is None or m.moyenne is None:
            return
        var = (self.sys["v2"] ** 2 + self.bruit["v2"] ** 2 / v.n
               + self.sys["modele"] ** 2 + self.bruit["modele"] ** 2 / m.n)
        k = np.abs(v.moyenne - m.moyenne) / (self.seuil_desaccord * np.sqrt(var))
        self.gonflement = np.maximum(self.gonflement, k * k)

    def _estimer(self):
        num, den = np.zeros(2), np.zeros(2)
        for s in self.sources:
            f = self.fix[s]
            if f.moyenne is None:
                continue
            var = self.sys[s] ** 2 + self.bruit[s] ** 2 / f.n
            if s == "v2":
                var = var * self.gonflement
            num += f.moyenne / var
            den += 1.0 / var
        return num / den if np.all(den > 0) else self.regard


def fusion_statique(p_v2, p_modele, sys, bruit, seuil_desaccord=SEUIL_DESACCORD):
    """Fusion image par image, sans mémoire (lots d'images : calibration, contrôle de dérive, banc).

    p_v2, p_modele : (N, 2) ; une ligne NaN = source absente pour cette image. Même règle que
    FiltreFusion pour une fixation d'une seule image."""
    p_v2, p_modele = np.atleast_2d(np.asarray(p_v2, float)), np.atleast_2d(np.asarray(p_modele, float))
    var_v = sys["v2"] ** 2 + bruit["v2"] ** 2
    var_m = sys["modele"] ** 2 + bruit["modele"] ** 2
    k = np.abs(p_v2 - p_modele) / (seuil_desaccord * np.sqrt(var_v + var_m))
    var_v = var_v * np.maximum(1.0, np.nan_to_num(k, nan=1.0) ** 2)
    w = var_m / (var_v + var_m)
    out = w * p_v2 + (1 - w) * p_modele
    out = np.where(np.isfinite(p_modele), out, p_v2)
    return np.where(np.isfinite(p_v2), out, p_modele)


def ecarts_types(residus_groupes, dispersion, a_priori=None, poids_a_priori=POIDS_A_PRIORI):
    """(sys, bruit) d'une source, par axe, à partir de la calibration.

    residus_groupes : (G, 2) erreur moyenne de chaque cible en validation croisée (la cible exclue de
    l'ajustement) ; dispersion : (2,) écart-type des images autour de la moyenne de leur cible ;
    a_priori : écart-type systématique (2,) supposé, mélangé à l'estimation comme `poids_a_priori`
    cibles de plus (rétrécissement : 9 cibles donnent une variance à ± 50 % près)."""
    r = np.asarray(residus_groupes, float).reshape(-1, 2)
    r = r[np.all(np.isfinite(r), axis=1)]
    var = np.mean(r ** 2, axis=0) if len(r) else np.full(2, np.nan)
    if a_priori is not None and poids_a_priori:
        a = np.asarray(a_priori, float) ** 2
        var = a if not len(r) else (len(r) * var + poids_a_priori * a) / (len(r) + poids_a_priori)
    return np.sqrt(np.maximum(var, SYS_MIN ** 2)), np.maximum(np.asarray(dispersion, float), SYS_MIN)


def ecart_type_robuste(ecarts):
    """Écart-type par axe d'écarts (N, 2) centrés, estimé par la médiane des valeurs absolues
    (1,4826 × MAD) : le bruit de l'iris a une queue lourde (quelques images aberrantes)."""
    e = np.asarray(ecarts, float).reshape(-1, 2)
    e = e[np.all(np.isfinite(e), axis=1)]
    return 1.4826 * np.median(np.abs(e), axis=0) if len(e) else np.full(2, np.nan)


def a_priori_commun(sys_v2, sys_m):
    """A priori neutre pour le rétrécissement : la moyenne quadratique des deux sources, par axe. Les
    poids sont ainsi tirés vers 1/2, sans supposer laquelle des deux est la meilleure."""
    return np.sqrt((np.asarray(sys_v2, float) ** 2 + np.asarray(sys_m, float) ** 2) / 2.0)
