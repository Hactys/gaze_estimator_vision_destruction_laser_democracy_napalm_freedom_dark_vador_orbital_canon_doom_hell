# Branche v2.c : d'autres sources de regard vertical — compte rendu (17/12/2026)

But de la branche : [BUT_BRANCHE.md](BUT_BRANCHE.md). Ce document dit ce qui est **mesuré**, ce qui
reste **hypothétique**, et les **passations** à faire pour conclure. Outils : § 12.6 de
[FONCTIONNEMENT.md](FONCTIONNEMENT.md).

## 1. En bref

- **Aucun signal déjà enregistré ne fait mieux que le φ de la v2 pour le vertical.** Blendshapes
  (`bv`), ouverture des yeux (`ap`), scores de clignement (`paupiere_g/d`), landmarks des paupières
  et position de l'iris par rapport aux coins ont été essayés seuls et combinés, dans trois
  situations (validation croisée dans la calibration, dans la passation, et transfert calibration →
  passation). Le meilleur résultat ne dépasse pas la v2, et l'objectif « −30 % » n'est atteint par
  aucun.
- **Même recalibré sur la passation elle-même, le vertical plafonne à 183 px** avec φ seul (contre
  242 px pour la v2 réelle), et ajouter `bv`, `ap` ou les paupières n'abaisse jamais ce plancher.
  L'information verticale manque dans ces mesures : il faut une autre source, d'où l'image de l'œil.
- **Un indice pour la branche v2.e (dérive) :** entre la calibration et la passation du 16/12 20h11,
  φ s'est décalé de −547 px équivalents (vers le haut), `bv` de −266 px seulement, `ap` de +63 px.
  Transféré seul, `bv` donne 250 px (biais −164) et φ seul 368 px (biais −362). `bv` dérive moitié
  moins que φ, mais il est moins précis par cible.
- **La chaîne « image de l'œil » est prête mais pas encore mesurée sur de vraies images.** Le banc
  enregistre désormais les vignettes des yeux (`--enregistrer-yeux`). Trois sources d'apparence
  (pixels, profils d'intensité, petit CNN) peuvent être évaluées hors ligne à la place de φ', dans
  le modèle 3D de la v2, qui garde la tête et l'horizontale. Sur des yeux synthétiques, elles battent
  une géométrie faussée (18 à 30 px contre 69 px en transfert), ce qui montre seulement que la
  chaîne fonctionne.
- **Coût :** 0,2 à 0,3 ms par image pour vignettes + ridge, environ 0,7 ms pour le CNN numpy (CPU
  portable chargé, 2 fils). C'est compatible avec 30 images/s. Raspberry Pi 5 non mesuré.

## 2. Données disponibles

| Passation | Colonnes de diagnostic | `echantillons_calibration.npz` | Vignettes |
| --- | --- | --- | --- |
| 2026-12-16_20h11_v2 | oui | oui (339 images, 16 cibles fixes + 3 « tête ») | non |
| 2026-12-16_20h23_v2 | **non** (contrairement à ce qu'on pensait) | non | non |
| plus anciennes | non | non | non |

Une seule passation se prête donc à l'analyse. Tous les chiffres ci-dessous viennent de 20h11 (écran
3840 × 2160, ~104 px/°). Ils portent sur 15 ou 16 cibles : un écart de 20 à 30 px n'est pas
significatif.

Commande : `PYTHONPATH=src venv/bin/python -m eyetracker.banc.vertical resultats_banc/2026-12-16_20h11_v2`.

## 3. Ce qui est mesuré

### 3.1 Chaque signal seul, sur les cibles fixes

*Bruit* = écart-type intra-cible ramené en pixels par la pente du signal. *Erreur LOGO* = erreur
d'une droite apprise sur les autres cibles, sur la cible laissée de côté.

| Signal | Passation : bruit / erreur LOGO (px) | Calibration : bruit / erreur LOGO (px) |
| --- | --- | --- |
| φ (v2, iris dans le modèle 3D) | 40 / **183** | 95 / 402 |
| `bv` (blendshapes bas − haut) | 40 / 246 | 91 / 439 |
| `ap` (ouverture) | 65 / 481 | 151 / 421 |
| paupière haute (landmark 159/386) | — | 132 / 352 |
| iris / coins de l'œil | — | 119 / 490 |
| `paupiere_g/d` (blendshapes de clignement) | 53 à 66 / 514 à 524 | — |
| `fl` (iris / milieu des paupières) | 289 / 504 | ~ aucune information |

En calibration, la tête bouge un peu d'une cible à l'autre (le tangage suit la cible, r = −0,47), ce
qui gonfle les erreurs d'un signal seul. φ et `bv` portent l'essentiel de l'information verticale,
avec un bruit comparable. Les signaux de paupières sont stables, mais ils ne disent presque rien du
regard.

### 3.2 Combinaisons (ridge, exactitude y en px)

| Signaux | LOGO calibration | LOGO passation | calibration → passation |
| --- | --- | --- | --- |
| v2 réelle (`ry`) | — | 186 (recalibrée) | **242** (référence) |
| φ seul | 411 | **183** | 368 |
| `bv` seul | 443 | 244 | 250 |
| φ + tangage + `ap` | 270 | 219 | 751 |
| φ + tangage + `bv` + `ap` | 294 | 216 | 742 |
| `bv` + `ap` + tangage | 295 | 253 | 572 |
| v2 + `ap` | — | 207 | — |
| v2 + scores de clignement | — | 211 | — |
| v2 + `bv` + `ap` + clignement | — | 276 (écart-type 27 au lieu de 37) | — |

Dans le transfert, les combinaisons avec le tangage échouent (742 à 799 px). En calibration, le
tangage suit la cible : la régression lui donne un poids qui ne veut rien dire ensuite. Un modèle
linéaire ne remplace pas la compensation géométrique de la tête de la v2. D'où le § 3.3.

### 3.3 Autres sources de φ' dans le modèle 3D de la v2 (LOGO calibration)

Le modèle de la v2 garde l'écran, la pose et θ'. Seul φ' est appris depuis la source, sur toutes les
cibles de calibration, cibles « tête » comprises (`GeoGazeModel.viser`).

| Source de φ' | exactitude y (px) | écart-type intra-cible (px) |
| --- | --- | --- |
| v2 (référence) | **332** | 54 |
| θ, φ, `bv`, `ap` et produits (≈ v2) | 354 | 48 |
| φ seul | 381 | 72 |
| φ + `ap` | 358 | 54 |
| φ + paupières (landmarks) | 381 | 49 |
| φ + `bv` + `ap` + paupières | 393 | 52 |
| `bv` seul | 423 | 50 |
| sans iris : `bv` + `ap` + paupières | 411 | 46 |
| iris/coins + paupières, sans modèle 3D | 511 | 53 |
| `ap` seul | 554 | 71 |
| paupières seules | 570 | 68 |

Aucune source ne bat la v2. Les sources sans iris donnent le regard le plus stable (46 à 50 px), mais
pas le plus juste.

### 3.4 Chaîne d'apparence sur yeux synthétiques (validation de l'outil seulement)

Dans ce test, une tête 3D synthétique (celle des tests de la v2) a son iris faussé verticalement de
0,4 px caméra (≈ 2°) à chaque cible, comme si une paupière en masquait le haut. Les vignettes sont
rendues depuis les vrais angles par `banc/oeil_synthetique.py`. L'écran fait 1000 px de haut.

| Source de φ' | LOGO calibration (px) | transfert → passation (px) | coût (ms/image) |
| --- | --- | --- | --- |
| v2 | 83 | 69 | — |
| pixels (ridge sur ACP) | 38 | 18 | 0,22 |
| profils d'intensité (ridge sur ACP) | 15 | 19 | 0,20 |
| φ + pixels | 40 | 21 | 0,29 |
| CNN numpy (2 conv, 60 époques) | 51 | 30 | 0,69 |

Ce test montre que la chaîne voit un gain quand il existe : vignettes, φ' visé, apprentissage,
transfert. **Il ne dit rien de la précision sur de vrais yeux.** L'entraînement complet (16 plis du
CNN + transfert) prend environ 2 min 20 s sur 2 fils.

## 4. Ce qui reste hypothétique

- **Les vraies vignettes portent-elles plus d'information verticale que l'iris de MediaPipe ?**
  C'est la question centrale, et elle n'est pas tranchée : aucune image d'œil réelle n'a encore été
  enregistrée.
- Une calibration de ~340 images suffit-elle à un CNN entraîné de zéro ? Sur données synthétiques,
  le ridge sur ACP fait déjà mieux que le CNN. Avec si peu d'images, un modèle linéaire sur l'apparence
  est le candidat le plus sûr. Un CNN préentraîné (ETH-XGaze, L2CS-Net : branche v2.f) est l'autre
  voie.
- La robustesse à l'éclairage (les vignettes sont normalisées œil par œil) et au lacet de la tête
  (non compensé dans la vignette) n'est pas mesurée.
- Le coût sur Raspberry Pi 5 n'est pas mesuré. On attend 3 à 5 fois celui du PC, soit environ 1 à
  3 ms.
- L'écart de dérive entre `bv` et φ (§ 1) repose sur une seule passation.

## 5. Passations à faire

Il en faut au moins **deux**, idéalement à des moments différents (lumière, fatigue). Chacune avec
la calibration v2 du banc et l'enregistrement des yeux :

```bash
cd /home/hactys/Documents/ISAE/projet_vision-worktrees/v2.c-cnn   # ou le dépôt, une fois la branche fusionnée
PYTHONPATH=src venv/bin/python -m eyetracker.banc --v2 --enregistrer-yeux
```

Protocole : la passation complète habituelle (≈ 80 s de calibration, puis fixations, poursuite,
sélection, tête). Rester installé comme en usage normal, sans chercher à ouvrir les yeux plus que
d'habitude. Le dossier `resultats_banc/<date>_v2/` doit contenir `calibration.npz`,
`echantillons_calibration.npz` (avec la clé `vignettes`) et `yeux.npz`, pour une dizaine de Mo.

Analyses, pour chaque dossier :

```bash
PYTHONPATH=src venv/bin/python -m eyetracker.banc.vertical resultats_banc/<dossier>
PYTHONPATH=src venv/bin/python -m eyetracker.banc.yeux resultats_banc/<dossier> --json resultats_banc/<dossier>/yeux.json
```

Critère de décision, sur les deux passations, en **transfert** (colonne « calibration → passation »)
face à la ligne `v2` du même tableau :

- une source d'apparence réduit l'exactitude verticale d'au moins 30 % **sur les deux** passations :
  l'intégrer au tracker derrière un réglage (`source_verticale`), φ' étant prédit par le régresseur
  appris à la fin de `Calibration3D.fit` ;
- gain inférieur à 30 % ou irrégulier : conclusion négative, documentée. Les sources préentraînées
  (branche v2.f) prennent alors le relais.
