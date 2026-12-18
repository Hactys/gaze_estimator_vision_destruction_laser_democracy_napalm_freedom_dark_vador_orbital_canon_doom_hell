# Dérive verticale de la v2 : causes et corrections (17/12/2026, branche `v2.e-vertical-drift`)

Travail fait **hors ligne**, sans caméra ni utilisateur, sur les passations de `resultats_banc/`. Ce
document donne l'analyse des causes, les corrections codées et leur effet au rejeu, puis les passations
réelles qui restent à faire pour conclure.

## 1. En bref

- **Données exploitables : une seule passation.** Seule `2026-12-16_20h11_v2` a à la fois les colonnes de
  diagnostic (`ap, fl, bv, lum, theta, phi, paupières`) et la calibration (`calibration.npz`,
  `echantillons_calibration.npz`). Contrairement à ce qui était prévu, `20h23` n'a **ni** ces colonnes **ni**
  la calibration (14 colonnes, code antérieur au lot A1). Les passations du 9, du 14 et du 16/12 à 10h42 ne
  servent qu'à décrire la dérive.
- **La dérive « des fixations » a disparu avec la vraie `bv`.** Pente verticale pendant les 30 s de
  fixations : de −142 à −1100 px/min les 14 et 16/12 au matin (v2 qui lisait `fl`), +29 px/min à 20h11 et
  +11 px/min à 20h23 (vraie `bv`). Rejouée sur les mêmes images de 20h11, une v2 qui lit `fl` retrouve une
  dérive de **−273 à −308 px/min** vers le haut.
- **Mais deux mécanismes restent**, mesurés au rejeu de 20h11 :
  1. **Les paupières bougent lentement.** L'ouverture des yeux, comparée à celle de la calibration pour la
     même cible, passe de −0,043 à +0,02 en 30 s (r = 0,88 avec le temps). Toute entrée liée aux paupières
     fait alors dériver le curseur : `fl` (ancienne v2), et aussi le **terme d'ouverture `ap` de v2.b quand
     il est appris sans plissement** (−534 px/min au rejeu, contre +29 sans lui).
  2. **L'échelle du modèle est trop grande, et elle amplifie les déplacements de la tête.** L'affine
     plan → fenêtre de la calibration de 20h11 vaut ×2,2 en x et **×3,9 en y** de l'échelle physique de
     l'écran (une autre calibration réelle du 16/12 : ×1,6 et ×2,8). Un déplacement de 1 cm des yeux vers
     le bas déplace le curseur de **+501 px** au lieu de 0. Entre les fixations et la sélection, l'utilisateur
     a reculé (+0,7 cm) et ses yeux sont descendus d'environ 1,2 cm (reconstruction). Le biais vertical
     saute alors de −180 à +233 px. Le banc compte ce saut comme une dérive de +254 px/min.
- **Corrections codées** :
  - ancrage de l'échelle sur la taille physique de l'écran (réglage `avance.ancrage_echelle`, 0,2 par
    défaut) ;
  - terme d'ouverture nul sans cibles à plisser ;
  - enregistrement de la position de la tête et des landmarks d'usage au banc ;
  - outil de rejeu `eyetracker-banc --rejouer-modele`.
- **Effet au rejeu de 20h11 (ancrage 0,2)** : dérive sur 2 min de **+254 → +76 à +82 px/min** (IC95
  contenant 0), mauvaises cases **2 → 0**, omissions 2 → 1. Contrepartie : exactitude **303 → 333 à
  349 px**. Le décalage restant est constant, donc à la portée de la recalibration au clic (18/0/1 dans
  tous les cas).
- **Ce qui ne bouge pas** : la calibration elle-même est médiocre en vertical (validée y 294 px,
  résidus de −853 px sur certaines cibles). Elle fixe un plancher d'exactitude d'environ 250 à 300 px que
  rien, dans cette branche, ne fait descendre sous l'objectif de 150 px.

## 2. Méthode

1. **Mesures relatives à la calibration.** Sur les échantillons de calibration de 20h11, chaque grandeur
   (φ, `bv`, `ap`, `fl`) est régressée sur la cible et la pose de la tête. En usage, on regarde l'écart à
   cette valeur attendue, fixation par fixation : il dit si l'entrée a changé à cible égale.
2. **Rejeu du modèle** (`banc/rejeu_modele.py`). Le modèle est réajusté sur les échantillons de
   calibration, par le même code que `Calibration3D.fit`. Il prédit ensuite le regard de chaque image de la
   passation, et l'analyse complète du banc est refaite (dérive, sélection avec la logique de
   l'application, phase tête). Pour 20h11, la rotation de la tête est reconstruite depuis yaw et pitch,
   avec le roulis moyen. La position latérale et verticale des yeux, non enregistrée, est **recalculée** pour
   que le modèle enregistré redonne exactement le regard enregistré (reconstruction « approchée »).
   Validation : le modèle réajusté sans changement redonne **exactement** la passation enregistrée (303 px,
   +254 px/min, 16/2/2).
3. **Monde synthétique** de `test_v2_geometrie` : vérifier qu'en conditions bien posées, l'échelle libre
   reste proche de l'échelle physique (0,7 à 1,0) et que l'ancrage ne coûte rien.

**Limite principale.** Dans la reconstruction approchée, tout ce qui n'est pas mesuré (position verticale
des yeux, roulis) est attribué à la position de la tête. Le saut de position de 1,2 cm est donc déduit en
partie du regard lui-même. Deux indices indépendants vont dans le même sens :
- la distance enregistrée augmente (44,6 → 45,5 → 46,2 cm) ;
- l'iris mesuré tourne vers le haut au même moment (φ −0,8°, `bv` −0,03), comme il doit le faire quand la
  tête descend.

Les passations faites désormais enregistrent `ox`, `oy`, `roll` et les landmarks, ce qui supprime cette
limite.

## 3. Départager les hypothèses (passation 20h11)

| Hypothèse | Ce qu'on mesure | Verdict |
| --- | --- | --- |
| Paupières via `fl` (ancienne v2) | Rejeu avec `fl` : −273 à −308 px/min sur les fixations ; avec la vraie `bv` : +29. Couplage à cible fixe `dfl/dap` = +0,18 (r = 0,68). | **Cause de la dérive des passations des 14 et 16/12 au matin : probable** (une passation, rejeu) |
| Paupières via le terme `ap` (v2.b) appris sans plissement | Rejeu : −534 px/min sur les fixations (−500 avec l'ancrage). En calibration, `ap` baisse de 0,05 du haut au bas de l'écran : son coefficient apprend le regard, pas la paupière. | **Effet néfaste démontré au rejeu** quand il n'y a pas de cibles à plisser. Avec plissement (v2.b), non testable : aucune passation enregistrée. |
| Paupières via `bv` (blendshapes) | À cible fixe, `dbv/dap` = −0,94 (calibration) à −1,6 (sélection) ; `bv` pèse autant que l'iris dans φ′ (0,59 contre 0,61). Une variation de 0,05 de `bv` déplace le curseur d'environ 270 px. | Sensibilité réelle, **sans dérive monotone visible** sur 20h11. La « découpler » de `ap` (coefficient pris à cible fixe) dégrade tout (exactitude 421 à 478 px) : écarté. |
| Luminosité / exposition | `lum` de 92,7 à 91,4 sur toute la passation ; corrélation avec le biais vertical +0,01. | **Écartée pour 20h11** (éclairage stable, cadence fixe). À tester avec un éclairage qui change. |
| Lissage interne de MediaPipe | Non testable hors ligne (pas de vidéo). Le lissage agit à l'échelle de 0,5 s, pas de la minute. | **Non départagé**, peu probable comme cause d'une dérive lente. |
| Posture (déplacement de la tête) | Pitch et distance changent entre les phases. Le modèle a une échelle ×3,9 en y, soit +501 px par cm de translation verticale (131 px/cm attendus à angle fixe, 0 net). | **Cause probable des sauts de biais entre phases** (+413 px). Niveau de preuve : moyen (reconstruction en partie circulaire, deux calibrations réelles mal mises à l'échelle). |
| Calibration elle-même | Validée y 294 px ; résidus par cible de −853 à +459 px ; inclinaison de l'écran apprise de 25°. | Pas une dérive, mais le **plancher d'exactitude**. Hors du but de cette branche. |

**Mauvaises cases (2 sur 20 en v2.b).**
- 20h11, essai 1 : la cible est en haut à droite, juste après un clic en bas à droite. Le biais vertical
  est de +542 px sur la droite de l'écran, et le curseur reste dans la case du bas.
- 20h23, essai 3 : même configuration en sens inverse (biais vers le haut à droite).

Les deux viennent d'un **biais vertical qui dépend de x** (inclinaison et terme croisé θφ du modèle), plus
grand que la demi-distance entre les rangées. L'ancrage les supprime toutes les deux au rejeu de 20h11.

## 4. Corrections codées

| Commit | Contenu |
| --- | --- |
| `f15f96f` feat(v2) | **Ancrage de l'échelle** : `GeoGazeModel.fit(…, echelle)`, `Calibration3D.fit(cam, echelle)`, `echelle_fenetre`, `a_priori_echelle` ; réglage `avance.ancrage_echelle` (0,2 ; 0 = libre) ; l'application lit la largeur de l'écran dans l'EDID. **Terme d'ouverture nul sans cibles à plisser** (`Calibration3D.terme_ouverture`). `diag` porte `ox`, `oy`, `roll`, `lmk`. |
| `2f83568` feat(banc) | Colonnes `ox, oy, roll` ; `landmarks_usage.npz` ; `eyetracker-banc --rejouer-modele DOSSIER [--ancrages …]` (rejeu exact avec les landmarks, sinon par la pose, sinon approché). |

Tests : `tests/test_v2_echelle.py` et `tests/test_banc_rejeu_modele.py` (monde synthétique, graines fixes), et
ajouts dans `tests/test_banc_app.py`.

## 5. Effets au rejeu (20h11)

Toutes les variantes sont réajustées sur la même calibration et jouées sur les mêmes images. La sélection
est comptée en réussis / erreurs / aucun. Les essais arrêtés par le clic en direct (« indéterminés ») ne
sont pas comptés, d'où n = 17 à 20.

| Variante | Échelle / physique (x, y) | Exactitude (y) | Dérive y, 2 min | Fixations seules | Tête (px/°, erreur) | Sélection | Avec recal. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Enregistré (v2.1) | 2,16 / 3,85 | 303 (242) | +254 [+127 ; +382] | +29 | 33/29, 584 | 16/2/2 sur 20 | 18/0/1 |
| Libre + terme `ap` (v2.b sans plissement) | 2,07 / 2,83 | 299 (243) | +215 | **−534** | 44/29, 555 | 15/0/3 sur 18 | 17/0/2 |
| **Ancrage 0,2, sans `ap`** (défaut de la branche ici) | 1,34 / 1,87 | 349 (290) | **+76** [−41 ; +192] | +160 | 33/27, 551 | **17/0/1** sur 18 | 18/0/1 |
| Ancrage 0,3, sans `ap` | 1,55 / 2,39 | 336 (278) | +124 | +114 | 32/28, 543 | 17/0/1 sur 18 | 18/0/1 |
| Ancrage 0,1, sans `ap` | 0,86 / 1,44 | 391 (330) | −29 | +193 | 34/28, 647 | 16/1/0 sur 17 | 18/0/1 |
| Ancrage 0,2 + `ap` | 1,31 / 1,47 | 333 (274) | +82 | −499 | 48/25, 552 | 17/0/1 sur 18 | 18/0/1 |
| `fl` à la place de `bv` (ancienne v2) | — | 354 (304) | +64 | **−273** | 32/33, 552 | 17/0/0 sur 17 | 18/0/1 |

Lecture :
- l'ancrage supprime le saut de biais entre phases : dérive sur 2 min divisée par 3, et plus de mauvaise
  case ;
- il ne rend pas la calibration meilleure : le décalage moyen grandit (le curseur est environ 300 px trop
  haut sur toute la passation). Ce décalage est stable, et la recalibration au clic le rattrape (18 clics
  réussis sur 19) ;
- la « dérive des fixations seules » porte sur 30 s et 15 points : son IC95 couvre ±800 px/min, donc elle
  ne tranche pas entre les variantes sans `ap`. Elle tranche contre `fl` et contre `ap` sans plissement
  (−270 à −530 px/min, de façon reproductible) ;
- la compensation de la tête n'est pas dégradée (erreur de 543 à 575 px, contre 584 enregistrés), sauf
  avec l'ancrage serré à 0,1 (647 px).

Critères du but, au rejeu de 20h11 avec l'ancrage 0,2 :

| Critère | Objectif | Résultat |
| --- | --- | --- |
| Dérive | < 100 px/min | **atteint** (76) |
| Mauvaises cases | 0 | **atteint** (0) |
| Omissions | ≤ 2 | **atteint** (1) |
| Exactitude | < 150 px | **non atteint** (349 px) |
| Rapport y / x | < 1,5 | **non atteint** (2,0) |

Les deux derniers sont limités par la qualité de la calibration (validée 294 px en y), pas par la dérive.

## 6. Ce qui reste à vérifier en réel

Les corrections reposent sur **une** passation et une reconstruction en partie approchée. Le banc enregistre
désormais les landmarks : chaque nouvelle passation se rejoue **exactement** avec et sans ancrage, sans
passation de plus.

1. **Deux passations complètes avec le réglage par défaut** (ancrage 0,2, plissement 3), tête « naturelle »,
   séparées de quelques minutes :
   ```bash
   eyetracker-banc --v2
   eyetracker-banc --rejouer-modele resultats_banc/<dossier>          # libre / 0,3 / 0,2 / 0,1, avec et sans ap
   eyetracker-banc --comparer resultats_banc/<dossier1> resultats_banc/<dossier2>
   ```
   À regarder :
   - la ligne de fin de calibration dans la console (« echelle / physique x … y … » : elle doit être proche
     de 1) ;
   - la reconstruction « landmarks » dans le rejeu ;
   - la dérive sur 2 min, les mauvaises cases et les omissions, ancrage contre libre ;
   - la variante avec `ap` contre sans `ap` : elle dit si le plissement de v2.b rend le terme d'ouverture
     utile ou s'il faut le retirer.
2. **Une passation témoin sans ancrage**, pour une comparaison en direct et pas seulement au rejeu :
   ```bash
   sed 's/^  ancrage_echelle: .*/  ancrage_echelle: 0.0/' config/config.yaml > /tmp/config_libre.yaml
   eyetracker-banc --v2 /tmp/config_libre.yaml
   ```
3. **Test de posture**, pour valider le mécanisme d'amplification : `eyetracker-banc --v2 --etapes fixation,selection`, deux fois.
   - Première fois : tête immobile.
   - Deuxième fois : s'affaisser volontairement de 1 à 2 cm dans le fauteuil entre les fixations et la
     sélection.
   - Puis `--rejouer-modele` sur les deux. Attendu : avec l'échelle libre, le biais vertical saute
     d'environ 300 à 500 px par cm, et à peine avec l'ancrage. Les colonnes `oy` et `dist` de
     `mesures.csv` donnent le déplacement réel.
4. **Exposition et éclairage** : une passation avec `avance.exposition_camera` fixé, et une autre en
   changeant l'éclairage de la pièce pendant la sélection. On regarde la corrélation entre `lum` et le biais
   vertical dans le rapport.
5. **Paupières** : sur les passations des points 1 et 3, `eyetracker-banc --analyser` donne la corrélation
   entre le biais vertical et `ap` / `fl`. Une corrélation forte avec la variante sans `ap` désignerait
   `bv` comme dernière entrée sensible aux paupières.

**Si l'ancrage se confirme** : le garder à 0,2 par défaut. Le plancher d'exactitude relève alors de la
qualité de la calibration (branche `v2.d`) et des mesures verticales (`v2.c`).
**S'il dégrade l'exactitude sans réduire les sauts** : remettre `ancrage_echelle: 0`. Le réglage ne change
rien d'autre.
