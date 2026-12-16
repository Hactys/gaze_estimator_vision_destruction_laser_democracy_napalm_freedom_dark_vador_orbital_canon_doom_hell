# Améliorer le tracker v2 — leçons de la passation du 16 décembre 2026

Ce document part de la dernière passation du banc (`resultats_banc/2026-12-16_10h42_v2`) et de la calibration faite juste avant. Il la compare aux passations v2 des 9 et 14 décembre, cherche la cause des erreurs et propose des améliorations de la v2, classées par priorité, avec la façon de vérifier chacune. Il fait suite à [analyse_banc_2026-12-09.md](analyse_banc_2026-12-09.md).

## État d'avancement (branche `v2.1`)

Les améliorations du § 5 sont codées et testées. Elles n'ont pas encore été mesurées au banc avec une vraie caméra : c'est l'objet du § 6.

| Amélioration | État | Où |
| --- | --- | --- |
| A1 — enregistrer de quoi trancher | fait : colonnes `ap, fl, bv, lum, theta, phi, paupiere_g, paupiere_d` dans `mesures.csv` ; `calibration.npz`, `echantillons_calibration.npz` et `calibration_moyennes` dans la passation ; corrélations du biais vertical dans le rapport | `banc/`, `tracker.diag`, `echantillons_calibration()` |
| A2 — vraie `bv` | fait. Au lieu d'augmenter `CALIBRATION_FORMAT` (qui aurait invalidé les calibrations v1), le fichier v2 porte une clé `bv_index` ; un fichier sans elle est refusé (« autre version »). | `utils_v2.py` |
| A3 — contrôle de dérive | fait : pause de 10 s puis 3 cibles de contrôle ; réglage `controle_calibration` | `utils_v2.ControleDerive` |
| A4 — mise en place de la recalibration au clic | fait en v1 et v2 (réglages `recalibration_mise_en_place`, 60 s, et `recalibration_mise_en_place_facteur`, × 2) ; le banc peut appeler la vraie recalibration (`--recal-direct`) | `utils.py`, `utils_v2.py`, `banc/app.py` |
| A5 — filtre vertical séparé | fait : réglage `filtre_stabilite_vertical` (0 = comme `filtre_stabilite`, donc inactif par défaut) | `utils.SortieRegard`, `main.appliquer_au_tracker` |
| A6 — disposition | outil fait : `eyetracker-banc --analyser DOSSIER --disposition grille=2x2,zone_morte=30x20` ; la zone morte par défaut n'est pas changée | `banc/analyse.py` |
| A7 — guidage de la phase « tête » | fait : consigne qui alterne et trois jauges sous la cible | `utils_v2.py`, `interface.py` |

Le tracker simulé peut dériver (`eyetracker-banc --simulation --derive-y 600`) pour essayer A1 et A3 sans caméra.

## Sommaire

1. [En bref](#1-en-bref)
2. [La calibration et la passation](#2-la-calibration-et-la-passation)
3. [Diagnostic : une dérive verticale qui revient à chaque passation](#3-diagnostic--une-dérive-verticale-qui-revient-à-chaque-passation)
4. [Les autres défauts](#4-les-autres-défauts)
5. [Améliorations proposées](#5-améliorations-proposées)
6. [Prochaines passations](#6-prochaines-passations)
7. [Annexe : chiffres](#7-annexe--chiffres)

---

## 1. En bref

- **La calibration est bonne au moment où elle se termine.** L'erreur validée est de 1,0° × 1,4° et la première fixation, au centre, n'est qu'à 58 px de la cible.
- **Le regard dérive ensuite vers le haut.** Le décalage vertical au centre passe de −32 px à −372 px puis à −570 px en 30 s (environ 5,6°), puis se stabilise vers −600 px. L'exactitude moyenne tombe à 290 px (2,9°).
- **Ce n'est pas un accident.** Les 4 passations v2 du 14 et du 16 décembre dérivent toutes vers le haut, de 140 à 640 px/min pendant les fixations, alors que la tête reste immobile.
- **La posture et la distance ne l'expliquent pas.** La dérive se produit aussi quand le pitch ne bouge pas (14/12, 18h42 : +0,4°), et la distance varie de moins de 0,2 cm.
- **Hypothèse principale : les paupières.** La v2 donne au modèle, sous le nom `bv`, une mesure qui dépend de la position des paupières (`fl`, l'iris par rapport au milieu des paupières). Si les paupières se relâchent après l'effort de la calibration, cette mesure dérive, et le sens de la dérive attendue (curseur vers le haut) est celui observé. Elle n'est pas encore démontrée, parce que le banc n'enregistre pas l'ouverture des yeux.
- **Ce qui va bien :**
  - aucune mauvaise case sur 20 clics ;
  - compensation des mouvements de tête excellente (18 px/° en lacet, 5 px/° en tangage) ;
  - latence de 95 ms ;
  - 1,1 % de perte ;
  - presque plus d'images aberrantes avant les clignements (2 contre 11 le 9/12).
- **Ce qui ne va pas : les omissions (8 clics sur 20).** Sept des huit sont sur la rangée du bas ou la bande droite : le curseur, trop haut, n'atteint pas ces cases.
- **Priorités :**
  1. enregistrer au banc ce qu'il faut pour trancher (ouverture des yeux, `fl`, vraie `bv`, calibration) ;
  2. corriger l'entrée `bv` ;
  3. détecter la dérive en fin de calibration ;
  4. rendre la recalibration au clic plus rapide au début de l'usage.

---

## 2. La calibration et la passation

### 2.1 La calibration

Ligne de calibration enregistrée dans `session.json` :

| Mesure | Valeur |
| --- | --- |
| Erreur validée (LOPO) | x 106 px · y 140 px (1,0° · 1,4°) |
| Erreur d'entraînement | x 76 px · y 101 px |
| Erreur « tête en mouvement » | x 179 px · y 217 px (1,8° · 2,1°) |
| Phase 1, tête fixe (écarts-types) | yaw 0,1° · pitch 0,2° · distance 0,1 cm |
| Phase 2, tête en mouvement (écarts-types) | yaw 5,4° · pitch 3,9° · distance **0,3 cm** |
| Verdict | « ATTENTION : la tête n'a pas assez bougé sur les derniers points (avant-arrière) » |
| Distance pendant la calibration | 44,5 cm |

La phase 1 a été bien faite (tête immobile), et la phase 2 l'a été en rotation, mais pas en distance. Le contrôle `defauts_mouvement` l'a signalé correctement. Ce défaut n'explique pas les erreurs de cette passation, puisque la distance n'a pas bougé non plus pendant les mesures (44,0 à 44,5 cm) : le paramètre `P_KF`, mal déterminé, n'a pas eu d'occasion de se tromper.

**À noter :** la calibration faite par le banc n'est pas sauvegardée. Le fichier `calibration/calibration_v2.npz` présent sur la machine date du 14/12 à 18h23. Il correspond à la passation `2026-12-14_18h24_v2`, dont la calibration avait une erreur verticale de 539 px. Ses paramètres ne disent donc rien de la calibration du 16/12 (voir l'amélioration A1).

### 2.2 La passation

Écran 3840 × 2160 px, 29,4 cm (EDID), distance estimée à 44 cm, soit environ 101 px par degré. Grille 2x2, zone morte 30 × 40 %, durée de clic 2 s, tolérance de sortie 0,2 s. Pose moyenne de la tête : yaw −2,5°, pitch −23° (caméra plus haute que d'habitude par rapport au visage).

| Critère | Valeur | Verdict du banc |
| --- | --- | --- |
| Exactitude | 290 px · 2,9° (IC95 217–364), x 103 px, y **254 px** | moyen |
| Stabilité en fixation | 108 px · 1,1° (médiane par cible : x 36 px, y **88 px**) | moyen |
| Latence | 57 ms (prise de vue → affichage) + 38 ms (filtre) = 95 ms | excellent |
| Tête | yaw 18 px/°, pitch 5 px/° | excellent |
| Perte de données | 1,1 %, 28 mesures/s | excellent |
| Mauvaises cases | 0/20 | excellent |
| Omissions | **8/20** | insuffisant |
| Grille 2x2 | 89,9 % des mesures dans la bonne case | moyen |
| Verdict global | « Confiance faible » ; grille recommandée 1x2 | |

---

## 3. Diagnostic : une dérive verticale qui revient à chaque passation

### 3.1 Ce qu'on observe

Biais au centre de l'écran (passages à t = 0, 15 et 30 s pendant les fixations) :

| Passation | t = 0 s | t = 15 s | t = 30 s | Dérive (fixations) |
| --- | --- | --- | --- | --- |
| 14/12 18h24 | (−164, −44) | (−214, −15) | (+37, −45) | −142 px/min en y |
| 14/12 18h37 | (−209, −77) | (−358, −300) | (−401, −319) | −441 px/min en y |
| 14/12 18h42 | (+42, −119) | (−32, −109) | (−121, −228) | −636 px/min en y |
| **16/12 10h42** | **(+49, −32)** | **(−177, −372)** | **(−99, −570)** | −1100 px/min en y sur les 30 premières secondes |

En y, un biais négatif veut dire que le curseur est **au-dessus** de la cible. La dérive va toujours dans le même sens.

Sur la passation du 16/12, le biais vertical des 15 fixations dépend du temps (corrélation −0,83, environ −19 px/s). L'erreur se stabilise ensuite : la recalibration au clic rejouée sur la phase de sélection (t = 50 à 114 s) finit avec une correction de +632 px en y, à peu près le biais atteint à t = 30 s. Elle ressemble donc à une mise en place d'environ 30 à 60 s après la calibration, plutôt qu'à une dérive continue.

La décomposition du banc le confirme : retirer un décalage constant n'aide qu'à moitié (290 → 218 px), parce que le décalage change pendant la mesure. C'est aussi pour cela que la variante « recentrage au début » du rejeu ne fait pas mieux (11/20 clics) que sans correction (12/20).

### 3.2 Les causes écartées

| Hypothèse | Verdict | Raison |
| --- | --- | --- |
| Changement de posture (pitch) | **écartée comme cause principale** | Le 16/12, le pitch passe de −25,0° à −21,1° pendant les fixations, ce qui est corrélé à la dérive. Mais le 14/12 à 18h42, le pitch ne bouge que de +0,4° et la dérive est encore plus forte (−636 px/min). Et la phase « tête » du 16/12 montre que la v2 compense bien le tangage (5 px/°). |
| Distance / `P_KF` mal déterminé | **écartée** | Distance stable à ±0,2 cm sur toute la passation. |
| Clignements | **écartée** | 7 coupures et 6 pics seulement, aucune fixation douteuse ; la dérive est lente et monotone, pas faite de sauts. |
| Calibration ratée | **écartée** | Erreur validée de 1,4° en y, et 58 px seulement sur la première fixation. |

### 3.3 Hypothèse principale : le terme « `bv` » dépend des paupières

`extract_features` renvoie les features dans l'ordre `[fx, fy, fl, bv, ap, …]` ([utils.py:339](../src/eyetracker/utils.py#L339)) : `fl` (index 2) est la position verticale de l'iris **par rapport au milieu des paupières**, `bv` (index 3) est le score des blendshapes `eyeLookDown − eyeLookUp`. La v2 lit `feats[2]` en croyant lire `bv` ([utils_v2.py:682](../src/eyetracker/utils_v2.py#L682), [utils_v2.py:689-690](../src/eyetracker/utils_v2.py#L689-L690)), et l'utilise comme septième terme de la correction des angles (`_basis`, [utils_v2.py:250](../src/eyetracker/utils_v2.py#L250)). La limite était déjà signalée au § 14 de [FONCTIONNEMENT.md](FONCTIONNEMENT.md#14-points-dattention-et-limites-connues), mais jugée sans conséquence, puisque la calibration et la prédiction font la même erreur.

Elle a pourtant une conséquence, si les paupières ne sont pas dans le même état pendant la calibration et pendant l'usage :

1. Pendant la calibration, l'utilisateur se concentre sur de petites cibles et ouvre souvent davantage les yeux.
2. Ensuite, il se relâche : la paupière supérieure descend. Le milieu des paupières descend alors, alors que l'iris ne bouge pas, et `fl` indique un iris « plus haut » dans l'œil.
3. Le modèle, qui a appris un coefficient sur ce terme (a priori σ = 0,4 en vertical, [utils_v2.py:261](../src/eyetracker/utils_v2.py#L261)), envoie le curseur **vers le haut**. C'est le sens observé dans les quatre passations.
4. La paupière trouve une position de repos en quelques dizaines de secondes, ce qui colle avec la mise en place de 30 à 60 s.

Deux observations vont dans le même sens :
- **L'erreur et le bruit sont surtout verticaux :** exactitude y 254 px contre x 103 px, écart-type en fixation y 88 px contre x 36 px. Le terme `fl` ne joue que sur la verticale, et une paupière bouge sans cesse un peu.
- **Les poursuites ont un gain normal** (1,00 en lente), avec une erreur de 560 px. C'est un décalage, pas un problème de gain des angles.

**Ce qui manque pour conclure :** `mesures.csv` ne contient ni l'ouverture des yeux (`ap`), ni `fl`, ni la vraie `bv`. On ne peut donc pas vérifier directement que `fl` dérive avec le biais. C'est la première chose à ajouter (A1).

### 3.4 Autres hypothèses à garder ouvertes

- **Exposition automatique de la webcam :** si l'image s'assombrit ou s'éclaircit après la calibration, les landmarks de l'iris peuvent glisser. La luminosité est calculée à chaque image (`utils.luminosite`) mais pas enregistrée.
- **Lissage interne de MediaPipe** (mode `VIDEO`) : il pourrait faire glisser lentement les landmarks de l'iris. Le temps de montée du regard **brut** sur un saut de cible (0,46 s de 10 à 90 %, pour une saccade qui dure moins de 0,1 s) montre que le signal est déjà lissé avant notre filtre.

Les deux se départagent avec les mêmes enregistrements que l'hypothèse des paupières (A1, § 6).

---

## 4. Les autres défauts

### 4.1 Les omissions sont en bas de l'écran

| Zone visée | Omissions |
| --- | --- |
| Case 2 (bas gauche) | 3 |
| Case 3 (bas droite) | 3 |
| Bande droite | 1 |
| Case 1 (haut droite) | 1 |

Le curseur étant trop haut de 200 à 600 px, un regard posé sur une case du bas tombe souvent dans la zone morte centrale (40 % de la hauteur) ou dans la marge entre les rangées. Le chrono repart alors de zéro. Aucune action non voulue n'a été déclenchée : la marge de la grille protège bien, mais au prix de clics qui n'aboutissent pas.

La recalibration au clic rejouée hors ligne fait passer les clics réussis de 12/20 à 15/18, sans aucune mauvaise case. Elle corrige donc bien une grande partie de la dérive, mais seulement après plusieurs clics réussis, et elle ne peut rien sur les cases du bas tant qu'aucune n'a été atteinte.

### 4.2 La calibration n'avertit pas de ce qui compte

L'erreur affichée en fin de calibration (1,0° × 1,4°) était l'une des meilleures jamais mesurées, et l'usage donne 2,9°. C'est la même leçon que le 9/12 : la validation croisée sur les points de calibration ne voit pas ce qui se passe **après** la calibration. L'avertissement « avant-arrière », lui, était juste, mais sans effet sur cette passation.

---

## 5. Améliorations proposées

Classées par priorité. Pour chacune : ce qu'il faut changer, l'effort, et comment vérifier.

### A1. Enregistrer de quoi trancher (prérequis, effort faible)

**Quoi :**
- Ajouter à `mesures.csv` (banc, [banc/app.py](../src/eyetracker/banc/app.py)) :
  - `ap` (ouverture moyenne des yeux), `fl`, la vraie `bv` (`feats[3]`) ;
  - les scores de paupières (`tracker.paupieres`) et la luminosité ;
  - pour la v2, les angles œil/tête θ et φ avant correction.
- Enregistrer dans le dossier de la passation :
  - la calibration (`calibration.npz`, avec `ecrire_calibration`) ;
  - les échantillons bruts de la calibration : landmarks rigides et de l'œil, cible, groupe, compressés (`np.savez_compressed`) ;
  - la pose et l'ouverture des yeux moyennes pendant la calibration, dans `session.json`.

**Pourquoi :** sans ces données, on ne peut ni vérifier l'hypothèse des paupières, ni tester une correction **hors ligne** en réajustant le modèle sur les mêmes échantillons. Chaque idée coûterait sinon une nouvelle passation.

**Vérification :**
- tests du banc : colonnes présentes, fichier relu par `lire_calibration` ;
- sur la prochaine passation, corrélation entre le biais vertical et `ap` ou `fl`, fixation par fixation.

### A2. Corriger l'entrée « `bv` » (effort faible, à valider par A1)

**Quoi :** remplacer `feats[2]` par `feats[3]` (vraie `bv`, blendshapes) dans [utils_v2.py](../src/eyetracker/utils_v2.py) (lignes 682, 689 et 690), ou retirer le terme si A1 montre que la vraie `bv` dérive aussi. Si l'on garde une information de paupière, la diviser par l'ouverture `ap`, pour qu'elle ne change pas quand l'œil s'ouvre ou se ferme sans bouger.

**Conséquence :** les calibrations sauvegardées deviennent invalides. Augmenter `CALIBRATION_FORMAT` ([utils.py:102](../src/eyetracker/utils.py#L102)) : `lire_calibration` les ignorera avec « Calibration d'une autre version : ignorée », sans planter.

**Vérification :**
1. hors ligne, avec les échantillons de A1 : réajuster avec les deux variantes et comparer l'erreur LOPO, puis l'erreur sur les fixations de la passation ;
2. au banc : la pente de dérive verticale (`derive.fixations_seules.pente`) doit passer sous 100 px/min sur deux passations ;
3. mettre à jour le § 14 de FONCTIONNEMENT.md, qui décrit ce comportement comme voulu.

### A3. Détecter la dérive à la fin de la calibration (effort faible)

**Quoi :** ajouter une dernière étape à `Calibration3D`, environ 15 s après la phase 2 : 2 ou 3 cibles de contrôle (le centre et deux cibles du bas), affichées sans réajuster le modèle. Si le biais moyen dépasse un seuil (par exemple 1,5°), mettre `calibration_a_refaire` à vrai avec un message clair (« le regard s'est décalé depuis la calibration »).

**Pourquoi :** c'est le seul contrôle qui voit ce qui s'est passé au banc. La validation croisée ne le voit pas (§ 4.2).

**Vérification :**
- test unitaire avec un tracker simulé qui dérive (`banc/simulation.py` sait déjà simuler des défauts connus : y ajouter une dérive lente) ;
- au banc, comparer le biais de contrôle au biais des fixations.

### A4. Rendre la recalibration au clic plus rapide au début (effort moyen)

**Quoi :** la recalibration au clic corrige déjà la dérive (12 → 15 clics réussis au rejeu), mais lentement. Plusieurs pistes, à tester par rejeu :
- **Une phase de mise en place :** pendant la première minute, ou les 5 premiers clics, donner plus de poids aux clics et un oubli plus rapide à l'offset de φ (paramètre 13), puis revenir aux valeurs normales.
- **La mesure réelle de la recalibration au banc :** le rejeu de [banc/analyse.py](../src/eyetracker/banc/analyse.py) (`_rejouer`) l'approxime par un simple décalage. Appeler le vrai `add_calibration_point` pendant la phase de sélection (option du banc) mesurerait l'effet réel de l'ajustement des 4 paramètres.
- **Pour la v1 :** la même dérive verticale est probable, puisque la v1 utilise aussi `fl` (§ 5.1 de FONCTIONNEMENT.md). A2 et A4 la concernent aussi.

**Vérification :** au rejeu, viser 18/20 clics réussis et 0 mauvaise case sur la passation du 16/12. Puis confirmer en direct.

### A5. Filtrer plus le vertical que l'horizontal (effort faible)

**Quoi :** l'écart-type en fixation est 2 à 3 fois plus grand en y qu'en x, alors que l'image vibre peu (27 px d'une image à l'autre). Le bruit est donc lent. Régler la coupure du filtre One Euro séparément sur chaque axe : un nouveau réglage `filtre_stabilite_vertical`, dans `config.py`, `REGLAGES`, `config.yaml` et FONCTIONNEMENT.md.

**À faire après A2 :** si le bruit vertical vient du terme de paupière, A2 le réduira déjà.

**Vérification :** `fixation.sd_xy` au banc, et le retard en poursuite, qui ne doit pas augmenter de plus de 30 ms.

### A6. Adapter la disposition tant que la dérive n'est pas corrigée (effort faible)

**Quoi :**
- réduire la hauteur de la zone morte (40 % aujourd'hui), qui absorbe les regards vers les cases du bas quand le curseur est trop haut ;
- ou, plus simple, rendre le rejeu du banc capable d'essayer une autre disposition (zone morte, grille) sur les mêmes données, pour choisir sur des mesures et non au jugé.

**Vérification :** taux d'omission au rejeu, en contrôlant que le taux de mauvaises cases reste à 0.

### A7. Mieux guider la phase « tête en mouvement » (effort faible)

**Quoi :** 3 des 4 passations récentes ont l'avertissement « la tête n'a pas assez bougé (avant-arrière) ». La consigne écrite ne suffit pas. Réutiliser pendant la phase 2 de la calibration le repère « nez » guidé du banc (phase « tête »), avec un mouvement d'avant en arrière explicite. Peu urgent pour la dérive, mais nécessaire dès que l'utilisateur change de distance en usage.

---

## 6. Prochaines passations

Après A1 (et avant A2, pour mesurer la situation de départ) :

1. **Mesurer la courbe de dérive :** une passation `--etapes fixation`, répétée trois fois à la suite sans recalibrer, soit environ 2 minutes de fixations. On obtient le biais en fonction du temps, l'ouverture des yeux et la luminosité. Si `ap` ou `fl` suit le biais, l'hypothèse des paupières est confirmée.
2. **Fixer l'exposition** (`avance.exposition_camera`) sur une passation, pour écarter ou confirmer l'hypothèse de l'exposition automatique.
3. **Après A2 :** refaire deux passations complètes v2, en suivant le protocole de la phase 2 (avancer et reculer la tête), avec `--distance-cm` mesuré, et comparer les pentes de dérive.

Critères de réussite pour la v2 corrigée, sur deux passations :

| Critère | Aujourd'hui (16/12) | Objectif |
| --- | --- | --- |
| Dérive verticale (fixations) | −1100 px/min | < 100 px/min |
| Exactitude moyenne | 290 px · 2,9° | < 150 px · 1,5° |
| Exactitude y / x | 254 / 103 px | rapport < 1,5 |
| Omissions (sans recalibration) | 8/20 | ≤ 2/20 |
| Mauvaises cases | 0/20 | 0/20 |

---

## 7. Annexe : chiffres

### 7.1 Fixations de la passation du 16/12

Biais (x, y) en px, et pose moyenne de la tête sur la fin de chaque fixation :

| # | t (s) | Cible | Biais | Yaw | Pitch | Distance (cm) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0,5 | (0,50 ; 0,50) | (+49, −32) | −1,8 | −25,6 | 44,5 |
| 1 | 2,6 | (0,88 ; 0,88) | (+4, +150) | −1,8 | −24,4 | 44,3 |
| 2 | 4,8 | (0,69 ; 0,69) | (−93, +185) | −2,0 | −24,5 | 44,4 |
| 3 | 7,1 | (0,12 ; 0,12) | (+1, −118) | −2,6 | −23,1 | 44,2 |
| 4 | 9,1 | (0,31 ; 0,31) | (−128, −38) | −2,5 | −23,6 | 44,3 |
| 5 | 11,2 | (0,12 ; 0,88) | (−21, −249) | −2,6 | −23,3 | 44,2 |
| 6 | 13,4 | (0,88 ; 0,50) | (−115, −255) | −2,3 | −23,1 | 44,0 |
| 7 | 15,4 | (0,50 ; 0,50) | (−177, −372) | −2,4 | −22,4 | 44,1 |
| 8 | 17,6 | (0,12 ; 0,50) | (−216, −279) | −2,9 | −22,3 | 44,0 |
| 9 | 19,7 | (0,31 ; 0,69) | (−267, −166) | −2,7 | −22,8 | 44,2 |
| 10 | 21,7 | (0,50 ; 0,88) | (−204, −192) | −2,6 | −22,3 | 43,9 |
| 11 | 23,9 | (0,88 ; 0,12) | (−55, −419) | −2,5 | −21,6 | 44,3 |
| 12 | 26,1 | (0,69 ; 0,31) | (−94, −508) | −2,8 | −20,9 | 44,1 |
| 13 | 28,4 | (0,50 ; 0,12) | (+26, −277) | −2,8 | −20,9 | 44,2 |
| 14 | 30,5 | (0,50 ; 0,50) | (−99, −570) | −2,9 | −21,5 | 44,2 |

Corrélations du biais vertical, sur les 15 fixations : temps −0,83 ; pitch −0,83 (le temps et le pitch sont confondus dans cette passation, voir § 3.2) ; distance +0,47 ; position verticale de la cible +0,38.

### 7.2 Passations v2 comparées

| Passation | Exactitude (x / y) | Biais global | Écart-type médian x / y | Clics réussis / mauvaise case / omission | Rejeu avec recalibration | Tête yaw / pitch (px/°) |
| --- | --- | --- | --- | --- | --- | --- |
| 09/12 13h14 | 132 px (72 / 88) | (+43, +5) | — | 8 / 0 / 2 sur 10 | — | 215 / 46 |
| 09/12 13h18 | 260 px (78 / 236) | (−37, +236) | — | 10 / 0 / 0 sur 10 | — | 18 / 27 |
| 14/12 18h24 | 342 px (132 / 282) | (−51, −77) | 31 / 21 | 12 / 4 / 4 sur 20 | 11 | 11 / 52 |
| 14/12 18h37 | 571 px (364 / 390) | (−212, −367) | 84 / 95 | — | — | — |
| 14/12 18h42 | 362 px (102 / 316) | (+43, +209) | 30 / 47 | 16 / 0 / 4 sur 20 | 17 | — |
| **16/12 10h42** | **290 px (103 / 254)** | **(−93, −209)** | **36 / 88** | **12 / 0 / 8 sur 20** | **15 sur 18** | **18 / 5** |

Dans toutes les passations sauf la première, l'erreur verticale est 2 à 3 fois plus grande que l'erreur horizontale.
