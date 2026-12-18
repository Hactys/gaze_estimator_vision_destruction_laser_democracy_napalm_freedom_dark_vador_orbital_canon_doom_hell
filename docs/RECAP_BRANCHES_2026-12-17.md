# Récapitulatif des branches — 17 décembre 2026

Point sur les branches de travail du tracker : ce que chacune a fait, et ce qui reste à faire. Le détail
de chaque branche est dans son `docs/BUT_BRANCHE.md` et dans son compte rendu.

## Vue d'ensemble

| Branche | Part de | But | État | Publiée |
| --- | --- | --- | --- | --- |
| `master` | — | socle stable (+ vidéo du banc) | 3 commits locaux | non (3 commits à pousser) |
| `v2.a` (ex-`v2.1`) | `master` | corrections A1 à A7 de la dérive v2 | terminée | oui |
| `v2.b` | `v2.a` | qualité du signal : iris par ellipse, `ap`, fixation, caméra | terminée | oui |
| `v2.c-cnn` | `v2.b` | autres sources de signal vertical (CNN…) | outils prêts, question ouverte | non (7 commits) |
| `v2.d-enhanced-calib` | `v2.b` | calibration riche en moins de 60 s | faite, à mesurer | non (5 commits) |
| `v2.e-vertical-drift` | `v2.b` | contrer la dérive verticale | cause trouvée, corrections faites, à mesurer | non (3 commits) |
| `v2.f-gaze-model` | `v2.b` | modèles de regard préentraînés | arbitrage fait sur images fixes, à mesurer | non (7 commits) |

**Rien n'a encore été mesuré avec une vraie caméra** sur `v2.c` à `v2.f` ni sur la vidéo du banc. Tout repose
sur la simulation, des données synthétiques et **une seule passation réelle exploitable**
(`2026-12-16_20h11_v2`).

## Point de départ (v2.b, passations du 16/12)

- Exactitude de 290 à 533 px (2,9° et plus). L'erreur verticale est 2 à 3 fois plus grande que l'horizontale.
- Le regard dérive verticalement après la calibration.
- 2 à 8 omissions sur 20, et 2 mauvaises cases sur 20 dans deux passations.
- La recalibration au clic rattrape une partie de l'erreur.

## `master` : vidéo du banc

**Fait**
- `eyetracker-banc` enregistre la vidéo brute de la caméra (`camera.avi` et ses horodatages), sans ralentir
  le tracker.
- Format par défaut : MJPG qualité 95, environ 200 Mo/min. Il déplace l'iris de moins de 0,6 px, moins que le
  bruit du capteur. `--video sans-perte` enregistre en HuffYUV, et `--sans-video` coupe l'enregistrement.
- `CameraVideo` relit une vidéo comme une caméra.

**Reste à faire**
- Vérifier avec la vraie caméra : nombre d'images perdues, latence avec et sans vidéo, image non retournée.
- Construire le **banc de rejeu complet** : faire tourner un tracker sur la vidéo avec les horodatages
  d'origine et produire un `mesures.csv`. C'est ce qui permettra de comparer toutes les branches sur les mêmes
  images.
- Pousser, puis fusionner `master` dans les branches v2.x.

## `v2.c-cnn` : autres sources de signal vertical

**Fait**
- Analyse hors ligne des signaux déjà enregistrés : **aucun ne bat la mesure géométrique de φ**.
  - Ajouter `bv`, `ap` ou les paupières n'aide pas.
  - Le tangage de la tête est trompeur : il suit la cible pendant la calibration.
- `--enregistrer-yeux` enregistre des vignettes 36×60 des deux yeux pendant la passation.
- Méthodes d'apparence prêtes, en numpy et sans nouvelle dépendance : pixels, profils, ridge, ACP, petit CNN.
  Coût de 0,2 à 0,7 ms par image.
- Validé sur yeux synthétiques seulement.

**Reste à faire**
- Deux passations avec `--enregistrer-yeux`, puis `eyetracker.banc.yeux`.
- Règle de décision : on intègre si l'erreur verticale baisse d'au moins 30 % sur les deux passations ; sinon,
  on documente le résultat négatif.

## `v2.d-enhanced-calib` : calibration riche

**Fait**
- Nouveau protocole `avance.calibration_protocole: riche`, désormais le défaut, en environ 48 s :
  - 5 cibles fixes ;
  - 14,5 s de poursuite en « 8 couché » ;
  - tête guidée par un cercle « nez » ;
  - 4 cibles de contrôle.
- L'ancien protocole reste disponible avec `grille`.
- En simulation, par rapport à l'ancien :
  - plus court (48 s contre 80 s) ;
  - erreur annoncée plus fiable (écart avec l'usage de 0,20° contre 0,36°) ;
  - plus d'avertissement « la tête n'a pas assez bougé » ;
  - **mais pas plus précis** (0,77° contre 0,69°).

**Reste à faire**
- Quatre passations en alternant riche, grille, riche, grille, puis `--comparer`.
- Surveiller `P_KF` : sans mouvement avant-arrière, le facteur de distance est mal déterminé.

## `v2.e-vertical-drift` : dérive verticale

**Fait**
- **Les paupières** expliquent la dérive des passations anciennes, déjà corrigée par la vraie `bv`. Le terme
  `ap` appris sans cibles à plisser dérive (−534 px/min) : il est désactivé dans ce cas.
- **Nouvelle cause : l'échelle du modèle est 2 à 4 fois trop grande.** Une tête qui descend de 1 cm déplace
  le curseur d'environ 500 px.
  - Correction : réglage `avance.ancrage_echelle` (0,2 par défaut), qui ancre l'échelle sur la taille physique
    de l'écran lue dans l'EDID.
- `--rejouer-modele` réajuste le modèle sur la calibration enregistrée et refait l'analyse.
- Au rejeu de 20h11 :
  - dérive de +254 à +76 px/min ;
  - mauvaises cases de 2 à 0 ;
  - omissions de 2 à 1 ;
  - mais l'exactitude ne s'améliore pas (349 px) : il reste un décalage constant d'environ 300 px.

**Reste à faire**
- Deux passations par défaut, puis `--rejouer-modele` sur chacune.
- Une passation témoin avec `ancrage_echelle: 0`.
- Un test de posture, en s'affaissant volontairement de 1 à 2 cm.
- Une passation à exposition fixe.

## `v2.f-gaze-model` : modèles de regard préentraînés

**Fait**
- Module `regard/` : 8 modèles intégrés (ETH-XGaze, GazeTR, L2CS, MobileGaze…). Ils tournent avec onnxruntime
  et utilisent la pose de tête de la v2.
- Tracker sélectionnable avec `--modele NOM[:hybride]`, dans `eyetracker` et dans `eyetracker-banc`.
- Les poids sont convertis sans exécuter de code tiers, et stockés hors git :
  - `models/regard/` (674 Mo) ;
  - venv séparé `projet_vision-worktrees/venv-gaze` (1,8 Go, torch).
- Arbitrage sur MPIIFaceGaze : 1 796 images de 15 personnes, calibration sur 9 images.

| | Erreur H | Erreur V | Calcul par image (PC) |
| --- | --- | --- | --- |
| v2 (iris) | 4,3° | 5,6° | — |
| **ETH-XGaze ResNet-18** | **3,2°** | **3,3°** | 20 ms |
| GazeTR | 3,1° | 4,1° | 18 ms |
| L2CS ResNet-50 | 4,7° | 4,0° | 156 ms |

- **ETH-XGaze ResNet-18** est meilleur que la v2 en vertical pour 15 personnes sur 15, avec des poids de 45 Mo.
  Le mode hybride fait moins bien que le modèle seul.

**Limites**
- Ce sont des images fixes, sans durée : la dérive n'est pas mesurée.
- Ces données défavorisent la v2, qui est faite pour une vidéo.
- Le Raspberry Pi 5 n'est pas mesuré : l'estimation donne 80 à 180 ms par image, ce qui demanderait de lancer
  le réseau une image sur deux ou de le quantifier.
- Licences : aucun poids n'est utilisable commercialement, ce qui est acceptable pour le projet ISAE.

**Reste à faire**
- Deux passations `--modele eth-xgaze-r18 --recal-direct`, en alternant avec deux passations `--v2`, puis
  `--comparer`. Le critère clé est la dérive verticale en px/min.
- Mesurer le débit réel sur le Pi 5.
- Détail : `docs/arbitrage_modeles_regard_2026-12-17.md` sur la branche.

## Ce qui reste à faire, dans l'ordre

1. **Pousser `master`** (vidéo), après un essai avec la caméra.
2. **Une série de passations réelles** qui sert plusieurs branches à la fois, toujours avec la vidéo :
   - deux passations v2.e par défaut, puis `--rejouer-modele` ;
   - deux passations v2.c avec `--enregistrer-yeux` ;
   - quatre passations v2.d en alternant les protocoles riche et grille ;
   - quatre passations v2.f en alternant `--v2` et `--modele eth-xgaze-r18`. C'est la piste qui promet le plus
     gros gain en vertical.
3. **Banc de rejeu vidéo** sur `master`, pour comparer ensuite toutes les variantes sur les mêmes images.
4. **Choisir l'ordre de fusion.** `v2.c`, `v2.d` et `v2.e` modifient toutes `utils_v2.py`
   (`Calibration3D.fit`, `GazeTracker`) : il faudra résoudre les conflits à la main. Logiquement, `v2.e` vient
   d'abord (correction de fond, peu intrusive), puis `v2.d`, puis `v2.c` ou `v2.f` selon les mesures.
5. **Le plancher de précision reste la calibration** : environ 300 px d'erreur verticale validée. Aucune
   branche ne l'a encore abaissé en conditions réelles.

## Points de vigilance

- Toutes les conclusions reposent sur une passation réelle ou sur la simulation. Il faut **au moins deux
  passations par variante**, car l'écart entre deux passations du même jour (290 à 533 px) est plus grand que
  la plupart des effets attendus.
- Le test `test_iris_ellipse::test_affiner_iris_assez_rapide_pour_le_temps_reel` échoue quand la machine est
  très chargée : il dépend du temps de calcul. Deux commits (v2.c `e97b0ad`, v2.f `c258cee`) ont été faits
  pendant qu'il échouait. Le reste de la suite passait.
- Les agents tournent maintenant sous plafond de mémoire. Les arrêts du 17/12 venaient d'une saturation de la
  mémoire (systemd-oomd a tué VS Code).
- Worktrees de travail : `/home/hactys/Documents/ISAE/projet_vision-worktrees/` (un par branche, plus
  `master`).
