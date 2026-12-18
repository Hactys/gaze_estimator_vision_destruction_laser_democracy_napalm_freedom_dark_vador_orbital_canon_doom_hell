# Récapitulatif des branches — 17 décembre 2026 (mis à jour le 18/12)

Point sur les branches de travail du tracker : ce que chacune a fait, ce qui reste à faire, et **le plan de test
avec la caméra** (§ « Plan de test »). Le détail de chaque branche est dans son `docs/BUT_BRANCHE.md` et dans
son compte rendu.

## Vue d'ensemble

Toutes les branches sont publiées sur GitHub et contiennent le banc de rejeu vidéo (`banc-rejeu-video`).

| Branche | Part de | But | État |
| --- | --- | --- | --- |
| `master` | — | socle stable, vidéo du banc, rejeu vidéo | à jour |
| `banc-rejeu-video` | `master` | rejouer un tracker sur une vidéo enregistrée | terminée, fusionnée partout |
| `v2.a` (ex-`v2.1`) | `master` | corrections A1 à A7 de la dérive v2 | terminée |
| `v2.b` | `v2.a` | qualité du signal : iris par ellipse, `ap`, fixation, caméra | terminée |
| `v2.c-cnn` | `v2.b` | autres sources de signal vertical (CNN…) | outils prêts, question ouverte |
| `v2.d-enhanced-calib` | `v2.b` | calibration riche en moins de 60 s | faite, à mesurer |
| `v2.e-vertical-drift` | `v2.b` | contrer la dérive verticale | cause trouvée, corrections faites, à mesurer |
| `v2.f-gaze-model` | `v2.b` | modèles de regard préentraînés | arbitrage fait sur images fixes, à mesurer |
| `v2.f.2-fusion-v2-modele` | `v2.f` | fusion v2 + modèle de regard | faite, rejouable, à mesurer |
| `v2.g-filtre-temporel` | `v2.b` | filtre distinguant fixations et saccades | fait : le filtre n'est pas le goulot |
| `retour-confiance` | `v2.b` | halo d'incertitude, messages, recentrage proposé | fait, à essayer |
| `loupe-regard` | `master` | loupe du regard, archivage des calibrations, `--no-calib` | à essayer |

**Rien n'a encore été mesuré avec une vraie caméra** depuis le 16/12. Tout repose sur la simulation, des
données synthétiques, MPIIFaceGaze (images fixes) et **une seule passation réelle exploitable**
(`2026-12-16_20h11_v2`).

## Point de départ (v2.b, passations du 16/12)

- Exactitude de 290 à 533 px (2,9° et plus). L'erreur verticale est 2 à 3 fois plus grande que l'horizontale.
- Le regard dérive verticalement après la calibration.
- 2 à 8 omissions sur 20, et 2 mauvaises cases sur 20 dans deux passations.
- La recalibration au clic rattrape une partie de l'erreur.

## `master` et `banc-rejeu-video` : vidéo et rejeu

**Fait**
- `eyetracker-banc` enregistre la vidéo brute de la caméra (`camera.avi` et ses horodatages), sans ralentir
  le tracker.
  - Format par défaut : MJPG qualité 95, environ 200 Mo/min. Il déplace l'iris de moins de 0,6 px.
  - `--video sans-perte` enregistre en HuffYUV, et `--sans-video` coupe l'enregistrement.
- Pendant une passation avec vidéo, le banc enregistre aussi la **chronologie** : `chronologie.csv` (cible
  affichée à chaque image), `commandes.json` et une copie de la configuration.
- `eyetracker-banc --rejouer DOSSIER [--v1|--v2] [--nom N] [config]` rejoue un tracker sur la vidéo, avec les
  horodatages et les cibles d'origine. Il écrit `DOSSIER/rejeu_<tracker>_<branche>/`, lisible par `--analyser`
  et `--comparer`.
  - Fidélité en rejouant le même tracker : 0,0004 px en vidéo sans perte, 0,3 px en médiane en MJPG, mesurée
    sur une passation synthétique.
- Sur `v2.f.2`, le rejeu sait aussi rejouer `--modele NOM[:fusion|:hybride]`, et faire un rejeu croisé
  (par exemple une vidéo v2 rejouée par la fusion).

**Reste à faire**
- Vérifier sur une vraie passation : images perdues, latence avec et sans vidéo, rejeu fidèle avec MediaPipe
  (voir T1).
- Reporter sur `banc-rejeu-video` les améliorations génériques du rejeu faites sur `v2.f.2` : colonne
  `cal_type`, `imposer_cibles(types)`, relecture du tracker d'origine. Il faut protéger l'import de
  `ErreurModele`, qui n'existe pas hors de v2.f.
- Une passation `--no-calib` (`loupe-regard`) ne se rejoue pas correctement : le rejeu ignore le rechargement
  de la calibration.

## `v2.c-cnn` : autres sources de signal vertical

**Fait**
- Analyse hors ligne des signaux déjà enregistrés : **aucun ne bat la mesure géométrique de φ**.
  - Ajouter `bv`, `ap` ou les paupières n'aide pas.
  - Le tangage de la tête est trompeur : il suit la cible pendant la calibration.
- `--enregistrer-yeux` enregistre des vignettes 36×60 des deux yeux pendant la passation.
- Méthodes d'apparence prêtes, en numpy et sans nouvelle dépendance : pixels, profils, ridge, ACP, petit CNN.
  Coût de 0,2 à 0,7 ms par image.
- Validé sur yeux synthétiques seulement.

**Reste à faire** : T2 et T5.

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

**Reste à faire** : T3. Surveiller `P_KF` : sans mouvement avant-arrière, le facteur de distance est mal
déterminé.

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

**Reste à faire** : T4 (rejeu), T6 (posture et exposition).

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
- Le Raspberry Pi 5 n'est pas mesuré : l'estimation donne 80 à 180 ms par image.
- Licences : aucun poids n'est utilisable commercialement, ce qui est acceptable pour le projet ISAE.

**Reste à faire** : T5, T8.

## `v2.f.2-fusion-v2-modele` : fusion v2 + modèle

**Fait**
- `--modele eth-xgaze-r18:fusion` : chaque source a sa calibration courte. La calibration apprend aussi la
  fiabilité de chaque source, axe par axe, et la fusion les pondère selon cette fiabilité. Elle corrige en plus
  le biais lent de la v2 par le réseau.
- Sur MPIIFaceGaze : 4,75° au total, contre 5,12° pour le modèle seul et 7,83° pour la v2. Le gain vient de
  l'horizontale.
- Réseau une image sur 3 (`avance.modele_une_image_sur`) : presque aucune perte (4,85°), pour un coût du réseau
  divisé par 3.
- Bug corrigé : avec `--modele NOM` et le réseau une image sur N supérieur à 1, le tracker ne donnait plus de
  regard.
- Rejeu des passations `--modele` et rejeu croisé.

**Limites** : images fixes et séquences construites ; dérive simulée linéaire ; stabilité moyenne dégradée à
N ≥ 3 sur quelques sessions bruitées.

**Reste à faire** : T5, T8.

## `v2.g-filtre-temporel` : filtrage temporel

**Fait**
- Réglage `avance.filtre_regard` : `oneeuro` (défaut), `saccade` ou `kalman`.
- `python -m eyetracker.banc.filtres` rejoue un filtre sur le regard brut enregistré. Le rejeu du One Euro
  reproduit le regard filtré à 1e-6 près.
- Sur 7 passations réelles : **le filtre n'est pas le goulot**.
  - Le One Euro n'ajoute que 26 à 42 ms de retard.
  - La montée lente sur un saut et le bruit lent viennent du regard brut.
  - `kalman` : montée −23 % et poursuite −18 %, mais bruit +17 % et une mauvaise case de plus.

**Reste à faire** : T4 (rejeu `kalman` contre `oneeuro`).

## `retour-confiance` : confiance du suivi

**Fait**
- Halo d'incertitude autour du curseur, messages de cause (« Le regard s'est décalé », « Précision faible »,
  alertes de lumière et de visage), et recentrage proposé après 8 s de confiance basse.
- Réglages `avance.confiance_halo`, `confiance_recentrage` et `confiance_delai_recentrage`.
- Sur les passations réelles, l'incertitude estimée distingue bien une bonne passation d'une mauvaise
  (corrélation 0,72), mais mal une cible d'une autre (0,30).

**Risque** : le recentrage se valide quand le **curseur** reste dans la zone morte centrale. Avec une forte
dérive, le curseur peut en sortir alors que l'utilisateur fixe bien l'anneau.

**Reste à faire** : T7.

## Plan de test avec la caméra

L'enregistrement vidéo et le rejeu changent la façon de tester. **On enregistre peu de passations réelles, puis
on rejoue chaque variante dessus**, sur exactement les mêmes images. Seuls les tests qui changent ce que
l'utilisateur voit ou fait demandent leurs propres passations : protocole de calibration (T3) et interface (T7).

**Préparation**
- Lancer le banc depuis le worktree de la branche voulue :
  `PYTHONPATH=src venv/bin/python -m eyetracker.banc …` remplace `eyetracker-banc`.
- **Enregistrer toutes les passations dans un dossier commun** avec `--sortie`, pour pouvoir les rejouer depuis
  n'importe quel worktree. Chaque worktree a son propre `resultats_banc/`, ignoré par git. Dans la suite :
  `P=~/Documents/ISAE/passations`.
- Même poste, même éclairage, distance mesurée (`--distance-cm`). Noter l'heure et la lumière.
- **Au moins deux passations par condition**, à des moments différents. L'écart entre deux passations du même
  jour (290 à 533 px) est plus grand que la plupart des effets attendus.
- Vérifier la place disque : environ 1 Go par passation avec la vidéo.

### T1 — Vidéo et rejeu (préalable, depuis `master`)
```bash
eyetracker-banc --v2 --etapes fixation --sortie $P
eyetracker-banc --rejouer $P/<passation> --v2
```
À vérifier :
- dans `session.json`, `video.perdues` vaut 0 et `video.cadence_mesuree` est proche de la cadence sans
  vidéo ; refaire avec `--sans-video` pour comparer la latence ;
- `ffplay $P/<passation>/camera.avi` : l'image n'est pas en miroir ;
- dans `rejeu_v2_master/session.json`, `rejeu.ecart_original` vaut quelques px au plus, et
  `calibration_recalee` et `calibration_differente` valent 0 ;
- la vitesse du rejeu avec le vrai MediaPipe.

**Si T1 échoue, il faut le corriger avant tout le reste** : les tests T4 et T5 en dépendent.

### T2 — Passations de base (depuis `v2.c-cnn`)
Deux à quatre passations complètes v2, avec vidéo **et** vignettes des yeux. Elles servent à T4 et T5 :
```bash
eyetracker-banc --v2 --enregistrer-yeux --distance-cm 45 --sortie $P
eyetracker.banc.vertical $P/<passation>
eyetracker.banc.yeux $P/<passation> --json $P/<passation>/yeux.json
```
(les deux dernières avec `PYTHONPATH=src venv/bin/python -m`)

Décision v2.c : on intègre une source d'apparence si l'erreur verticale baisse d'au moins 30 % sur les deux
passations ; sinon, on documente le résultat négatif.

### T3 — Calibration riche (depuis `v2.d-enhanced-calib`, passations propres)
Le protocole change ce que l'utilisateur regarde : il ne se teste pas par rejeu. Quatre passations, en
alternant riche, grille, riche, grille :
```bash
cp config/config.yaml config/config_grille.yaml      # à ne pas commiter
sed -i 's/^  calibration_protocole: riche/  calibration_protocole: grille/' config/config_grille.yaml
eyetracker-banc --v2 --distance-cm 45 --sortie $P
eyetracker-banc config/config_grille.yaml --v2 --distance-cm 45 --sortie $P
eyetracker-banc --comparer $P/<riche_1> $P/<grille_1> $P/<riche_2> $P/<grille_2>
```
À relever :
- `duree_calibration` (objectif : moins de 60 s) ;
- l'erreur annoncée en fin de calibration face à l'exactitude en usage (objectif : écart inférieur à 0,5°) ;
- l'avertissement « la tête n'a pas assez bougé ».

### T4 — Variantes du tracker v2, par rejeu des passations de T2
Aucune caméra n'est nécessaire, chaque commande se lance depuis le worktree de sa branche.

- **v2.e, ancrage de l'échelle** :
  ```bash
  sed 's/^  ancrage_echelle: .*/  ancrage_echelle: 0/' config/config.yaml > config/config_libre.yaml
  eyetracker-banc --rejouer $P/<passation> --v2 --nom ancre
  eyetracker-banc --rejouer $P/<passation> --v2 --nom libre config/config_libre.yaml
  eyetracker-banc --rejouer-modele $P/<passation>
  ```
- **v2.g, filtre** :
  ```bash
  sed 's/^  filtre_regard: .*/  filtre_regard: kalman/' config/config.yaml > config/config_kalman.yaml
  eyetracker-banc --rejouer $P/<passation> --v2 --nom kalman config/config_kalman.yaml
  ```
- **Comparaison** :
  ```bash
  eyetracker-banc --comparer $P/<passation> $P/<passation>/rejeu_ancre $P/<passation>/rejeu_libre $P/<passation>/rejeu_kalman
  ```

À lire : dérive verticale en px/min (objectif < 100), exactitude x et y, mauvaises cases (objectif 0) et
omissions. Supprimer les copies `config_*.yaml` après les essais.

### T5 — Modèle de regard et fusion, par rejeu (depuis `v2.f.2-fusion-v2-modele`)
```bash
sed 's/^  modele_une_image_sur: .*/  modele_une_image_sur: 3/' config/config.yaml > config/config_n3.yaml
eyetracker-banc --rejouer $P/<passation> --modele eth-xgaze-r18
eyetracker-banc --rejouer $P/<passation> --modele eth-xgaze-r18:fusion
eyetracker-banc --rejouer $P/<passation> --modele eth-xgaze-r18:fusion --nom fusion_n3 config/config_n3.yaml
eyetracker-banc --comparer $P/<passation> $P/<passation>/rejeu_regard-eth-xgaze-r18_v2.f.2-fusion-v2-modele \
    $P/<passation>/rejeu_regard-eth-xgaze-r18-fusion_v2.f.2-fusion-v2-modele $P/<passation>/rejeu_fusion_n3
```
C'est **le test le plus important** : c'est la piste qui promet le plus gros gain en vertical. À lire : erreur
verticale et dérive verticale, face à la v2. Confirmer ensuite par une passation directe :
```bash
eyetracker-banc --modele eth-xgaze-r18:fusion --recal-direct --sortie $P
```

### T6 — Posture et exposition (depuis `v2.e-vertical-drift`, avec vidéo)
- Deux passations `--etapes fixation,selection` : l'une tête immobile, l'autre en s'affaissant volontairement
  de 1 à 2 cm. On peut les rejouer ensuite en T4 et T5.
- Une passation avec une exposition fixe (`avance.exposition_camera` différent de 0), et une avec un éclairage
  qui change pendant la passation.

### T7 — Essais en usage (interactifs, sans banc)
- **`retour-confiance`** : `eyetracker --v2`, puis calibrer (C).
  - Le halo doit être petit en fixation, et grossir et changer de couleur quand on couvre un peu l'objectif.
  - Après 1 à 2 minutes, cliquer sur les cases du bas : « Le regard s'est décalé » doit apparaître.
  - Recentrage : mettre `confiance_delai_recentrage: 3`. **Vérifier qu'il se valide même avec une forte
    dérive** (risque connu).
  - `eyetracker --v2 --souris` : aucun halo.
- **`loupe-regard`** : la loupe des cases proches du regard, et `--no-calib` avec une calibration archivée.
- **Fusion** : quelques minutes d'usage réel avec `eyetracker --modele eth-xgaze-r18:fusion`, pour juger le
  ressenti du curseur.

### T8 — Raspberry Pi 5
- T1 avec picamera2 : `video.camera.backend` vaut `PICAMERA2`, et `perdues` reste à 0. Voir aussi si la carte
  SD suit avec `--video sans-perte`.
- Débit du réseau seul :
  ```bash
  python -c "from eyetracker.regard.arbitrage import mesurer_temps; print(mesurer_temps('eth-xgaze-r18', (2, 4)))"
  ```
- Fusion avec `modele_une_image_sur` à 3, puis à 5 si le Pi ne tient pas : images par seconde et latence au banc.

### Ordre conseillé
1. **T1**, qui conditionne tout le reste.
2. **T2**, puis **T4** et **T5** par rejeu, le même jour, sans caméra.
3. **T3** et **T6**, qui demandent leurs propres passations.
4. **T7**, puis **T8**.

### Décisions à prendre après les tests
- **Le tracker de référence** : v2 avec l'ancrage de v2.e, modèle seul, ou fusion de v2.f.2.
- **La calibration par défaut** : riche ou grille.
- **L'ordre de fusion des branches.** v2.c, v2.d, v2.e et v2.f modifient toutes `utils_v2.py`
  (`Calibration3D.fit`, `GazeTracker`) : il faudra résoudre les conflits à la main.
  - Proposition : v2.e d'abord, puis v2.f.2 (qui contient v2.f) si T5 est concluant, puis v2.d.
  - Ensuite, v2.g (filtre), retour-confiance et loupe-regard, qui touchent surtout l'interface et la sortie.
  - Conflit connu : v2.e et v2.f.2 ont chacune un fichier `tests/test_banc_rejeu_modele.py`, au contenu
    différent. Il faudra en renommer un.

## Points de vigilance

- Le plancher de précision reste la calibration : environ 300 px d'erreur verticale validée. Aucune branche ne
  l'a encore abaissé en conditions réelles.
- Le test `test_iris_ellipse::test_affiner_iris_assez_rapide_pour_le_temps_reel` échoue quand la machine est
  très chargée : il dépend du temps de calcul. Deux commits (v2.c `e97b0ad`, v2.f `c258cee`) ont été faits
  pendant qu'il échouait. Le reste de la suite passait.
- Les agents tournent sous plafond de mémoire. Les arrêts du 17/12 venaient d'une saturation de la mémoire
  (systemd-oomd a tué VS Code).
- Worktrees de travail : `/home/hactys/Documents/ISAE/projet_vision-worktrees/` (un par branche, plus
  `master`). Le dossier nommé `v2.c-cnn` est en réalité sur la branche `v2.a`.
