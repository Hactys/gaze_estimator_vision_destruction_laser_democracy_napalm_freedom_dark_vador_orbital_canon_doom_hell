# Fonctionnement détaillé du code

Ce document explique comment le projet transforme une webcam en « souris oculaire » : de l'image caméra jusqu'à l'action déclenchée. Il suit le code réel du package [src/eyetracker/](../src/eyetracker/). Chaque section renvoie aux fichiers et fonctions concernés.

## Sommaire

1. [Vue d'ensemble](#1-vue-densemble)
2. [Lancer le programme](#2-lancer-le-programme)
3. [Ce qui se passe pour une image caméra](#3-ce-qui-se-passe-pour-une-image-caméra)
4. [MediaPipe et les landmarks](#4-mediapipe-et-les-landmarks)
5. [Tracker v1 : régression 2D (`utils.py`)](#5-tracker-v1--régression-2d-utilspy)
6. [Tracker v2 : modèle géométrique 3D (`utils_v2.py`)](#6-tracker-v2--modèle-géométrique-3d-utils_v2py)
7. [Traitements communs : clignements, filtre, recentrage](#7-traitements-communs--clignements-filtre-recentrage)
8. [Boucle principale (`main.py`)](#8-boucle-principale-mainpy)
9. [Interface graphique (`interface.py`)](#9-interface-graphique-interfacepy)
10. [Configuration (`config.py`, `config.yaml`)](#10-configuration-configpy-configyaml)
11. [Actions (`actions.py`)](#11-actions-actionspy)
12. [Banc de mesure (`banc/`)](#12-banc-de-mesure-banc)
13. [Prototypes (`prototypes/`)](#13-prototypes-prototypes)
14. [Points d'attention et limites connues](#14-points-dattention-et-limites-connues)

---

## 1. Vue d'ensemble

L'utilisateur fixe un bouton à l'écran ; au bout de `duree_clic` secondes (2 s par défaut), un anneau de progression se remplit et l'action du bouton se déclenche. Une action peut être un raccourci clavier, un texte tapé, un programme lancé, une broche GPIO du Raspberry Pi ou une requête HTTP vers un appareil du réseau local. Les menus et les boutons sont décrits dans un fichier YAML, TOML ou JSON ; on n'a pas besoin de toucher au code pour les modifier.

### Fichiers

| Fichier | Rôle | Dépend de |
| --- | --- | --- |
| [src/eyetracker/main.py](../src/eyetracker/main.py) | Point d'entrée : boucle principale, navigation, sélection par fixation ; tracker v1 par défaut, v2 avec `--v2` | tout le reste |
| [src/eyetracker/utils_v2.py](../src/eyetracker/utils_v2.py) | Tracker v2 : modèle 3D tête + yeux, calibration, recalibration continue | `utils.py`, MediaPipe, OpenCV, NumPy |
| [src/eyetracker/utils.py](../src/eyetracker/utils.py) | Tracker v1 (régression ridge 2D) et briques partagées : indices des landmarks, filtre One Euro, extraction des features, téléchargement du modèle | MediaPipe, OpenCV, NumPy |
| [src/eyetracker/regard/](../src/eyetracker/regard/) | Modèles de regard préentraînés (ETH-XGaze, GazeTR, L2CS-Net…) : estimateurs ONNX, tracker `--modele` (et sa fusion avec la v2, `:fusion`), conversion des poids, bancs d'arbitrage et de fusion (§ 6.13) | `utils_v2.py`, onnxruntime (extra `regard`) |
| [src/eyetracker/iris_ellipse.py](../src/eyetracker/iris_ellipse.py) | Centre d'iris au sous-pixel : ellipse ajustée sur le limbe, normale 3D de l'iris (§ 4.4) | OpenCV, NumPy |
| [src/eyetracker/interface.py](../src/eyetracker/interface.py) | Découpage de l'écran en zones et rendu pygame | pygame, OpenCV |
| [src/eyetracker/config.py](../src/eyetracker/config.py) | Lecture, fusion avec les valeurs par défaut et validation de la configuration | `actions.py`, PyYAML, `tomllib` |
| [src/eyetracker/actions.py](../src/eyetracker/actions.py) | Registre des actions, analyse de leur syntaxe, exécution dans un thread | gpiozero (optionnel) |
| [src/eyetracker/azerty.py](../src/eyetracker/azerty.py) | Texte → touches physiques d'un clavier AZERTY (pour un futur backend uinput) | — |
| [src/eyetracker/banc/](../src/eyetracker/banc/) | Banc de mesure `eyetracker-banc` : protocole, tracker simulé, analyse, rapport HTML (§ 12) | `main.py`, `interface.py`, matplotlib (extra `banc`) |
| [src/eyetracker/chemins.py](../src/eyetracker/chemins.py) | Emplacements des dossiers du projet (`config/`, `models/`, `calibration/`) | — |
| [config/config.yaml](../config/config.yaml) | Configuration utilisée par défaut (menus, réglages), avec sa documentation en commentaires | — |
| [config/exemples/](../config/exemples/) | La même configuration en TOML et en JSON | — |
| [models/face_landmarker.task](../models/face_landmarker.task) | Réseau de neurones MediaPipe de détection du visage (téléchargé automatiquement s'il manque) | — |
| `calibration/` | Calibrations sauvegardées (`calibration_v1.npz`, `calibration_v2.npz`), créé au premier enregistrement, ignoré par git | — |

### Les trois threads

```mermaid
flowchart LR
    subgraph T1["Thread « gaze-tracker » (≈ 30 images/s)"]
        CAM[Webcam] --> MP[MediaPipe<br/>478 landmarks]
        MP --> MOD[Modèle de regard<br/>v1 ou v2]
        MOD --> FIL[Filtre One Euro]
    end
    subgraph T2["Thread principal (images_par_seconde)"]
        LOOP[Boucle main] --> ZONE[Zone visée<br/>Disposition.zone_at]
        ZONE --> SEL[Selecteur<br/>chrono de fixation]
        SEL --> REN[Rendu pygame]
    end
    subgraph T3["Thread « actions »"]
        EXE[Executeur] --> OUT[Clavier / programme<br/>GPIO / HTTP]
    end
    FIL -- "tracker.gaze (x, y)" --> LOOP
    LOOP -- "commandes : calibrer, recentrer,<br/>add_calibration_point" --> T1
    SEL -- "executeur.lancer(etapes)" --> EXE
    EXE -- "vers_interface : ouvrir, retour,<br/>message, calibrer" --> LOOP
```

Les threads ne partagent que des valeurs simples et des files `queue.Queue` :

- Le **thread tracker** écrit `tracker.gaze` (un nouveau tableau NumPy à chaque image, donc remplacé d'un coup) et `tracker.last_valid` (horodatage de la dernière mesure exploitable). La boucle principale les lit sans verrou.
- Toutes les commandes envoyées au tracker (`start_calibration`, `recenter`, `reset`, `add_calibration_point`…) sont des fonctions mises dans `tracker._cmds`. Le thread tracker les exécute au début de son image suivante. Ainsi, l'état interne du tracker n'est modifié que par son propre thread.
- Le **thread actions** reçoit des séquences d'actions dans `Executeur._travaux` et renvoie les ordres qui concernent l'interface (navigation, message) dans `Executeur.vers_interface`.

Résultat : un `attendre 2` dans un bouton ne fige pas l'interface, et une calibration lourde (ajustement non linéaire, environ une seconde) ne fige pas l'affichage.

---

## 2. Lancer le programme

```bash
pip install -e ".[dev]"         # une fois, depuis la racine du dépôt (dans le venv)
eyetracker                      # config/config.yaml (ou .yml/.toml/.json), tracker v1
eyetracker --v2                 # tracker v2 (modèle 3D, robuste aux mouvements de tête)
eyetracker mon_layout.toml      # autre fichier de configuration
eyetracker --souris             # la souris remplace le regard (tester un layout sans caméra)
eyetracker --modele eth-xgaze-r18   # v2 dont la mesure des yeux vient d'un modèle de regard (§ 6.13)
```

`python -m eyetracker` est équivalent. Dépendances (déclarées dans `pyproject.toml`) : `mediapipe`, `opencv-contrib-python`, `numpy`, `pygame-ce`, `PyYAML` ; en option `piper-tts` (extra `voix`) et `gpiozero` (extra `raspberry`). `tomllib` impose Python ≥ 3.11.

Au démarrage, `main()` :

1. sépare les arguments : le premier argument qui ne commence pas par `--` est le chemin de la configuration ; sinon `config.chercher()` prend le premier `config.yaml`, `config.yml`, `config.toml` ou `config.json` trouvé dans le dossier `config/` du dépôt (`chemins.DOSSIER_CONFIG`) ;
2. charge la configuration (`config.charger`). En cas d'erreur, affiche **toutes** les erreurs d'un coup puis quitte avec le code 1 ;
3. initialise pygame et la fenêtre (plein écran ou fenêtre redimensionnable) et construit le rendu ;
4. crée le tracker : `TrackerSouris` avec `--souris`, sinon `creer_tracker()` instancie `utils.GazeTracker` (v1) ou, avec `--v2`, `utils_v2.GazeTracker` avec ses paramètres de recalibration, ou, avec `--modele NOM[:hybride]`, `regard.tracker.GazeTrackerModele` (§ 6.13). Un modèle de regard inutilisable (nom inconnu, poids absents, onnxruntime manquant) affiche un message qui dit quoi faire, puis le programme quitte avec le code 1. MediaPipe est importé seulement à ce moment-là parce qu'il est long à charger ; le mode souris démarre donc instantanément ;
5. recharge la calibration sauvegardée s'il y en a une (`charger_calibration`, § 7 « Sauvegarde de la calibration ») et affiche « Calibration rechargée », ou la raison pour laquelle elle est ignorée ;
6. lance le thread du tracker (`tracker.start()`), crée `Navigation`, `Selecteur` et `Executeur`, puis entre dans la boucle.

### Touches clavier

| Touche | Effet |
| --- | --- |
| `C` | Lance la calibration |
| `Échap` | Annule la calibration en cours ; sinon quitte |
| `Espace` | Recentre : la position actuelle du regard devient le centre de l'écran |
| `R` | Oublie complètement la calibration, y compris le fichier sauvegardé |
| `D` | Affiche ou masque la vignette caméra annotée (debug) |
| `F` | Bascule plein écran / fenêtre |

---

## 3. Ce qui se passe pour une image caméra

**Ouverture de la caméra** (`utils.ouvrir_camera`, commune aux deux trackers) : OpenCV (`cv2.VideoCapture`) est essayé en premier, et une image est lue pour vérifier qu'il en reçoit. S'il n'ouvre pas la caméra ou n'en reçoit aucune image, on passe à picamera2 (`utils.ouvrir_picamera2`). C'est le cas d'une caméra CSI sur le Raspberry Pi 5 : V4L2 l'ouvre mais ne donne aucune image. picamera2 est installé par apt (`python3-picamera2`), hors du venv : s'il n'est pas importable, `/usr/lib/python3/dist-packages` est ajouté à la **fin** de `sys.path`, pour que les paquets du venv restent prioritaires. `utils.CameraPicamera2` imite l'interface de `VideoCapture` (`read`, `get`, `set`, `release`, `getBackendName`). L'exposition fixe y est transmise dans la même unité qu'en V4L2 (1/10 000 s). Si le tracker s'arrête parce que la caméra ne donne plus d'image, `main` l'écrit dans la console avant de quitter.

Le schéma suit une image dans le tracker v2 une fois la calibration faite. Tout ce qui est à gauche de `tracker.gaze` se passe dans le thread tracker, le reste dans le thread principal.

```mermaid
flowchart TD
    A[cap.read : image BGR 640×480] --> B[cv2.flip miroir]
    B --> C[MediaPipe detect_for_video<br/>landmarks + blendshapes + matrice]
    C -->|pas de visage| X[mesure inexploitable]
    C --> D[extract_features<br/>features v1 + score de clignement]
    D --> E[HeadModel.observe<br/>pose de la tête R, O<br/>angles œil/tête θ, φ]
    E -->|tête tournée > 50°| X
    E --> F{clignement ?<br/>score > 0,6, montée rapide,<br/>image qui suit un clignement<br/>ou moins de 150 ms après}
    F -->|oui| X
    F -->|non| G["GeoGazeModel.predict<br/>point (x, y) normalisé"]
    G --> H[+ offset de recentrage]
    H --> S[SortieRegard : tampon d'une image<br/>jette l'image d'avant un clignement<br/>et les sauts impossibles]
    X -.->|l'image en attente est jetée<br/>si clignement| S
    S --> I[Filtre One Euro x et y<br/>remis à zéro après une coupure]
    I --> J[tracker.gaze, last_valid = maintenant,<br/>t_capture = instant de l'image sortie]
    J --> K[Boucle principale :<br/>borne à 0..1, passe en pixels]
    K --> L[Disposition.zone_at → case visée]
    L --> M[Selecteur.update → clic ?]
    K --> N[Curseur affiché lissé 50 ms]
```

Le regard sort avec **une image de retard** (≈ 40 ms) : chaque mesure attend l'image suivante avant d'être sortie, ce qui permet de jeter celle qui précède un clignement (§ 7 « Sortie du regard »). Une image inexploitable ne modifie pas `tracker.gaze`. Si aucune mesure exploitable n'arrive pendant `delai_perte_regard` (0,5 s), `gaze_fresh()` renvoie `False` : la boucle principale ne vise plus aucune case et le chrono de fixation est remis à zéro.

---

## 4. MediaPipe et les landmarks

Les deux trackers utilisent **MediaPipe Face Landmarker** en mode `VIDEO` :

- `num_faces=1` : le lissage temporel interne de MediaPipe ne fonctionne qu'avec un seul visage ;
- `output_face_blendshapes=True` : 52 scores d'expression, dont `eyeBlinkLeft/Right` (clignement) et `eyeLookUp/Down…` (regard vertical) ;
- `output_facial_transformation_matrixes=True` : matrice de pose de la tête (utilisée par la v1) ;
- seuils de confiance de détection, de présence et de suivi à 0,5.

`ensure_model()` ([src/eyetracker/utils.py](../src/eyetracker/utils.py)) télécharge le fichier `.task` vers `models/face_landmarker.task` s'il est absent. Le téléchargement passe par un fichier `.part` puis par `os.replace`, pour ne jamais laisser de fichier à moitié écrit.

Chaque image est d'abord retournée en miroir (`cv2.flip(image, 1)`), puis convertie de BGR en RGB. Le mode `VIDEO` impose des horodatages strictement croissants : `step()` calcule `ts = millisecondes depuis le démarrage` et force `ts = last_ts + 1` si deux images tombent sur la même milliseconde.

### Points du visage utilisés

MediaPipe renvoie 478 points `(x, y, z)` : x et y sont normalisés par la taille de l'image, z est une profondeur relative à la même échelle que x. Les indices utilisés sont définis dans [src/eyetracker/utils.py](../src/eyetracker/utils.py) :

| Point | Œil A (gauche de l'image) | Œil B (droite de l'image) |
| --- | --- | --- |
| Coin extérieur | 33 | 263 |
| Coin intérieur | 133 | 362 |
| Paupière haute | 159 | 386 |
| Paupière basse | 145 | 374 |
| Centre de l'iris | 468 | 473 |
| Contour de l'iris | 469–472 | 474–477 |

Le bout du nez (point 1) sert à la position de la tête dans la v1. Les deux coins de chaque œil sont triés par x dans le code. Le miroir ne pose donc pas de problème : « A » désigne toujours l'œil situé à gauche de l'image affichée.

### 4.4 Centre d'iris au sous-pixel (`iris_ellipse.py`, réglage `avance.iris_ellipse`)

Le centre d'iris de MediaPipe est arrondi à environ un demi-pixel et, plus gênant, sa composante verticale suit les paupières qui cachent le haut de l'iris. Avec `avance.iris_ellipse: oui`, MediaPipe ne sert plus qu'à localiser l'œil, et `extract_features` reprend l'image en pleine résolution (`iris_ellipse.affiner_oeil`) :

1. **Recadrage** : un carré de 2,2 rayons d'iris de demi-côté autour du landmark 468 / 473, rééchantillonné à 96 × 96 (bicubique).
2. **Points du limbe** : 36 rayons de chaque côté (gauche et droite) partent du centre approximatif ; sur chacun on garde le plus fort gradient « sombre vers clair » (iris vers sclère), raffiné par une parabole. Les secteurs situés à moins de 55° de l'axe vertical sont **masqués** : le haut et le bas du limbe sont cachés par les paupières, dont le bord ferait dépendre la mesure verticale de l'ouverture de l'œil.
3. **Ajustement** : RANSAC de **cercles** à 3 points (`ajuster_cercle_ransac`, graine fixe `iris_ellipse.GRAINE`, 200 hypothèses calculées d'un coup en NumPy, rayon borné par le rayon attendu), puis deux réajustements (Kåsa) sur les inliers. Les arcs latéraux fixent bien un cercle (3 paramètres) mais mal une ellipse (5 : le rapport des axes se couple au centre vertical) : une ellipse ajustée sur les mêmes inliers n'est gardée que si elle améliore nettement l'écart. Deux passes, la seconde recentrée sur le résultat de la première ; le seuil de confiance ne s'applique qu'au résultat final. Coût mesuré sur images synthétiques : environ 3,5 ms par œil (contre 47 ms avec l'ancien RANSAC d'ellipses à 6 points, toujours disponible : `ajuster_ellipse`).
4. **Confiance** : fraction d'inliers, étendue angulaire des deux arcs, écart quadratique, nombre d'inliers. Sous 0,5 (ou centre à plus de 0,6 rayon du départ), la fonction renvoie `None` et le landmark MediaPipe est gardé pour cet œil.
5. **Normale 3D** : `normale_iris` déduit de b / a l'inclinaison du disque et du petit axe son azimut (signe ambigu avec une seule ellipse : il est choisi par une référence si on en donne une). Elle est calculée dans `tracker.iris_details["normales"]` pour diagnostic, mais **n'entre pas dans le modèle de regard**, et ce n'est pas un oubli : avec les seuls bords latéraux, l'ajustement garde presque toujours un cercle, et même une vraie ellipse ne renseignerait que sur |θ| (raccourcissement horizontal en cos θ, environ 0,5 px à 15° pour un iris de 13 px de rayon), avec un signe ambigu. Le raccourcissement vertical, qui donnerait φ, est justement caché par les paupières. La direction du regard reste donnée par la position du centre dans le modèle 3D de la v2.

Effets sur les trackers : le centre affiné remplace celui de MediaPipe dans `fx`, `fy` (v1 et v2) et dans le modèle 3D de la v2 (`obs`). La feature `fl` (iris par rapport au milieu des paupières, utilisée par la v1) est remplacée par `fy`, mesuré par rapport aux coins de l'œil. `ap` (covariable de la v2, § 6.7) et les blendshapes `bv` sont inchangés : ils dépendent toujours des paupières, mais `ap` le fait exprès. Changer ce réglage change le sens des features, donc le modèle. Il n'est **pas appliqué à chaud** : `main.py` demande de relancer le programme. Le fichier de calibration enregistre le mode (`iris_ellipse`), et `lire_calibration` refuse une calibration faite dans l'autre mode (« Calibration faite avec un autre centre d'iris : ignorée ») ; un fichier sans cette clé date d'avant le réglage et vaut centre MediaPipe.

---

## 5. Tracker v1 : régression 2D (`utils.py`)

La v1 est une **régression** : elle apprend directement « features mesurées → point de l'écran » à partir des points de calibration. Elle est encore utilisée par `main.py`, et la v2 lui emprunte plusieurs briques.

### 5.1 Features extraites à chaque image

`eye_features(lm, eye, w, h)` travaille **en pixels**, dans un repère propre à chaque œil :

- `u` = vecteur unitaire du coin gauche vers le coin droit de l'œil ; `v` = sa perpendiculaire, orientée vers le bas ;
- `width` = distance entre les deux coins : toutes les mesures sont divisées par cette largeur, ce qui les rend indépendantes de la distance à la caméra ;
- `fx`, `fy` = position de l'iris par rapport au milieu des deux coins, projetée sur `u` et `v` ;
- `fl` = position verticale de l'iris par rapport au milieu des paupières ;
- `ap` = ouverture de l'œil (distance entre les paupières / largeur).

Mesurer dans le repère des coins rend la mesure insensible à l'inclinaison de la tête (roll). Normaliser par la largeur plutôt que par la hauteur évite l'instabilité de l'ancien ratio « iris / hauteur de l'œil » : quand on regarde en bas, la paupière descend avec l'iris.

`extract_features(result, w, h)` moyenne les deux yeux et construit un vecteur de 10 features :

| Index | Nom | Signification |
| --- | --- | --- |
| 0 | `fx` | iris horizontal dans l'œil |
| 1 | `fy` | iris vertical par rapport aux coins |
| 2 | `fl` | iris vertical par rapport aux paupières |
| 3 | `bv` | blendshapes `eyeLookDown − eyeLookUp` (aide pour le vertical) |
| 4 | `ap` | ouverture de l'œil |
| 5 | `yaw` | rotation gauche-droite de la tête (degrés) |
| 6 | `pitch` | rotation haut-bas de la tête (degrés) |
| 7 | `hx` | position x du nez dans l'image |
| 8 | `hy` | position y du nez dans l'image |
| 9 | `hs` | distance entre les coins extérieurs / largeur de l'image (≈ 1 / distance à la caméra) |

La fonction renvoie aussi le **score de clignement** : la moyenne de `eyeBlinkLeft` et `eyeBlinkRight`. Sans blendshapes, le repli est `ap < 0,08` ⇒ œil fermé.

`yaw` et `pitch` viennent de `head_pose(result)`, qui extrait les angles d'Euler de la matrice de transformation MediaPipe (après normalisation des colonnes pour enlever l'échelle).

### 5.2 Modèle : régression ridge pondérée (`GazeModel`)

`design_matrix` ajoute trois termes quadratiques aux 10 features : `fx²`, `fy²` et `fx·fy`, soit 13 colonnes. L'ajustement (`fit`) se fait ainsi :

1. chaque colonne est standardisée (moyenne et écart-type pondérés). L'écart-type est borné par en dessous (`SD_FLOORS`) pour ne pas amplifier une feature qui n'a presque pas varié pendant la calibration, typiquement la tête ;
2. on résout une régression ridge pondérée :

$$ w = \left(X^\top W X + \lambda\, n\, \mathrm{diag}(P)\right)^{-1} X^\top W (y - \bar y)
$$


avec $W$ les poids des échantillons, $P$ la pénalité par colonne (4 pour les termes quadratiques, 1 sinon) et λ choisi parmi `(0.002, 0.01, 0.05, 0.2, 1.0)`.

À la prédiction, les colonnes « tête » sont bornées à ±3 écarts-types appris (`HEAD_CLIP_Z`) : une pose jamais vue pendant la calibration ne peut pas envoyer le curseur n'importe où.

### 5.3 Calibration v1 (`Calibration`)

C'est une machine à états qui affiche une cible à la fois :

- 16 cibles sur une grille 4×4, avec une marge de 5 % sur les bords, **dans un ordre aléatoire** pour que l'œil n'anticipe pas la cible suivante ;
- 2,5 s de préparation avant la première cible (le temps de lire la consigne) ;
- pour chaque cible : 0,8 s de stabilisation (échantillons jetés), puis 2,0 s de collecte ;
- consigne : garder les yeux sur la cible **en bougeant doucement la tête**. C'est ce mouvement qui permet à la régression d'apprendre la compensation de la tête ;
- une cible est validée avec au moins 15 échantillons après rejet des aberrants (écart à la médiane > 5 MAD sur `fx`, `fy`). Sinon elle est recommencée jusqu'à 2 fois, puis ignorée ;
- il faut au moins 10 cibles validées. Durée totale : environ 47 s.

L'ajustement (`Calibration.fit`) :

1. choisit λ par **validation croisée « une cible laissée de côté »** (LOPO) : pour chaque λ, on réentraîne en retirant une cible entière, on mesure l'erreur sur cette cible, et on garde le λ qui minimise l'erreur moyenne ;
2. pondère chaque échantillon par `1 / (nombre d'échantillons de sa cible)`, pour que chaque cible compte autant ;
3. retire les échantillons dont le résidu dépasse `médiane + 3,5 MAD` (si au moins 70 % restent), puis réajuste ;
4. **avertit** si la tête n'a pas assez bougé : écart-type intra-cible du yaw **ou** du pitch inférieur à `CAL_HEAD_MIN_SD` (0,8°). La calibration est quand même gardée et sauvegardée, mais `calibration_a_refaire` passe à vrai, le statut contient « ATTENTION » et le message conseille de recommencer en bougeant doucement la tête. Sur le banc du 9/12/2026 ([analyse_banc_2026-12-09.md](analyse_banc_2026-12-09.md), § 4.1), une calibration tête strictement fixe avait l'une des meilleures erreurs validées, mais donnait 524 px d'erreur en usage : les coefficients de tête, appris sans données, amplifiaient les mouvements de tête ;
5. affiche l'erreur d'entraînement et l'erreur LOPO **en pixels** (et en degrés si `largeur_ecran_cm` et la distance sont connues, `texte_erreur`). Les anciens % par axe étaient trompeurs : 5 % de la hauteur valent à peu près 2,6 % de la largeur. Si l'erreur validée dépasse `CAL_ERREUR_MAX` (12 % de la fenêtre), la calibration est gardée mais `calibration_a_refaire` passe à vrai et le message conseille de recommencer.

Le message de fin est dans `tracker.message_calibration` ; `main.message_fin_calibration` l'affiche (8 s s'il conseille de recommencer). `Calibration.distance()` donne la distance médiane œil–caméra pendant la calibration (`distance_calibration`).

Au-delà de 40° de yaw ou de 35° de pitch, la mesure est ignorée. Avant toute calibration, `fallback_gaze` donne un curseur approximatif : `x = 0,5 + 3·fx`, `y = 0,5 + 6·fy`.

**Limite de la v1** : si la tête bouge peu pendant la calibration, les coefficients de tête sont mal appris (la ridge les écrase vers 0). Le curseur dérive alors dès que la tête bouge en utilisation. C'est ce qui a motivé la v2.

### 5.4 Recalibration continue v1 (`add_calibration_point`)

Même interface et même logique de fenêtre glissante que la v2 (voir [6.10](#610-recalibration-continue-au-clic)), mais la correction porte sur la **sortie** de la régression, faute de modèle géométrique. Le tracker garde dans `_recent` les 300 dernières prédictions brutes `(instant, regard prédit)`. Chaque clic ajoute `(prédictions des recalibration_fenetre dernières secondes, cible − offset)`, avec le poids donné par la boucle principale (`add_calibration_point(cible, t, poids)`, § 6.10). `_refit_recal` ajuste alors, pour chaque axe :

$$
\text{corrigé} = \text{brut} + b + g \cdot (\text{brut} - 0{,}5)
$$

par moindres carrés pondérés (bruit `RECAL_NOISE` = 0,03 par image, poids `recalibration_poids × recalibration_oubli^âge` répartis entre les images du point), avec un a priori gaussien qui ramène `b` (σ = 0,1 de fenêtre) et `g` (σ = 0,2) vers 0. La solution est analytique (système 2×2 par axe). Contrairement à la v2, cette correction ne s'adapte pas aux mouvements de tête : elle corrige un biais global. `R` et une nouvelle calibration l'effacent.

**Phase de mise en place.** La dérive est surtout forte juste après la calibration. Pendant `recalibration_mise_en_place` secondes (60 par défaut ; 0 = désactivé) après la fin de la calibration (ou après `load_calibration`), le poids d'un point ajouté est multiplié par `recalibration_mise_en_place_facteur` (2 par défaut) : la correction rattrape la dérive plus vite, puis les points reprennent leur poids normal. Le critère est l'instant `t` du clic. Sans calibration faite ou rechargée dans la session, il n'y a pas de mise en place. Le v2 reçoit les mêmes paramètres (`recal_mise_en_place_s`, `recal_mise_en_place_facteur`).

**Mesures pour le banc et le diagnostic.** Le v1 expose `diag` (`None` sans visage, sinon un dictionnaire remplacé à chaque image : `ap` = ouverture, `fl` = iris vertical par rapport aux paupières, `bv` = blendshapes verticaux, `lum` = luminosité du visage), `echantillons_calibration()` (`None` sans calibration dans la session, sinon `features`, `cible`, `groupe` et, par échantillon, `yaw`, `pitch`, `ap`, prêts pour `np.savez_compressed`) et `save_calibration(chemin)` (écrit la calibration courante, comme le v2). Le contrôle de dérive en fin de calibration (`controle_calibration`) n'existe que dans le v2 : `tracker.controle_calibration` reste `None` en v1.

---

## 6. Tracker v2 : modèle géométrique 3D (`utils_v2.py`)

La v2 ne cherche plus à *apprendre* comment la tête influence le point regardé : elle le *calcule* par géométrie. Elle reconstruit la tête en 3D, place les globes oculaires dedans, en déduit un rayon de regard en 3D et l'intersecte avec le plan de l'écran. Tourner ou déplacer la tête change la pose et l'origine du rayon, et la géométrie compense d'elle-même.

L'API est la même que la v1 (`gaze`, `calibrating`, `calibrated`, `start_calibration`…). La v2 ajoute `head_pose`, `calibration_hint`, `save_calibration` et `load_calibration`, ainsi que trois attributs pour le banc : `diag` (mesures de la dernière image : `ap`, `fl`, `bv`, `lum`, et les angles œil/tête `theta` et `phi` avant correction ; `None` sans visage ; dict remplacé d'un bloc à chaque image), `echantillons_calibration()` (échantillons bruts de la dernière calibration, prêts pour `np.savez_compressed`) et `controle_calibration` (résultat du contrôle de dérive, § 6.9).

### 6.1 Repères et conventions

- **Repère caméra** (cm) : origine au centre optique, x vers la droite de l'image, y vers le bas,  z vers l'avant (vers l'utilisateur).
- **Repère tête** (cm) : x de l'œil A vers l'œil B, y vers le bas du visage, z vers l'arrière du crâne (normale au visage).
- **Regard en sortie** : `(x, y)` normalisés dans la fenêtre, de 0 à 1.

### 6.2 Caméra sténopé (`Camera`)

La webcam est modélisée par une caméra sténopé dont le centre optique est au milieu de l'image. La focale vient d'un champ horizontal supposé de 60° :

$$ f = \frac{w/2}{\tan(\mathrm{HFOV}/2)} \quad\Rightarrow\quad f \approx 554\ \text{px pour } w = 640
$$

Cette focale n'est qu'un point de départ : la calibration ajuste un facteur de correction (paramètre `P_KF`).

`Camera.ray(px)` donne la direction 3D du rayon qui passe par un pixel : `((u − cx)/f, (v − cy)/f, 1)`.

`Camera.backproject(lmk)` remonte les landmarks rigides en 3D **à un facteur d'échelle près**. MediaPipe donne `(u, v)`, qui est une projection perspective exacte, et `z`, un écart de profondeur exprimé en pixels. Un point est donc à la profondeur `Z = Z0·(1 + z/f)`, et sa position 3D vaut :

$$
P = Z_0 \left(1 + \frac{z}{f}\right) \begin{pmatrix} (u - c_x)/f \\ (v - c_y)/f \\ 1 \end{pmatrix}
$$

`Z0` (la distance de la tête) est inconnu, mais tous les points lui sont proportionnels : il ressortira comme facteur d'échelle de l'alignement de Procrustes. Il n'y a aucune approximation orthographique, donc une tête décalée sur le côté ou proche de la caméra reste correctement traitée.

### 6.3 Alignement de Procrustes (`umeyama`)

`umeyama(x, y, wts)` trouve la similarité (échelle `s`, rotation `R`, translation `t`) qui minimise la somme pondérée des écarts :

$$ 
\min_{s, R, t} \sum_i w_i \left\| y_i - (s R x_i + t) \right\|^2
$$

La solution est fermée : on centre les deux nuages, on fait une SVD de leur covariance pondérée, puis on corrige le signe pour obtenir une vraie rotation (déterminant +1) et non une réflexion. Cette fonction sert à la fois à construire le modèle de tête et à estimer la pose à chaque image.

### 6.4 Modèle de tête propre à l'utilisateur (`HeadModel.build`)

Il est construit **une fois, à la fin de la calibration**, à partir de toutes les images collectées :

1. Seuls 69 points **rigides** sont gardés (`RIGID_IDX`) : nez, front, coins et orbites des yeux, pommettes, tempes. La bouche, la mâchoire, les sourcils et les paupières sont exclus parce qu'ils bougent avec les expressions.
2. Au plus 150 images, réparties uniformément, sont rétroprojetées en 3D.
3. **Procrustes généralisé**, 4 itérations : chaque nuage est aligné sur la référence, puis la référence devient la **médiane** point par point des nuages alignés (la médiane rejette les images aberrantes), recentrée et normalisée.
4. **Échelle métrique** : on mesure la distance entre les milieux des coins des deux yeux et on la fixe à la distance inter-pupillaire moyenne, `IPD_CM = 6,3 cm`. Le modèle est maintenant en centimètres.
5. **Repère du visage** : z = direction de moindre variance du nuage (normale au visage, par SVD), orientée vers l'arrière ; x = direction œil A → œil B, rendue orthogonale à z ; y = z × x.
6. **Globes oculaires** : le centre de chaque globe est placé au milieu des coins de l'œil, puis reculé de `EYE_DEPTH_CM = 1,0 cm` le long de z.

Le modèle stocke donc la forme 3D rigide (`pts`) et les deux centres des globes (`eyes`), en cm, dans le repère tête.

### 6.5 Pose de la tête à chaque image (`HeadModel.pose`)

Les landmarks de l'image sont rétroprojetés (à l'échelle `1/Z0` près), puis `umeyama` aligne le modèle sur eux : `q ≈ s·R·pts + t`. Comme `q` est proportionnel à `1/Z0`, on obtient directement :

- `R` : la rotation tête → caméra ;
- `t / s` : la position de l'origine du modèle en cm, dans le repère caméra.

L'estimation est **robuste** : deux passes de repondération donnent à chaque point un poids `1 / (1 + (résidu / 2,5σ)²)`, avec `σ = 1,4826 × médiane des résidus`. Un landmark mal placé ou masqué pèse donc peu.

`euler_deg(R)` convertit la rotation en (yaw, pitch, roll) pour l'affichage et pour le garde-fou : au-delà de **50°** de yaw ou de pitch (`MAX_HEAD_ANGLE_DEG`), la mesure est jetée.

### 6.6 Direction des yeux (`HeadModel.observe`)

Pour chaque œil :

1. le centre du globe est passé dans le repère caméra : `e = centre + R · eye` ;
2. on projette les deux centres à l'écran et on associe chaque iris au globe le plus proche (une simple sécurité) ;
3. on trace le rayon caméra qui passe par le pixel de l'iris et on l'**intersecte avec la sphère** de rayon `EYE_RADIUS_CM = 1,15 cm` centrée sur le globe. On résout `‖λ·ray − e‖² = r²` en prenant la racine la plus proche, c'est-à-dire la face avant du globe. Si le rayon manque la sphère, on prend le point du rayon le plus proche du centre (`λ = b/a`) ;
4. l'axe optique est le vecteur `centre du globe → iris`, ramené dans le **repère tête** par `Rᵀ`.

Les deux axes sont moyennés, puis convertis en deux angles **œil/tête** :

$$
\theta = \operatorname{atan2}(v_x, -v_z), \qquad \varphi = \operatorname{atan2}\!\left(v_y, \sqrt{v_x^2 + v_z^2}\right)
$$

Ces angles décrivent où l'œil regarde **par rapport à la tête**. Ils ne dépendent pas de la pose. `observe` renvoie aussi `O`, le milieu des deux globes dans le repère caméra (en cm) : c'est l'origine du rayon de regard.

### 6.7 Du rayon de regard au point de l'écran (`GeoGazeModel`)

Le modèle a **23 paramètres** :

| Indices | Nom | Rôle |
| --- | --- | --- |
| 0–5 | `P_SCREEN` | Transformation affine du plan de l'écran (cm) vers la fenêtre (0..1) |
| 6–13 | `P_TH` | Correction de l'angle horizontal θ |
| 14–21 | `P_PH` | Correction de l'angle vertical φ |
| 22–23 | `P_TILT` | Inclinaison du plan de l'écran autour de x et de y |
| 24 | `P_KF` | log du facteur de correction de focale / distance |

`predict_with(p, obs, ap_ref)` calcule :

1. **Correction des angles** : avec la base `f = [1, θ, φ, θ², φ², θφ, bv, ap_c]` (`bv` = `feats[3]`, les blendshapes `eyeLookDown − eyeLookUp` ; `ap_c` : voir plus bas),

$$
\theta' = \theta + f \cdot p_{TH}, \qquad \varphi' = \varphi + f \cdot p_{PH}
$$

   Le terme constant correspond à l'angle *kappa* (décalage entre l'axe optique et l'axe visuel, propre à chaque personne). Le terme linéaire est un gain, les termes quadratiques corrigent les déformations, et `bv` aide sur le vertical, où l'iris bouge peu.

   **Ouverture des yeux (`ap_c`).** La mesure verticale dépend des paupières : quand elles se relâchent après l'effort de la calibration, le regard vertical dérive (voir [ameliorations_v2_2026-12-16.md](ameliorations_v2_2026-12-16.md)). `ap`, l'ouverture moyenne des deux yeux (`extract_features`, index 4), est donc une covariable du modèle : `ap_c = (ap − ap_ref) / AP_ECHELLE`, avec `ap_ref` la moyenne pondérée de `ap` sur la calibration (`GeoGazeModel.ap_ref`) et `AP_ECHELLE = 0,1`. Centrer sur `ap_ref` évite que le terme décale le modèle à l'ouverture moyenne. Le coefficient est en rad de φ par 0,1 d'ouverture ; son a priori est σ = 0,15 pour φ et 10⁻³ pour θ (terme inactif en horizontal). Sans variation d'`ap` pendant la calibration, rien ne l'identifie et il reste ≈ 0. Pour la faire varier, la calibration demande de **plisser légèrement les yeux** sur quelques cibles fixes (`avance.calibration_plisser`, 3 par défaut). Elles sont choisies **par position** (`cases_a_plisser`), pas par rang, puisque la grille est mélangée : une case centrale, puis des lignes et des colonnes toutes différentes, sans diagonale (`ORDRE_PLISSER_4X4` : (1,1), (2,3), (3,0), (0,2), en (ligne, colonne)). L'ouverture varie ainsi sur tout l'écran, sans se confondre avec une rangée, un bord ou le terme croisé θφ. Une cible à plisser n'est jamais affichée en premier ; `Calibration3D(plisser=…)` accepte aussi la liste des rangs de cibles. Le tracker affiche la consigne par `calibration_hint`. En fin de calibration, `bouge["ouverture"] = (moyenne, écart-type relatif)` ; si l'écart-type relatif est sous `CAL_AP_MIN_CV` (0,04), `defauts_ouverture` ajoute un avertissement (calibration « à refaire », comme `defauts_mouvement`). Le plissement reste léger : un clignement détecté écarte les images concernées.

2. **Direction du regard** dans le repère tête, puis dans le repère caméra :

$$
g_h = (\cos\varphi' \sin\theta',\ \sin\varphi',\ -\cos\varphi' \cos\theta'), \qquad g = R\, g_h
$$

3. **Origine** : `O`, dont la composante z est multipliée par `exp(p_KF)`, ce qui corrige une erreur d'échelle sur la distance (due à la focale supposée ou à l'IPD moyenne).

4. **Intersection avec le plan de l'écran** : le plan passe par la caméra (l'écran est juste à côté d'elle) et sa normale `n` est donnée par les deux angles d'inclinaison (`rot_x(tilt_x) · rot_y(tilt_y)`). Le point d'impact vaut `pt = O + t·g` avec `t = −(O·n)/(g·n)`. Si le regard s'éloigne de l'écran (`g·n` proche de 0 ou positif), le dénominateur est borné à −0,01 pour éviter une division par zéro.

5. **Coordonnées dans le plan** `(a, b)` (cm), puis affine vers la fenêtre : `x = s0·a + s1·b + s2`, `y = s3·a + s4·b + s5`.

### 6.8 Ajustement : moindres carrés non linéaires robustes

`GeoGazeModel.fit` :

1. **Départ** : correction des angles nulle, puis l'affine est estimée par moindres carrés linéaires pondérés, ce qui donne un premier point de départ cohérent ;
2. **Résidus** : pour chaque échantillon, l'écart prédiction − cible est divisé par `FIT_SIGMA = 0,03` (3 % de la fenêtre, le bruit typique) puis passé dans une **perte soft-L1** :

$$
\rho(r) = 2\left(\sqrt{1 + r^2} - 1\right)
$$

   Cette perte est quadratique pour les petites erreurs et linéaire pour les grandes : un échantillon aberrant ne tire pas tout le modèle ;
3. **A priori** : un résidu `p / PRIOR_SIGMA` est ajouté pour chaque paramètre de correction, d'inclinaison et de focale. Ces paramètres restent ainsi proches de 0 tant que les données ne les justifient pas. L'affine n'a pas d'a priori ;
4. **Levenberg-Marquardt** maison (`levenberg_marquardt`) : jacobienne par différences finies, amortissement de Marquardt sur la diagonale, 60 itérations au plus. Le facteur μ est multiplié par 4 tant que le coût ne baisse pas et divisé par 3 après chaque succès.

### 6.9 Calibration v2 (`Calibration3D`)

Elle se fait en deux phases, suivies d'un contrôle de dérive :

| Phase | Cibles | Stabilisation | Collecte | Minimum d'échantillons | Consigne |
| --- | --- | --- | --- | --- | --- |
| Tête fixe | 16 (grille 4×4, ordre aléatoire) | 0,8 s | 2,0 s | 15 | « Fixe le point, tête immobile » ; sur `avance.calibration_plisser` cibles (3) : « … et plisse légèrement les yeux » |
| Tête en mouvement | 3 : (0,5 ; 0,5), (0,25 ; 0,3), (0,75 ; 0,7) | 1,0 s | 4,5 s | 30 | « Garde les yeux sur le point et… » (consigne qui alterne, voir ci-dessous) |
| Contrôle de dérive | pause de 10 s, puis 3 : (0,5 ; 0,5), (0,25 ; 0,8), (0,75 ; 0,8) | 0,8 s | 1,5 s | 10 | « Détends-toi et regarde l'écran normalement » (pause) |

Durée totale : environ 61 s pour les deux phases, plus 17 s de contrôle (désactivable : `controle_calibration=False`).

**Guidage de la phase 2.** L'interface a besoin de savoir si la tête bouge assez. Dès la première cible « tête », le tracker construit un modèle de tête provisoire avec les cibles fixes déjà collectées et mesure, image par image, la pose de la tête. `calibration_state()` expose alors (7ᵉ élément, clé `jauges`) l'amplitude déjà atteinte sur la cible en cours, en écart-type de yaw, de pitch (°) et de distance (cm), à comparer à `CAL_HEAD_MIN_SD_DEG` (2°) et `CAL_HEAD_MIN_SD_CM` (0,5 cm), seuils de `defauts_mouvement`. L'interface dessine trois petites jauges sous la cible, qui se remplissent jusqu'au seuil. `calibration_hint` alterne toutes les 1,5 s entre « tourne la tête à gauche et à droite », « lève et baisse la tête » et « avance et recule la tête ».

Comme en v1, une cible ratée est recommencée jusqu'à 2 fois, puis ignorée.

Particularité : la v2 garde les **landmarks bruts** de chaque échantillon, et non des mesures. Le modèle de tête n'existe pas encore pendant la calibration ; il est construit à la fin à partir de toutes les images, puis chaque échantillon est remesuré avec lui.

`Calibration3D.fit(cam)` :

1. vérifie qu'il y a au moins 10 cibles fixes validées ;
2. construit le `HeadModel` et calcule `observe` pour chaque échantillon ;
3. rejette les aberrants des cibles fixes : angles θ, φ à plus de 3,5 MAD de la médiane de la cible (plancher 0,003 rad). Cela élimine les clignements partiels et les saccades ;
4. pondère : chaque cible pèse au total 1, ou 3 pour une cible « tête en mouvement » (`HEAD_GROUP_WEIGHT`), puis les poids sont normalisés à une moyenne de 1 ;
5. ajuste le `GeoGazeModel` ;
6. calcule trois erreurs, affichées en pixels (comme la v1) : entraînement (cibles fixes), **LOPO** (chaque cible fixe retirée tour à tour, 3 itérations de réajustement à partir du modèle complet) et « tête en mouvement » ;
7. vérifie que la consigne a été suivie (`defauts_mouvement`), à partir des écarts-types intra-cible du yaw, du pitch et de la distance que `fit` renvoie maintenant (`bouge`) :
   - phase 1 : yaw ou pitch au-dessus de `CAL_FIX_MAX_SD` (1,5°) ⇒ « la tête a bougé pendant les points fixes » ;
   - phase 2 : yaw ou pitch sous `CAL_HEAD_MIN_SD_DEG` (2°), ou distance sous `CAL_HEAD_MIN_SD_CM` (0,5 cm) ⇒ « la tête n'a pas assez bougé sur les derniers points ».

   - ouverture des yeux (`defauts_ouverture`, seulement si des cibles à plisser étaient demandées) : écart-type relatif de `ap` sous `CAL_AP_MIN_CV` (0,04) ⇒ « l'ouverture des yeux a trop peu varié ».

   En cas de défaut, la calibration est **gardée**, mais `calibration_a_refaire` passe à vrai, le statut contient « ATTENTION » et le message conseille de recommencer. Comme en v1, on ne refuse pas : une v2 calibrée tête fixe reste exacte tant que la tête ne bouge pas (132 px au banc du 9/12), mais elle amplifie les mouvements de tête (215 px/° en yaw).

**Contrôle de dérive (`ControleDerive`).** La validation croisée ne voit pas ce qui se passe *après* la calibration (le 16/12, erreur validée de 1,0° et regard décalé de 5° trente secondes plus tard : paupières qui se relâchent, posture). Une fois le modèle ajusté, installé et sauvegardé, le tracker laisse donc 10 s à l'utilisateur pour se détendre, puis lui présente trois cibles de contrôle. Elles sont prédites avec le modèle ajusté et **ne servent pas à l'ajustement**. Le biais moyen est la moyenne, sur les cibles, de (prédiction − cible). Si sa norme dépasse 1,5° (quand la taille physique de l'écran et la distance sont connues, comme pour `texte_erreur`), ou sinon 7 % de la hauteur de la fenêtre, la calibration est **gardée et sauvegardée**, mais `calibration_a_refaire` passe à vrai avec le message « le regard s'est décalé depuis la calibration (… px vers le haut/bas…) – recommence (C) ». `controle_calibration` contient `biais_px`, `norme_px`, `seuil_px`, `depasse` et `en_pixels` (faux si la taille de la fenêtre est inconnue : les valeurs sont alors des fractions de la fenêtre). Échap pendant le contrôle (pause comprise) garde le modèle ajusté, sans résultat de contrôle. Pendant le contrôle, `calibrating` reste vrai et la recalibration au clic est inactive.

**Échantillons.** À la fin de l'ajustement, le tracker garde de quoi réajuster le modèle hors ligne (`echantillons_calibration()`) : landmarks utiles (points rigides, yeux, iris), `bv` (la valeur réellement utilisée), cible, groupe, type (`fix`/`head`), `yaw`, `pitch`, `dist` (pose mesurée avec le modèle final) et `ap` (ouverture des yeux), plus la taille de l'image et le rapport focale/largeur.

La phase « tête en mouvement » est essentielle. Tête immobile, plusieurs paramètres ne se distinguent pas : le gain réel des angles d'œil et l'échelle de distance donnent le même point à l'écran. Faire bouger la tête en gardant les yeux sur la cible sépare ces effets. À l'inverse, bouger la tête pendant les 16 cibles fixes dégrade l'exactitude (banc du 9/12 : décalage vertical constant de ≈ 200 px).

### 6.10 Recalibration continue au clic

Chaque clic sur une case est l'occasion d'apprendre : on sait à peu près ce que l'utilisateur regardait pendant les instants qui précèdent le clic. Le mécanisme a deux parties.

**Côté boucle principale** ([src/eyetracker/main.py](../src/eyetracker/main.py), trackers v1 et v2) : quand un bouton est déclenché (et que `recalibration_clic` est actif, que le tracker est calibré et qu'il propose `add_calibration_point`, c.-à-d. hors mode souris), la cible donnée au tracker est un mélange du centre de la case et de la position du regard au moment du clic :

$$
\text{cible} = a \cdot \text{centre de la case} + (1 - a) \cdot \text{regard}, \qquad a = \texttt{recalibration\_part\_centre}
$$

Avec `a = 1`, on suppose que l'utilisateur visait exactement le centre ; avec `a = 0`, on ne corrige rien.

Le point reçoit un **poids** (`poids_recalibration(regard, case)`) qui dépend de l'écart entre le regard au moment du clic et le centre de la case, mesuré en fraction de la demi-case (le plus grand des deux axes) : poids 1 jusqu'à `RECAL_ECART_PLEIN` (0,5), 0 au-delà de `RECAL_ECART_MAX` (0,9), linéaire entre les deux. Un poids nul n'envoie aucun point. Raison : un regard au bord de la case est souvent un clic dans la **mauvaise** case, et donner au tracker le centre de cette case renforcerait l'erreur. La recalibration au clic ne peut corriger que des erreurs inférieures à une demi-case. La valeur 0,65 du fichier de config est un compromis : on ne vise jamais exactement le centre d'un grand bouton. Le centre considéré est le centre géométrique de la case (`rect.center`, pas celui du texte, décalé en haut par l'en-tête et la zone morte) ; l'interface le montre par une croix discrète dessinée sous le contenu de chaque case (`Rendu._repere_centre`, option `afficher_centres`), seulement quand la recalibration au clic est active.

**Côté tracker v1** : voir [5.4](#54-recalibration-continue-v1-add_calibration_point).

**Côté tracker v2** (`add_calibration_point`) :

1. Le tracker garde en permanence les 300 dernières mesures dans `_recent`, soit environ 10 s : `(instant, observation 3D (avec `ap`), bv)`.
2. Au clic, il prend les mesures des `recalibration_fenetre` secondes (0,4 s) qui précèdent l'instant du clic. Il en faut au moins 3. Comme la fixation dure `duree_clic` (2 s), ces images sont bien prises pendant que l'œil était posé sur le bouton.
3. Le point `(observations, cible − offset)` est ajouté à une **fenêtre glissante** de `recalibration_points_max` points (20). L'offset de recentrage est retiré, parce que le modèle prédit le regard avant recentrage.
4. `_refit_recal` réajuste **seulement 4 paramètres** (`RECAL_PARAMS = [6, 13, 7, 15]`) : l'offset de θ, l'offset de φ, le gain de θ et le gain de φ. Ces corrections portent sur les angles œil/tête : elles restent donc valables quand la tête bouge, contrairement à un simple décalage du curseur.
5. Poids d'un point d'âge `k` (0 = le plus récent) : `poids du clic × recalibration_poids × recalibration_oubli^k`, réparti entre ses images. **Mise en place :** un point ajouté moins de `recal_mise_en_place_s` secondes après la fin de la calibration (ou après `load_calibration`) a son poids de clic multiplié par `recal_mise_en_place_facteur`, parce que le regard se décale surtout pendant la première minute (§ 14). Par défaut (0 s, facteur 1), rien ne change. Ce sont deux paramètres du constructeur ; la configuration ne les passe pas encore. Les vieux clics s'effacent exponentiellement.
6. La calibration (C) reste l'**ancre** : elle n'est pas réajustée, et un a priori `δ / RECAL_SIGMA` (0,15 rad pour les offsets, 0,2 pour les gains) ramène la correction vers 0. Quelques clics mal placés ne peuvent donc pas détruire la calibration.
7. Levenberg-Marquardt en 15 itérations au plus, en repartant de la correction précédente. Le nouveau modèle vaut `paramètres de base + δ`.

`R` (reset) et une nouvelle calibration effacent tous les points de recalibration (`_clear_recal`).

### 6.11 Sauvegarde de la calibration

Le fichier v2 contient la forme de la tête, les centres des globes, le rapport `focale / largeur`, les paramètres du modèle de base (sans la recalibration au clic), l'ouverture de référence `ap_ref` (§ 6.7) et `bv_index` (indice de la feature lue comme `bv`, 3). Un fichier sans cette clé date d'avant la correction de l'entrée `bv` (la v2 lisait alors `fl`), un fichier sans `ap_ref` date d'avant le terme d'ouverture : ils sont refusés avec « Calibration d'une autre version : ignorée », sans toucher aux calibrations v1. Au rechargement, la caméra est recréée si aucune image n'a encore été lue. Le mécanisme (automatique, commun aux deux trackers) est décrit au § 7 « Sauvegarde de la calibration ».

### 6.12 Avant la calibration

Tant qu'il n'y a pas de modèle, la v2 utilise le `fallback_gaze` de la v1 : le curseur bouge à peu près dans la bonne direction, ce qui suffit pour s'installer.

### 6.13 Modèles de regard préentraînés (`regard/`, `--modele`)

Variante de la v2 où la direction des yeux ne vient plus du centre de l'iris projeté sur une sphère (§ 6.6), mais d'un réseau de neurones « appearance-based » qui lit l'image du visage. Tout le reste est celui de la v2. Arbitrage, chiffres et licences : [modeles_regard.md](modeles_regard.md).

- **Estimateur** (`regard/estimateurs.py`) : `estimer(Visage)` renvoie le regard, vecteur unitaire dans le repère caméra. `Visage` porte l'image, les landmarks, la caméra et la pose de la tête (`HeadModel.pose`). Chaque modèle est décrit par une `Spec` (prétraitement, sortie, licences) dans le registre `MODELES`. Deux prétraitements : la **normalisation** du visage (caméra virtuelle qui vise le centre du visage, sans roulis ; ETH-XGaze, GazeTR, MPIIFaceGaze, `geometrie.normaliser`) ou le **recadrage** de la boîte du visage (L2CS-Net et MobileGaze, entraînés sur Gaze360). Les poids sont des fichiers ONNX exécutés par onnxruntime, 2 fils de calcul.
- **Tracker** (`regard/tracker.py`, `GazeTrackerModele`, sous-classe de `utils_v2.GazeTracker`) : à chaque image, le regard estimé est ajouté **comme une ligne de plus aux landmarks** (`completer_landmarks`). Le modèle de tête `TeteRegard` remplace alors, dans l'observation, les angles (θ, φ) de l'iris par ceux du réseau, exprimés dans le repère de la tête (`geometrie.angles_tete`). Avec `:hybride`, seul φ (vertical) vient du réseau. La calibration de la v2, qui ne garde que les landmarks des images, retrouve ainsi le regard du réseau quand elle construit le modèle de tête définitif. Avant toute calibration, la pose nécessaire à la normalisation vient d'un modèle de tête provisoire construit sur les 30 premières images.
- **Calibration** (`CalibrationRegard`) : grille 3 × 3 de cibles fixes puis les cibles « tête en mouvement » (≈ 45 s, plus le contrôle de dérive). L'ajustement est **court** (`regard/calibration.ajuster_court`) : transformation affine plan de l'écran → fenêtre, et offset et gain des deux angles, ramenés vers 0 (10 paramètres). Les termes quadratiques, `bv`, l'ouverture des yeux, l'inclinaison de l'écran et la focale restent à 0. La recalibration au clic, le contrôle de dérive et le filtre sont ceux de la v2.
- **Fichier de calibration** : `calibration_regard_<nom>_<fusion>.npz`, de version `regard-<nom>-<fusion>`. Une calibration v2 n'est pas relue par ce tracker, ni l'inverse.
- **Réseau une image sur N** (`avance.modele_une_image_sur`, 1 par défaut, réglable à chaud) : `completer_landmarks` ne lance l'estimateur que sur une image avec visage sur N ; les autres reçoivent la dernière estimation du réseau (repère caméra, la pose de la tête restant celle de l'image) avec `:modele` ou `:hybride`, une ligne NaN avec `:fusion`, où la v2 assure ces images. Le découpage dépend d'un compteur d'images avec visage (`_images_visage`), remis à zéro seulement à la création du tracker : un rejeu du même tracker sur la même vidéo lance le réseau sur les mêmes images.
- **Fusion `:fusion`** (`regard/fusion.py`, `ModeleFusion`, `CalibrationFusion`). Le modèle de tête garde les angles de l'iris et y **ajoute** ceux du réseau : `obs["ang"]` a 4 colonnes (θ, φ de l'iris, puis du réseau, NaN sans réseau) ; une image sans réseau reste exploitable. La calibration (mêmes cibles) ajuste **deux** modèles courts, un par source (`ajuster_court` ; la source réseau sans `bv` ni ouverture des yeux, comme `:modele`), puis apprend la fiabilité de chacune, par axe, en fraction de la fenêtre : erreur **systématique** `sys` (validation croisée par cible : chaque cible exclue de l'ajustement à son tour, erreur moyenne de ses images) et **bruit** d'image (écart-type robuste, 1,4826 × MAD, des images autour de la moyenne de leur cible). Les `sys` sont rétrécis vers leur moyenne quadratique commune (5 cibles fictives, `fusion.POIDS_A_PRIORI`) : 9 cibles ne donnent une variance qu'à ± 50 % près. Les réajustements rapides de la validation croisée de `Calibration3D.fit` gardent les écarts-types de l'ajustement complet. En usage, `GazeTrackerModele.predire` passe les points des deux sources à `fusion.FiltreFusion` :
  - **fixation par fixation** : depuis la dernière saccade, une moyenne à oubli exponentiel par source (`TAU_FIXATION` = 0,5 s) et son nombre effectif d'images n ; regard = moyenne des deux pondérée par l'inverse de sys² + bruit²/n, par axe. Le bruit se moyenne, pas l'erreur systématique : le réseau lancé une image sur N garde presque tout son poids ;
  - **saccade** : mesure à plus de 4 écarts-types (norme sur 2 axes) de la moyenne de sa source. Le réseau décide quand il est là (si seule la v2 saute, l'image de la v2 est ignorée) ; sur une image sans réseau, un saut de la v2 doit être confirmé par l'image suivante (une image de retard), ce qui écarte les mesures aberrantes isolées de l'iris. Une mesure qui ne saute pas est bornée à 2,5 écarts-types de sa moyenne ;
  - **désaccord** : si les moyennes des deux sources s'écartent de plus de 2,5 écarts-types attendus, la variance de la v2 est gonflée d'autant pour la fixation (queue lourde) ;
  - **biais lent de la v2** : moyenne lente (`TAU_BIAIS` = 20 s) de l'écart v2 − réseau, retirée de la v2 au-delà de son propre bruit (zone morte d'un écart-type) : le réseau corrige la dérive verticale de la v2.

  Le filtre de fusion passe avant le recentrage, le tampon d'une image et le One Euro de la v2 (inchangés). Il est remis à zéro (biais gardé) avec les filtres, et recréé quand le modèle change (calibration, recalibration au clic). La **recalibration au clic** corrige les deux sources, chacune sur ses propres angles (`utils_v2.ajuster_recalage`, mêmes 4 paramètres). Le **contrôle de dérive** et l'erreur de calibration utilisent la fusion image par image (`fusion.fusion_statique`, même règle sans mémoire). Le **fichier de calibration** ajoute `params_modele`, `sys_v2`, `sys_modele`, `bruit_v2`, `bruit_modele` ; version `regard-<nom>-fusion`. `tracker.sources_regard` donne, pour la dernière image, (instant, point v2, point réseau ou None, poids de la v2 par axe) : de quoi tracer les deux sources au banc. Coût du filtre : ≈ 50 µs par image en Python. Banc et résultats : [fusion_v2_modele_2026-12-18.md](fusion_v2_modele_2026-12-18.md).
- **Points d'extension de la v2** utilisés : `GazeTracker.completer_landmarks`, `nouvelle_calibration`, `classe_tete`, `VERSION_CALIBRATION`, `predire` (regard brut d'une image), `_ajuster_recal` (recalibration au clic), `_tableaux_calibration` et `_modele_sauvegarde` (sauvegarde), et `Calibration3D.classe_tete`, `min_points`, `ajuster`. Ils ne changent rien au comportement de la v2. Le filtre des images aberrantes de la calibration ne regarde que les deux premières colonnes de `obs["ang"]` (angles de l'iris).
- **Préparation des poids** (`eyetracker-regard preparer NOM`, environnement séparé avec l'extra `regard-conversion`) : téléchargement dans `models/regard/telechargements/<source>/` (ignoré par git) après vérification de la taille, lecture en safetensors ou `torch.load(weights_only=True)`, architecture réécrite dans `preparer.py` et chargement strict, export ONNX dans `models/regard/NOM.onnx` avec un `NOM.json` (empreintes, taille, GFLOP). Aucun script des dépôts d'origine n'est exécuté.

---

## 7. Traitements communs : clignements, filtre, recentrage

Ces mécanismes sont identiques dans les deux trackers (`step()`).

### Clignements

Si le score de clignement dépasse `seuil_clignement` (0,6), l'image est jetée **et** les 0,15 s suivantes aussi (`BLINK_HOLD_S`), le temps que la paupière remonte. Sans cela, chaque clignement ferait sauter le curseur vers le bas. Pendant la calibration, ces images ne sont pas collectées.

`debut_clignement(score, précédent, seuil)` détecte aussi le **début** d'un clignement : une montée du score de plus de `BLINK_MONTEE` (0,2) en une image, jusqu'au-dessus de `BLINK_MONTEE_PART` × seuil (0,3). L'image est alors jetée, sans déclencher le gel de 0,15 s.

**Images voisines.** Autour de chaque image n reconnue comme clignement, les images n−1 et n+1 sont jetées elles aussi, pour ne fausser ni les mesures ni le filtre :

- **n+1** : l'image qui suit un clignement (seuil ou montée) n'est pas exploitable (`_clign_prec`), même sans gel de 0,15 s ;
- **n−1** : en usage, c'est le tampon de `SortieRegard` (ci-dessous) qui la jette. Pendant la calibration et le contrôle de dérive (v2), `utils.TamponClignement` fait de même : chaque échantillon n'est remis à `Calibration` / `Calibration3D` / `ControleDerive` qu'à l'image suivante, avec son propre instant de capture, et il est jeté si cette image suivante est un clignement. La calibration a donc elle aussi une image de retard, sans effet visible.

### Sortie du regard (`SortieRegard`)

Le banc du 9/12/2026 a montré que 23 coupures sur 33 étaient précédées d'une image aberrante (saut de plus de 300 px) : la paupière qui commence à se fermer fausse déjà l'iris sans que le score atteigne le seuil. Le filtre absorbait cette image, et le curseur restait décalé 300 à 400 ms après le clignement. `utils.SortieRegard`, commun aux deux trackers, traite chaque prédiction (après l'offset) :

1. **Tampon d'une image** : une mesure n'est sortie qu'à l'arrivée de l'image suivante. Si celle-ci montre un clignement (ou un début de clignement), la mesure en attente est jetée.
2. **Sauts impossibles** : une image qui sort de l'écran de plus de `HORS_ECRAN_MARGE` (15 % de la fenêtre) **et** qui est à plus de `SAUT_MAX` (0,25 de la fenêtre) de l'image sortie avant elle n'est gardée que si la suivante la confirme (moins de `SAUT_MAX` entre les deux). Après une coupure, la première image doit toujours être confirmée par la suivante. Une vraie saccade d'un coin à l'autre de l'écran reste acceptée, puisqu'elle ne sort pas de l'écran.
3. **Filtre remis à zéro** : si plus de `COUPURE_RESET_S` (0,1 s) séparent deux images sorties, le filtre One Euro repart de la nouvelle position au lieu de traîner l'ancienne.

Prix : une image de retard (≈ 40 ms à 25 images/s). Un pic de 2 ou 3 images n'est pas retiré ; c'est la tolérance de sortie du `Selecteur` (§ 8.1) qui l'absorbe.

Attributs exposés par les deux trackers :

- `t_capture` : instant (`time.monotonic`) de capture de l'image dont vient `gaze`. Avec le tampon, c'est l'image précédente. `None` au départ et après une calibration, un recentrage, un reset ou un chargement. L'instant d'affichage moins `t_capture` donne le retard total du pipeline (mesuré par le banc) ;
- `now` garde son sens : instant juste après `cap.read()` de l'image du tour. `last_valid == now` quand un regard sort à ce tour ;
- `raw_hist[-1]` : regard brut (sans offset) de l'image sortie.

### Filtre One Euro

Chaque coordonnée (x, y) passe dans un **filtre One Euro** (Casiez et al., 2012), c'est-à-dire un passe-bas dont la fréquence de coupure augmente avec la vitesse :

$$
f_c = f_{\min} + \beta\, |\hat{\dot x}|, \qquad \alpha = \frac{1}{1 + \tau/\Delta t}, \quad \tau = \frac{1}{2\pi f_c}, \qquad \hat x_t = \alpha x_t + (1 - \alpha)\hat x_{t-1}
$$

- Regard fixe : vitesse faible ⇒ coupure basse (`filtre_stabilite`, 0,6 Hz) ⇒ curseur très stable.
- Saccade : vitesse forte ⇒ coupure haute (× `filtre_reactivite`, β = 3) ⇒ peu de retard.
- La vitesse elle-même est lissée avec une coupure fixe de 1 Hz.

Les filtres sont réinitialisés après une calibration, un recentrage, un reset ou une coupure de plus de 0,1 s (ci-dessus). `tracker.filters` désigne les filtres de `SortieRegard`, donc le réglage à chaud de `filtre_stabilite` et `filtre_reactivite` fonctionne toujours.

**Coupure verticale séparée.** Le bruit en y est plus lent et 2 à 3 fois plus grand qu'en x (paupières). `filtre_stabilite_vertical` (0 par défaut = comme `filtre_stabilite`) fixe la `min_cutoff` du filtre de l'axe y seul (`SortieRegard(min_cutoff_y=…)`, `filters[1]`). Le v1 la reçoit par son constructeur (`min_cutoff_y`). Le v2 construit sa `SortieRegard` sans ce paramètre : `main.appliquer_au_tracker` règle `filters[1].min_cutoff` au lancement, puis à chaque rechargement à chaud. Une valeur plus basse que `filtre_stabilite` lisse plus le vertical, au prix d'un peu de retard en y.

### Recentrage (touche Espace)

Le tracker garde les 20 dernières prédictions brutes (`raw_hist`). Au recentrage, l'offset devient `0,5 − moyenne(raw_hist)` : l'endroit regardé à ce moment-là devient le centre de la fenêtre. L'offset est ajouté à toutes les prédictions suivantes.

### Fraîcheur du regard

`gaze_fresh(max_age)` renvoie `True` si la dernière mesure exploitable date de moins de `max_age` secondes. La boucle principale l'appelle avec `delai_perte_regard` (0,5 s). Au-delà, le curseur devient gris (« perdu ») et aucune case n'est visée.

### Mode safe (regard hors de l'écran)

Avant d'être borné à 0..1, le regard est comparé à une zone égale à l'écran agrandi à `zone_safe` % (110 % par défaut, soit 5 % de marge de chaque côté, autour du centre). `ModeSafe.update` (dans `main.py`) :

- dès que le regard sort de cette zone, aucune case n'est visée (sinon le regard borné tomberait sur une bande de défilement ou une case du bord) ;
- s'il reste dehors `delai_safe` secondes (0,3 s), le mode safe s'active : le chrono de fixation est remis à zéro et l'écran est voilé avec le message « Mode safe » (`Rendu.dessiner_safe`, dessiné une seule fois) ;
- dès que le regard revient dans la zone, le mode se désactive et l'interface est redessinée ; la fixation repart de zéro.

`mode_safe: non` désactive ce comportement. Un pic isolé (clignement non détecté) ne voile pas l'écran : il est le plus souvent rejeté par `SortieRegard`, et sinon il dure moins que `delai_safe`. Il n'annule pas non plus la fixation en cours, grâce à la tolérance de sortie du `Selecteur`.

### Mode safe par les yeux (yeux fermés)

Pour se reposer sans rien déclencher, l'utilisateur ferme les deux yeux. Les deux trackers exposent `tracker.paupieres` = (gauche, droite), les scores de fermeture de chaque paupière (blendshapes `eyeBlinkLeft` / `eyeBlinkRight`, lus par `utils.scores_paupieres`), ou `None` sans visage. `TrackerSouris` et le tracker simulé du banc valent toujours `None`. `VerrouYeux.update` (dans `main.py`) :

- un œil est fermé quand son score dépasse `seuil_clignement` ;
- les deux yeux fermés pendant `delai_yeux_fermes` secondes (3 s) : le mode safe s'active. L'écran est voilé avec la consigne de sortie (`Rendu.dessiner_safe(yeux=True)`), et rouvrir les yeux ne suffit pas à en sortir. Un clignement ordinaire est bien plus court, et une fermeture interrompue repart de zéro ;
- pour en sortir : **deux clins d'œil du même œil** en moins de `fenetre_clins` secondes (3 s, du début du premier à la fin du second). Un clin d'œil, c'est cet œil qui se ferme puis se rouvre en moins de `CLIN_MAX_S` (1 s), alors que l'autre reste ouvert tout du long. Si l'autre œil se ferme aussi, c'est un clignement ordinaire, et il ne compte pas. Deux clins d'yeux différents ne comptent pas non plus ;
- un visage perdu interrompt la fermeture ou le clin en cours, sans changer l'état ; le verrou est remis à zéro pendant une calibration.

Ce verrou est testé avant le mode safe par le regard, et il est prioritaire sur lui. `safe_yeux_fermes: non` le désactive.

### Qualité du suivi (`tracker.qualite`)

À chaque image, les deux trackers posent un diagnostic (`utils.diagnostic`) et l'exposent dans `tracker.qualite` : `None` si tout va bien, sinon un texte court, par ordre de priorité :

| Texte | Condition (constantes de `utils.py`) |
| --- | --- |
| « Lumière faible » / « Trop de lumière » | luminosité moyenne hors de [`LUMIERE_MIN`, `LUMIERE_MAX`] = [45, 225] (sur 255) |
| « Visage perdu » | MediaPipe ne trouve aucun visage exploitable |
| « Tête trop tournée » | lacet ou tangage au-delà de `QUALITE_PART_TETE` = 80 % de l'angle où la mesure est rejetée (v1 : 40° / 35°, v2 : 50°) ; l'alerte arrive donc juste **avant** la perte du suivi |
| « Regard instable » | (calibré seulement) médiane des sauts du regard brut d'une image à l'autre, sur les 10 dernières mesures, au-dessus de 5 % de la fenêtre ; la médiane ignore les saccades, brèves |

- **Luminosité** (`luminosite`) : l'image est réduite à 64×48 et passée en niveaux de gris ; on fait la moyenne sur la boîte englobante des landmarks du visage (un contre-jour donne donc « Lumière faible » même si le fond est clair), ou sur toute l'image quand il n'y a pas de visage. Elle est mesurée avant les annotations de debug ; la vignette caméra (touche D) l'affiche (`lum`).
- **Stabilisation** (`Qualite`) : un diagnostic n'est adopté qu'après `QUALITE_DELAI_S` = 0,6 s sans changement, et l'alerte ne disparaît qu'après 0,6 s sans problème. Un clignement ou une perte d'une fraction de seconde ne fait donc rien clignoter.
- L'interface l'affiche dans l'en-tête, à droite (pastille et texte de la couleur `alerte` du thème, à gauche du statut « Non calibré »), et la console l'écrit à chaque changement (`[SUIVI] ...`). `TrackerSouris` a toujours `qualite = None`.

### Sauvegarde de la calibration

Avec `avance.sauvegarder_calibration: oui` (défaut), `main.py` passe au tracker le fichier `calibration/calibration_v1.npz` (ou `_v2` avec `--v2`, `main.fichier_calibration`) :

- **après chaque calibration réussie**, le tracker l'écrit (`ecrire_calibration` : fichier temporaire puis `os.replace`, donc jamais de fichier à moitié écrit). Une calibration échouée ou annulée ne touche pas au fichier. Les points de recalibration au clic ne sont pas sauvegardés : seule la calibration (C) l'est ;
- **au lancement**, `charger_calibration` appelle `tracker.load_calibration(fichier)` **avant** `tracker.start()` : le modèle est installé tout de suite, l'interface ne passe pas par « Non calibré ». Le message « Calibration rechargée » s'affiche ;
- **touche R** : la calibration est oubliée **et le fichier effacé** (`supprimer_calibration`), sinon elle reviendrait au lancement suivant. R ne recharge jamais l'ancienne calibration.

Le `.npz` contient, en plus des tableaux du modèle (v1 : `lam`, `mu`, `sd`, `ym`, `w` de `GazeModel.parametres()` ; v2 : § 6.11), un numéro de format (`CALIBRATION_FORMAT`), la version du tracker, l'index de la caméra, la résolution réellement obtenue (`tracker.resolution`) et le mode du centre d'iris (`iris_ellipse`, § 4.4). `lire_calibration` lève `ErreurCalibration` (son message est affiché à l'écran, et l'on continue non calibré) si le fichier est illisible ou tronqué (« Calibration illisible : ignorée »), s'il vient d'une autre version du tracker ou d'un autre format, ou si les tableaux n'ont pas la bonne taille (« Calibration d'une autre version : ignorée »), ou s'il a été fait avec une autre caméra ou une autre résolution (« Calibration d'une autre caméra : ignorée »), ou dans l'autre mode du centre d'iris (« Calibration faite avec un autre centre d'iris (iris_ellipse) : ignorée »). Un fichier ignoré n'est pas effacé ; il sera remplacé à la prochaine calibration réussie.

---

## 8. Boucle principale (`main.py`)

### 8.1 Classes de soutien

**`Navigation`** : une **pile** de `[menu, page]`.

- Au départ : `[["principal", 0]]`.
- `ouvrir(m)` empile, `retour()` dépile (sans jamais vider la pile), `accueil()` ne garde que le menu principal.
- Un menu est découpé en pages de `lignes × colonnes` boutons. `boutons()` renvoie la page courante, complétée par des `None` (cases vides).
- `defiler(±1)` change de page de façon **circulaire** (après la dernière page, on revient à la première).
- `fil()` construit le fil d'Ariane affiché en haut : `Accueil › Raccourcis › Navigateur`.

**`Selecteur`** : le chrono de fixation.

- `update(cible, now, duree, repeter)` : si le regard reste `duree` secondes sur la même cible, la fonction renvoie `True` (clic).
- **Tolérance de sortie** (`Selecteur(grace=...)`, réglage `reglages.tolerance_sortie`, 0,2 s ; `GRACE_SORTIE`) : une sortie de la cible plus brève ne remet pas le chrono à zéro. Le temps passé dehors compte, mais le clic exige que le regard soit revenu sur la cible, et l'anneau est vide pendant la sortie. Une vraie sortie passe à la nouvelle cible, dont le chrono part de l'instant où le regard y est arrivé : la tolérance ne retarde donc pas le clic suivant. Elle ne s'applique qu'aux cibles déclenchables (quitter la zone morte ou une case vide est immédiat), et une sortie brève ne débloque pas une cible déjà déclenchée (pas de double clic sur un clignement). Au banc du 9/12, un pic de 0,1 s avait annulé 1,9 s de fixation sur 2 s. `grace=0` redonne l'ancien comportement.

- **Position médiane de la fixation** (`fixation.py`, classe `Fixation`, réglage `avance.fixation_mediane`, désactivé par défaut) : pour un clic par fixation, seule compte la position moyenne du regard posé sur le bouton. Le module est pur : il reçoit les échantillons un par un `(t, x, y)` et tient à jour la fixation en cours (`en_fixation`, `debut`, `duree`, `position`). Deux détecteurs au choix (`avance.fixation_methode`) : `idt`, par défaut (un échantillon est un mouvement s'il s'écarte de la médiane de plus de `fixation_dispersion` / 2, dispersion 0,1 largeur d'écran), et `ivt` (un échantillon est un mouvement si sa vitesse par rapport au dernier échantillon retenu dépasse `fixation_vitesse`, 1 largeur d'écran par seconde). `idt` est le défaut parce que le regard brut, à 30 images/s, a une vitesse image à image très bruitée. Les seuils sont en **largeurs d'écran** sur les deux axes (y est mis à l'échelle de la largeur) : ils ne dépendent ni de la résolution ni du rapport largeur / hauteur ; un écran de 30 à 50 cm vu à 45-60 cm fait environ 35 à 50° de large. Un échantillon isolé en mouvement (pic, clignement mal filtré) est ignoré ; deux consécutifs confirment une saccade et la fixation repart de zéro sur le dernier. Un trou de données de plus de 0,3 s (`trou_max`) remet tout à zéro. La position est la médiane par axe des échantillons des 1,5 dernières secondes (`fenetre_max`), après rejet des aberrants : on retire les échantillons dont l'écart à la médiane dépasse 2,5 fois le MAD des écarts (`rejet`), puis on recalcule la médiane. Elle n'existe qu'après `fixation_duree_min` (0,15 s) de fixation. Dans la boucle, `main.Visee` alimente le détecteur avec le **regard brut** du tracker (`tracker.regard_brut` : instant de capture et regard avant le filtre One Euro, qui étale les saccades), **une fois par image de caméra** : la boucle d'affichage ne tourne pas au rythme de la caméra, et une image redonnée fausserait la vitesse et la médiane. Avec la souris (`TrackerSouris`, pas d'images), le regard est pris à chaque tour. La médiane remplace le regard filtré pour décider de la case survolée, dès qu'elle existe ; avant (début de fixation, saccade, poursuite), le regard filtré sert comme d'habitude. Le curseur affiché et la recalibration au clic gardent le regard filtré. Le détecteur est remis à zéro en calibration, en mode safe et par le verrou yeux. Le banc rejoue la sélection avec la même `Visee` (`SelectionDirecte`, sur le regard brut enregistré, paramètres dans `session["fixation"]`) et ajoute toujours la variante « avec la position médiane de la fixation » au rejeu (réglages de la session, sinon les valeurs par défaut), ce qui permet de comparer avec et sans.
- Après un clic, la cible est **bloquée** : il faut la quitter puis revenir pour recliquer. Cela évite les clics en rafale.
- Exception : avec `repeter=True` (bandes de défilement), le chrono redémarre aussitôt. En restant sur une bande, on fait défiler une page toutes les `duree_clic` secondes.
- `bloquer()` est appelé après une navigation : le nouveau bouton qui apparaît sous le regard ne doit pas se déclencher tout seul.
- `progression()` renvoie la fraction 0..1 qui sert à dessiner l'anneau.

**`TrackerSouris`** : imite l'API du tracker avec la position de la souris. Il est « calibré » en permanence et `gaze_fresh` vaut `True` tant que la souris est dans la fenêtre. Il sert à tester une configuration sans caméra.

### 8.2 Une itération de la boucle

La boucle tourne tant que `tracker.alive` est vrai (la caméra répond), à `images_par_seconde` (30) grâce à `pygame.time.Clock.tick`.

1. **Événements pygame** : fermeture, redimensionnement (on reconstruit le rendu), touches (section 2).
2. **Commandes du thread actions** : on vide `executeur.vers_interface` :
   - `message` → bulle à l'écran ;
   - `calibrer` → `tracker.start_calibration()` ;
   - `ouvrir` / `retour` / `accueil` → `Navigation`, puis `selecteur.bloquer()`.
3. **Calibration en cours** : on dessine l'écran de calibration et la consigne (`calibration_hint`), on remet le sélecteur à zéro et on passe à l'itération suivante. À la sortie de la calibration, une bulle affiche `tracker.message_calibration` (`message_fin_calibration`) : l'erreur validée en pixels ou le conseil de recommencer (consigne non suivie, erreur élevée), sur plusieurs lignes et pendant 8 s (`DUREE_CONSEIL_S`) dans ce dernier cas. À chaque tour, la boucle renseigne `tracker.taille_ecran` pour que l'erreur s'affiche en pixels.
4. **Regard → pixels** : `tracker.gaze` est borné à [0, 1] puis multiplié par la taille de la fenêtre.
5. **Curseur affiché** : il est lissé par une exponentielle de constante de temps 50 ms (`k = 1 − exp(−dt / 0,05)`), parce que l'écran se rafraîchit plus souvent que la caméra et qu'un curseur qui saute par paliers est désagréable. **La détection, elle, utilise le regard brut** : le lissage d'affichage n'ajoute pas de retard au clic.
6. **Cible et durée** : `rendu.d.zone_at(gx, gy)` donne la zone visée :
   - bande gauche ou droite : durée = `duree_clic`, seulement s'il y a plus d'une page ;
   - case contenant un bouton : durée = `duree_clic` du bouton, sinon le réglage global ; l'anneau prend la couleur du bouton ;
   - zone morte, case vide ou regard perdu : aucune durée, donc rien ne se déclenche.
7. **Clic** (`selecteur.update` renvoie `True`) :
   - un effet « pop » est lancé à l'endroit du regard ;
   - bande : `nav.defiler(±1)` et animation de glissement ;
   - bouton : point de recalibration envoyé au tracker avec son poids (section 6.10 ; aucun si le regard est trop loin du centre de la case), puis `executeur.lancer(bouton.etapes)`. Si le bouton ne fait pas de navigation, une bulle affiche son texte. Avec `retour_apres_action` et un sous-menu ouvert, une action `accueil` est mise en file **après** la séquence (le même thread exécute les deux dans l'ordre).
8. **Dessin** : `rendu.dessiner(...)` avec la case survolée, la progression, le curseur, l'état du regard, le pop, la couleur de l'anneau et la vignette caméra éventuelle. Le statut « Non calibré · touche C » s'affiche en haut à droite tant qu'il n'y a pas de calibration, et l'alerte de qualité du suivi (`tracker.qualite`, § 7) juste à sa gauche.

À la sortie (Échap, fermeture, caméra perdue), le bloc `finally` ferme le tracker (arrêt du thread, libération de la caméra et de MediaPipe) puis pygame.

### 8.3 Tracker v1 / v2 (`--v2`) / modèle de regard (`--modele`)

Par défaut la boucle utilise `utils.GazeTracker` (v1) ; `--v2` sélectionne `utils_v2.GazeTracker` ; `--modele NOM[:hybride]` (ou `--modele=NOM`) sélectionne `regard.tracker.GazeTrackerModele` (§ 6.13), qui se comporte comme la v2 pour la boucle. La consigne de calibration propre à la v2 (`afficher_consigne`) n'est affichée que si le tracker a un `calibration_hint`. Les paramètres de recalibration (dont la mise en place) et `controle_calibration` sont passés aux deux trackers (le v1 ignore `controle_calibration`), et `appliquer_au_tracker` est aussi appelé une fois au lancement pour régler la coupure verticale du v2 ; et le point de recalibration au clic est envoyé dès que le tracker propose `add_calibration_point` (v1 comme v2, pas `TrackerSouris`).

---

## 9. Interface graphique (`interface.py`)

### 9.1 Découpage de l'écran (`Disposition`)

`Disposition` calcule une fois, pour une taille de fenêtre donnée, toutes les zones en pixels. La même géométrie sert au **dessin** et à la **détection du regard**, ce qui garantit qu'on déclenche exactement ce qu'on voit.

```
+--------+------ en-tête : fil d'Ariane · pages · statut ------+--------+
|        |  +-------------------+       +-------------------+  |        |
|        |  |      Case 0       |       |      Case 1       |  |        |
|   <    |  |                   |       |                   |  |   >    |
| bande  |  +-------------------+       +-------------------+  | bande  |
| gauche |                   ( zone morte )                    | droite |
|        |  +-------------------+       +-------------------+  |        |
|        |  |      Case 2       |       |      Case 3       |  |        |
|        |  |                   |       |                   |  |        |
|        |  +-------------------+       +-------------------+  |        |
+--------+---------------------------------------------------+--------+
```

(Grille 2×2. La zone morte est un ovale au centre de l'écran, à cheval sur les quatre cases.)

- **Bandes latérales** : largeur `largeur_bandes` % de la fenêtre ; elles font défiler les pages.
- **Cases** : l'espace restant est divisé en `lignes × colonnes`. Les cases sont numérotées dans le sens de lecture (0, 1, … de gauche à droite puis de haut en bas). La première ligne commence sous l'en-tête (hauteur max(28 px, 6 % de la hauteur)). Une marge de 1,2 % sépare les cases.
- **Zone morte** : un ovale centré de demi-axes `largeur/2` % et `hauteur/2` % de la fenêtre, où le regard ne déclenche rien. C'est là que l'œil se repose. La moitié basse est une ellipse ; la moitié haute est une **super-ellipse** d'exposant `n = 2 + 8 × aplatissement_haut` (0 = ovale, 1 = dessus presque plat) :

$$
\left|\frac{x - c_x}{a}\right|^n + \left|\frac{y - c_y}{b}\right|^n \le 1
$$

`zone_at(x, y)` teste dans cet ordre : zone morte → bande gauche → bande droite → index de la case (indices bornés). Pour la détection, la bande d'en-tête compte comme la première ligne de cases.

`_segment_visible` calcule, pour chaque case, la plus grande portion verticale (sur l'axe central de la case) qui n'est pas cachée par la zone morte. Le texte et l'icône sont centrés dans cette portion et ne passent donc jamais sous l'ovale.

### 9.2 Rendu optimisé pour Raspberry Pi (`Rendu`)

L'objectif est de redessiner le moins possible :

- **Caches** : polices par taille, textes rendus (400 au plus), icônes redimensionnées, surfaces de page complètes (24 au plus), cartes en état « survolée » (48 au plus).
- **Fond statique** (`self.fond`) : page courante, en-tête, bandes, zone morte. Il n'est reconstruit que si la clé `(menu, page, nombre de pages, fil, statut, qualité)` change. L'alerte de qualité étant stabilisée par le tracker (0,6 s), elle ne provoque que de rares redessins complets.
- **Rectangles sales** : à chaque image, on recopie le fond seulement sur les rectangles modifiés à l'image précédente (`self.sales`), on dessine les éléments mobiles (carte survolée, anneau, pop, bulle, vignette, curseur), et `pygame.display.update(rects)` n'envoie à l'écran que ces rectangles. Un `flip()` complet n'a lieu que si tout a changé.
- **`construire(ecran)`** recalcule la disposition, les tailles (rayon des coins, anneau, texte) et les sprites. Il est appelé au démarrage et à chaque changement de taille de fenêtre.

### 9.3 Éléments visuels

| Élément | Comment il est fait |
| --- | --- |
| Carte | Rectangle arrondi. La couleur du bouton est mélangée à 30 % au fond de la carte ; au survol, la couleur d'accent (ou celle du bouton) est mélangée à 18 % et un contour épais apparaît. Le bouton Retour a un fond plus discret. |
| Texte d'une carte | Coupé en lignes au mot près (`_couper`, avec `\n` respecté) ; la taille est réduite de 15 % jusqu'à 6 fois pour que tout tienne. |
| Bande | Chevron anti-aliasé ; trois états pré-rendus : normal, survol, inactif (une seule page). |
| Anneau de progression | Arc dessiné comme un polygone (bord extérieur + bord intérieur) autour du curseur, sur une piste grise. |
| Pop | Cercle qui grossit et s'efface en 0,35 s au moment du clic. |
| Glissement de page | 0,22 s, courbe `1 − (1 − t)³`, limité à la zone centrale (les bandes ne bougent pas). |
| Bulle de message | En bas au centre ; apparition en 0,12 s, disparition sur les 0,3 dernières secondes de `duree_message`. |
| Curseur | Point blanc avec un halo de la couleur d'accent ; gris sans halo quand le regard est perdu. |
| Indicateur de pages | Points en haut au centre, le point plein marque la page courante. |
| Alerte de qualité | En haut à droite : pastille et texte court (« Visage perdu »…) de la couleur `alerte` du thème, dans le fond statique. |
| Vignette caméra | En bas à gauche, largeur max(160 px, 1/5 de la fenêtre), convertie seulement quand une nouvelle image arrive (`frame_id`). |

### 9.4 Écran de calibration (`dessiner_calibration`)

Il est redessiné entièrement à chaque image : fond uni, cercle-cible dont le disque intérieur rétrécit avec la progression (gris pendant la stabilisation, couleur d'accent pendant la collecte), un point central, et en haut « Calibration i/N — fixe le point (Échap = annuler) ». La v1 fournit une consigne sur deux lignes, affichée au centre de l'écran, où aucune cible n'est jamais placée. La v2 ne fournit pas de consigne dans `calibration_state()` : `main.py --v2` affiche à la place `tracker.calibration_hint` sous le titre (`afficher_consigne`).

`calibration_state()` renvoie `(cible ou None, fraction, en_collecte, index, total, consigne[, extra])`. La v1 s'arrête à la consigne. La v2 ajoute `extra`, un dict facultatif :

- `titre` remplace le titre (contrôle de dérive : « Contrôle de la calibration », puis « Contrôle i/3 ») ;
- `compte` : secondes restantes de la pause du contrôle de dérive, affichées en grand au centre. La cible vaut alors `None` et aucun cercle n'est dessiné ;
- `jauges` : en phase « tête en mouvement », `[(nom, atteint, seuil, unité)]` pour gauche-droite, haut-bas et avant-arrière. `_jauges_calibration` les dessine sous la cible (§ 6.9).

`dessiner_calibration` accepte les deux formats.

---

## 10. Configuration (`config.py`, `config.yaml`)

### 10.1 Chargement

`charger(chemin)` :

1. **Lit le fichier** selon son extension : `.yaml`/`.yml` (PyYAML `safe_load`), `.toml` (`tomllib`) ou `.json`. Le fichier est lu en UTF-8 en tolérant le BOM ajouté par certains éditeurs. Une erreur de syntaxe est signalée avec sa ligne et sa colonne, et un conseil adapté au format. Si le fichier n'existe pas, on prend les valeurs par défaut.
2. **Fusionne** les sections `ecran`, `reglages` et `avance` avec `DEFAUTS` (`_fusionner`, récursif). Pour chaque clé :
   - clé inconnue → erreur avec une suggestion (`difflib`, par ex. « voulais-tu dire "duree_clic" ? ») ;
   - le type attendu est celui de la valeur par défaut. Booléen : `oui`/`non`/`vrai`/`faux`/ `true`/`false`. Nombre : vérifié dans `BORNES`. Liste : même longueur et uniquement des nombres. Texte : vérifié dans `CHOIX` (par ex. thème `sombre`/`clair`) ;
   - une valeur fausse produit une erreur et reprend la valeur par défaut, pour que la suite de la vérification continue.
3. **Convertit** `grille` (`"2x3"`, `"2×3"`… lignes et colonnes de 1 à 4) en tuple et `couleur_accent` en `(r, g, b)`. Noms de couleurs acceptés : rouge, vert, bleu, orange, jaune, violet, rose, gris, turquoise, marron, ou `#RRGGBB`.
4. **Lit les menus** (`_lire_menus`, détaillé ci-dessous).
   Avant les menus, les sections `voix` et `telegram` sont transmises à `actions.configurer` : les vérificateurs de `parler` et `telegram` s'en servent (destinataire inconnu, jeton absent…). `telegram.destinataires` est lu à part (`_lire_destinataires`) car ses clés sont libres.
5. S'il y a des erreurs, lève **une seule** `ErreurConfig` qui les liste **toutes**, avec le chemin exact de chaque clé fautive (`menus.Raccourcis, bouton 2 « Navigateur » : …`).
6. Sinon, renvoie un objet `SimpleNamespace` : on écrit `cfg.ecran.grille`, `cfg.avance.camera`, `cfg.menus["principal"]`…

### 10.1 bis Rechargement à chaud

`config.Surveillant(chemin)` relit la date de modification et la taille du fichier (au plus toutes les 0,5 s, un simple `os.stat`, sans dépendance). La boucle principale appelle `surveillant.verifier(now)` à chaque image ; dès que le fichier change, il est rechargé avec `charger` :

- **Fichier valide :** la nouvelle configuration remplace l'ancienne. `Rendu` est reconstruit (thème, couleurs, grille, zone morte, police…), `Navigation.remplacer` garde le menu ouvert et sa page s'ils existent encore (sinon on remonte au parent le plus proche encore présent), la fenêtre est recréée si `plein_ecran` ou `taille_fenetre` change, et les réglages du tracker modifiables en cours de route (clignement, filtre One Euro, recalibration) sont appliqués par `appliquer_au_tracker`. Le bouton sous le regard est bloqué jusqu'à ce qu'on le quitte, et la bulle « Configuration rechargée » s'affiche.
- **Fichier invalide** (y compris un enregistrement à moitié écrit) : les erreurs s'affichent dans la console, la bulle « Configuration invalide » s'affiche à l'écran, et **l'ancienne configuration reste active**. Les réglages de `parler` / `telegram`, que `charger` transmet aux actions avant de lire les menus, sont alors restaurés (`actions.etat`). Une nouvelle tentative a lieu au prochain enregistrement.
- **Non rechargés :** `avance.camera`, `avance.resolution_camera`, `avance.exposition_camera`, `avance.cadence_fixe` et `avance.gain_camera` (la webcam est déjà ouverte), et `avance.iris_ellipse` (il change les mesures, donc la calibration, § 4.4). Un message dans la console demande de relancer le programme.

### 10.2 Menus et boutons

- Le menu `principal` est obligatoire dès qu'il y a des menus : c'est celui du démarrage.
- Chaque sous-menu reçoit automatiquement **en première position** un bouton Retour (`texte_retour`, action `retour`, style discret).
- Clés possibles d'un bouton : `texte`, `action` (une chaîne ou une liste de chaînes), `icone` (chemin relatif au fichier de config, dont l'existence est vérifiée), `duree_clic` (0,2 à 30 s) et `couleur`. Il faut au moins un texte ou une icône.
- Chaque action est analysée **au chargement** par `actions.analyser`, avec la liste des noms de menus. Une faute de frappe, un mauvais nombre d'arguments ou un `ouvrir` vers un menu inexistant est détecté avant même que l'interface s'ouvre.
- Le résultat est une liste de `Bouton` (dataclass) : `texte`, `etapes = [(nom, [args])]`, `icone`, `duree_clic`, `couleur`, `est_retour`, et `navigue` (calculé : la séquence contient-elle `ouvrir`, `retour` ou `accueil` ?).

### 10.3 Réglages

Les valeurs ci-dessous sont celles de `DEFAUTS` dans `config.py`, c'est-à-dire celles qui s'appliquent quand une clé est absente. Celles de `config.yaml` sont indiquées quand elles diffèrent.

| Clé | Défaut (`config.py`) | `config.yaml` | Effet |
| --- | --- | --- | --- |
| `ecran.plein_ecran` | non | oui | Plein écran au démarrage |
| `ecran.taille_fenetre` | [1280, 720] | | Taille hors plein écran |
| `ecran.grille` | 2x2 | | Lignes × colonnes de boutons |
| `ecran.largeur_bandes` | 7 | 12 | % de la largeur pour chaque bande |
| `ecran.zone_morte.largeur` | 22 | 30 | % de la largeur |
| `ecran.zone_morte.hauteur` | 34 | 40 | % de la hauteur |
| `ecran.zone_morte.aplatissement_haut` | 0,5 | 0 | 0 = ovale, 1 = dessus plat |
| `ecran.theme` | sombre | | sombre ou clair |
| `ecran.couleur_accent` | #4F8EF7 | | Couleur des anneaux, contours, curseur |
| `ecran.taille_texte` | 100 | | % de la taille normale |
| `ecran.police` | (système) | | Fichier `.ttf` |
| `ecran.animations` | oui | | Glissement entre pages |
| `reglages.duree_clic` | 2,0 s | | Durée de fixation pour cliquer |
| `reglages.retour_apres_action` | non | | Revenir à l'accueil après une action |
| `reglages.texte_retour` | ← Retour | | Texte du bouton retour |
| `reglages.duree_message` | 1,5 s | | Durée d'affichage des bulles |
| `reglages.tolerance_sortie` | 0,2 s | | Sortie de la cible plus brève sans remise à zéro du chrono (0 à 2 s ; § 8.1) |
| `avance.camera` | 0 | | Index de la webcam |
| `avance.resolution_camera` | [1280, 720] | | Résolution demandée (640x480, 1280x720 ou 1920x1080). La résolution réellement obtenue est relue (`CAP_PROP`) et journalisée si elle diffère ; si la caméra ne donne aucune image, repli sur une résolution inférieure. Le format **MJPG** est demandé d'abord (repli sur le format d'origine s'il ne donne aucune image) : en USB 2.0, le format non compressé YUYV est limité par le débit (10 images/s en 1280x720 sur la webcam du banc, 30 en MJPG). La console affiche à l'ouverture la résolution, le format et la cadence annoncée. Les calibrations sont propres à une résolution. Le gain vient surtout avec `iris_ellipse` : MediaPipe ramène le visage à une image de taille fixe (256 px), ses landmarks profitent donc peu d'une caméra plus fine, alors que l'ellipse travaille sur l'image en pleine résolution. Sans `iris_ellipse`, 640x480 coûte moins de calcul pour une précision probablement voisine (à vérifier au banc) |
| `avance.exposition_camera` | 0 | | 0 = auto-exposition ; sinon exposition fixe (unité propre au pilote : V4L2 `AUTO_EXPOSURE=1` puis `EXPOSURE`, DirectShow/MSMF 0,25). Évite la baisse d'images/s quand la lumière baisse. Pris en compte au redémarrage |
| `avance.cadence_fixe` | oui | | Exposition automatique seulement (Linux, V4L2) : désactive `exposure_dynamic_framerate` par ioctl sur `/dev/videoN` (`utils.desactiver_cadence_dynamique`). Sinon, le soir, la webcam allonge l'exposition et passe de 30 à 15 voire 7,5 images/s (banc du 16/12 à 20h : 7,6 images/s, latence 148 ms). Mesuré le soir sur la webcam du banc, même lumière : 7,5 images/s avec la cadence dynamique, 17 à 21 sans, pour une luminosité identique (la caméra compense elle-même). Sur une caméra qui ne compense pas, l'image peut être plus sombre : `gain_camera` l'éclaircit. Le réglage reste sur la caméra jusqu'à son débranchement. Au redémarrage |
| `avance.gain_camera` | 0 | | 0 = gain du pilote ; sinon `CAP_PROP_GAIN`, unité du pilote (`v4l2-ctl --list-ctrls` donne l'intervalle, ex : 0 à 128, défaut 64). Au redémarrage |
| `avance.afficher_camera` | non | | Vignette debug (touche D) |
| `avance.images_par_seconde` | 30 | | Cadence de l'interface |
| `avance.seuil_clignement` | 0,6 | | Seuil de détection des clignements |
| `avance.filtre_stabilite` | 0,6 | | `min_cutoff` du One Euro (Hz) |
| `avance.filtre_stabilite_vertical` | 0 | | `min_cutoff` de l'axe y seul (Hz, 0 à 5) ; 0 = comme `filtre_stabilite` |
| `avance.filtre_reactivite` | 3,0 | | `beta` du One Euro |
| `avance.delai_perte_regard` | 0,5 s | | Délai avant de considérer le regard perdu |
| `avance.mode_safe` | oui | | Aucune sélection quand le regard est hors de l'écran |
| `avance.zone_safe` | 110 % | | Taille de la zone autorisée (en % de l'écran) |
| `avance.delai_safe` | 0,3 s | | Délai hors zone avant d'afficher le mode safe |
| `avance.safe_yeux_fermes` | oui | | Fermer les deux yeux active le mode safe, deux clins d'œil du même œil en sortent |
| `avance.delai_yeux_fermes` | 3 s | 0,5 – 30 | Durée des yeux fermés avant d'activer le mode safe |
| `avance.fenetre_clins` | 3 s | 0,5 – 10 | Délai maximal pour faire les deux clins d'œil de sortie |
| `avance.recalibration_clic` | oui | | Recalibration à chaque clic |
| `avance.recalibration_part_centre` | 0,5 | 0,65 | Mélange centre de la case / regard |
| `avance.recalibration_poids` | 1,0 | | Poids du dernier clic |
| `avance.recalibration_oubli` | 0,8 | 0,85 | Facteur d'oubli par clic |
| `avance.recalibration_points_max` | 20 | | Taille de la fenêtre glissante |
| `avance.recalibration_fenetre` | 0,5 s | 0,4 s | Images avant le clic utilisées |
| `avance.fixation_mediane` | non | | Le survol d'un bouton utilise la médiane du regard pendant la fixation (§ 8.1) |
| `avance.fixation_methode` | idt | | `idt` (dispersion, robuste au bruit) ou `ivt` (seuil de vitesse) |
| `avance.fixation_vitesse` | 1,0 | | Largeurs d'écran par seconde au-delà desquelles c'est une saccade (ivt ; 0,05 à 20) |
| `avance.fixation_dispersion` | 0,1 | | Diamètre maximal d'une fixation, en largeur d'écran (idt ; 0,005 à 1) |
| `avance.fixation_duree_min` | 0,15 s | | Fixation stable avant d'utiliser la médiane (0,05 à 2 s) |
| `avance.calibration_plisser` | 3 | | Tracker v2 : nombre de cibles de calibration où l'on plisse légèrement les yeux (0 = aucune consigne, 0 à 15). Sans variation de l'ouverture, le terme d'ouverture du modèle reste nul |
| `avance.afficher_centres` | oui | | Croix au centre des cases (point visé par la recalibration) |
| `avance.recalibration_mise_en_place` | 60 s | | Après la calibration, durée pendant laquelle les clics pèsent plus (0 = désactivé) |
| `avance.recalibration_mise_en_place_facteur` | 2,0 | | Facteur de poids des clics pendant la mise en place (≥ 1) |
| `avance.controle_calibration` | oui | | Contrôle de dérive en fin de calibration (v2 seulement, ignoré par le v1) |
| `avance.sauvegarder_calibration` | oui | | Calibration sauvegardée dans `calibration/`, rechargée au lancement, effacée par R (§ 7) |
| `avance.modele_une_image_sur` | 1 | | Avec `--modele` : le réseau ne tourne qu'une image sur N (1 à 10). Avec `NOM:fusion`, la v2 donne le regard des autres images (§ 6.13) ; sans fusion, la dernière estimation du réseau y est gardée. Appliqué à chaud. Raspberry Pi 5 : 3 (à mesurer) |
| `avance.iris_ellipse` | non | | Centre d'iris affiné au sous-pixel par ellipse sur les bords latéraux du limbe (§ 4.4). Relancer le programme pour l'appliquer ; une calibration faite dans l'autre mode est refusée |
| `voix.piper` | piper | | Commande qui lance Piper |
| `voix.modele` | (vide) | | Fichier `.onnx` de la voix, relatif au fichier de config (existence vérifiée) |
| `voix.vitesse` | 1,0 | | 0,25 à 4 ; passé à Piper en `--length_scale 1/vitesse` |
| `voix.lecteur` | (auto) | | Lecteur audio ; vide = `pw-play`, `paplay` ou `aplay` |
| `telegram.jeton` | (vide) | | Jeton du bot ; vide = variable d'environnement `TELEGRAM_BOT_TOKEN` |
| `telegram.destinataires` | (aucun) | | `Nom: identifiant` (nombre, ou `@canal`) ; le premier est le destinataire par défaut |

---

## 11. Actions (`actions.py`)

### 11.1 Registre

Une action est une fonction décorée par `@action(nom, aide, verifier)`. Le décorateur l'ajoute au dictionnaire global `ACTIONS`. La fonction reçoit le contexte d'exécution (l'`Executeur`) puis ses arguments, sous forme de chaînes. Pour ajouter une action, il suffit d'écrire :

```python
@action("bip", "bip 3   (nombre de bips)")
def bip(ctx, n):
    ...
```

### 11.2 Analyse (`analyser`)

`analyser("touches CTRL+C", menus)` renvoie `("touches", ["CTRL+C"])` :

1. `shlex.split` découpe la ligne comme un shell : les guillemets regroupent un texte (`ecrire "Bonjour, ça va ?"`). Un guillemet mal fermé produit une erreur lisible ;
2. un nom d'action inconnu produit une erreur avec la suggestion la plus proche et la liste des actions disponibles ;
3. le **nombre d'arguments** est vérifié avec la signature de la fonction (`inspect.signature(f).bind(None, *args)`) : aucune déclaration supplémentaire n'est nécessaire ;
4. le `verifier(args, menus)` éventuel vérifie le contenu : touches connues, durée valide, menu existant, broche valide, URL et JSON valides.

### 11.3 Exécution (`Executeur`)

Un unique thread démon `actions` dépile les séquences une par une, dans l'ordre d'arrivée. Chaque séquence est exécutée étape par étape :

- `ErreurAction` (erreur prévue : appareil injoignable, broche occupée…) : le message s'affiche à l'écran et **la suite de la séquence est abandonnée** ;
- toute autre exception : affichage de « Erreur : nom » ; l'interface continue de tourner (et la séquence aussi, voir section 13).

Les actions qui concernent l'interface ne la touchent jamais directement : elles postent un tuple dans `vers_interface`, que la boucle principale lit à chaque image.

### 11.4 Catalogue

| Action | Syntaxe | Ce qu'elle fait |
| --- | --- | --- |
| `touches` | `touches CTRL+A CTRL+C` | Envoie un ou plusieurs raccourcis. Modificateurs : CTRL, ALT, MAJ/SHIFT, SUPER, ALTGR ; touches nommées : ENTREE, ECHAP, TAB, ESPACE, RETOUR_ARRIERE, SUPPR, INSER, flèches, DEBUT, FIN, PAGE_HAUT/BAS, F1–F12 ; ou un caractère. **Pas encore branché** (voir ci-dessous). |
| `ecrire` | `ecrire "texte"` | Tape un texte. **Pas encore branché.** |
| `lancer` | `lancer firefox` | `subprocess.Popen` détaché (nouvelle session, sorties vers `/dev/null`) : le programme survit à l'interface. |
| `attendre` | `attendre 1.5` | Pause de 0 à 60 s (dans le thread actions). |
| `afficher` | `afficher "message"` | Bulle à l'écran. |
| `ouvrir` | `ouvrir NomDuMenu` | Ouvre un sous-menu (le nom est vérifié au chargement). |
| `retour` / `accueil` | `retour` | Menu précédent / menu principal. |
| `calibrer` | `calibrer` | Relance la calibration, comme la touche C. |
| `gpio_allumer` / `gpio_eteindre` | `gpio_allumer 17` | Sortie numérique haute / basse. |
| `gpio_basculer` | `gpio_basculer 17` | Inverse l'état de la sortie. |
| `gpio_impulsion` | `gpio_impulsion 17 0.5` | Haut pendant la durée donnée, puis bas, en arrière-plan (ne bloque pas la séquence). |
| `gpio_intensite` | `gpio_intensite 18 40` | PWM de 0 à 100 %. |
| `gpio_lire` | `gpio_lire 4 "Porte"` | Affiche « Porte : haut/bas ». |
| `http_get` | `http_get 192.168.1.20/relay/0?turn=on` | Requête GET. |
| `http_post` / `http_put` | `http_post 192.168.1.20/api etat=on niveau=3` | Envoie `{"etat": "on", "niveau": 3}`. |
| `http_lire` | `http_lire 192.168.1.30/temperature "Salon"` | Affiche la réponse sur une ligne (60 caractères au plus). |
| `knx_allumer` / `knx_eteindre` | `knx_allumer 6/0/8` | `knxtool groupswrite ip: 6/0/8 1` (ou `0`), repris de `Commandes.py`. Sans `knxtool`, simulé dans la console ; si la commande échoue, affiche « Bus KNX non connecté ». |
| `knx_ecrire` | `knx_ecrire 6/0/8 1` | Envoie une valeur entière de 0 à 63 sur le groupe. |
| `can_envoyer` | `can_envoyer 123 01 FF 00` ou `can_envoyer 123#01FF00` | Envoie une trame CAN (identifiant hexa, 0 à 8 octets) sur `can0`. |
| `can_lire` | `can_lire 123 "Capteur"` | Attend une trame de cet identifiant (2 s au plus) et affiche « Capteur : 01 FF 00 ». |
| `parler` | `parler "J'ai soif"` | Synthèse vocale hors ligne avec Piper (§ 11.9). La séquence attend la fin de la phrase. |
| `telegram` | `telegram "message"`, `telegram "message" Famille` ou `telegram "message" tous` | Envoie le message par le bot Telegram au premier destinataire, à un destinataire nommé, ou à tous (§ 11.10). |

### 11.5 Clavier : un emplacement vide

`envoyer_combo(touches)` et `envoyer_texte(texte)` sont les **points d'accroche** du clavier virtuel. Pour l'instant, ils se contentent d'un `print("[CLAVIER] …")`. La validation des touches est complète, mais rien n'est réellement envoyé au système. C'est la priorité 1 de la [ROADMAP](ROADMAP.md) : brancher `wtype`/`ydotool` (Wayland), `xdotool` (X11) ou `uinput`.

**Accents et caractères non ASCII.** `wtype "texte"` et `xdotool type "texte"` reçoivent le texte Unicode et le tapent quelle que soit la disposition : rien à préparer. `uinput` (python-evdev), lui, envoie des codes de **touches physiques**, que le système traduit avec la disposition active ; il faut donc savoir sur quelle touche se trouve chaque caractère. C'est le rôle de [azerty.py](../src/eyetracker/azerty.py), prêt pour ce backend :

- `TOUCHES` : pour chaque touche (nom evdev, ex. `KEY_2`), les caractères de ses 4 niveaux (normal, Maj, AltGr, AltGr+Maj), repris de la disposition xkb `fr` de base. Ex. « é » = `KEY_2`, « a » = `KEY_Q`, « ? » = Maj+`KEY_M`, « € » = AltGr+`KEY_E`, « « » / « » » = AltGr+`KEY_W` / `KEY_X` ;
- `MORTES` : touches mortes (^, ¨, `, ´, ˇ…). Un caractère absent du clavier est décomposé (Unicode NFD) en lettre + diacritique : « ê » = ^ puis e, « Ë » = ¨ puis Maj+e, « À » = AltGr+* (grave mort) puis Maj+a, « É » = AltGr+, (aigu mort) puis Maj+e ;
- repli : `REPLI` pour la typographie courante (« œ » → « oe », « … » → « ... », tirets longs, espaces insécables → espace), sinon la lettre sans accent (« Ç » → « C », « ñ » → « n »), sinon le caractère est ignoré (émoji). `frappes(texte)` renvoie `(frappes, caractères approchés ou ignorés)` pour que le backend puisse le signaler.

Limite : la table suppose que la disposition active du système est l'AZERTY `fr` de base (pas `fr(oss)`, `fr(bepo)`…), et que les compositions des touches mortes sont celles de la locale (cas standard).

### 11.6 GPIO

- Numérotation **BCM** (« 17 » ou « GPIO17 »), de 0 à 27, et non le numéro physique de la broche.
- `gpiozero` est importé **à la première utilisation**. S'il est absent, ou si la machine n'a pas de GPIO (`BadPinFactory`, cas d'un PC), on passe en **mode simulé** : les actions s'affichent dans la console et `gpio_lire` renvoie le dernier état simulé. On peut donc tester une configuration Raspberry Pi sur un PC.
- Un objet gpiozero est créé par broche et réutilisé. Si une broche change d'usage (sortie, PWM, entrée), l'ancien objet est fermé et un nouveau est créé. Un verrou protège ces accès.

### 11.7 HTTP

Il est pensé pour piloter des appareils du **réseau local** : prises connectées, ESP32, Home Assistant.

- `http://` est ajouté si l'adresse n'a pas de schéma ;
- le proxy système est ignoré, le délai maximum est de **3 s** et 64 Ko au plus de la réponse sont lus ;
- corps de la requête : un JSON tel quel (`'{"etat": "on"}'`), ou des paires `cle=valeur` converties en JSON (`3` devient un nombre, `true` un booléen), ou un texte brut ;
- une erreur HTTP ou une adresse injoignable lève `ErreurAction` (« 192.168.1.20 injoignable »), ce qui affiche le message et interrompt la séquence.

### 11.8 Bus CAN (passerelle USB/CAN)

Les actions `can_*` passent par **SocketCAN**, avec le module `socket` de Python : il n'y a aucune dépendance à installer. La passerelle doit apparaître comme une interface réseau (`CAN_INTERFACE = "can0"` en haut de la section). Le débit se règle au moment où l'on active l'interface, hors de l'application :

```bash
# Passerelle native (CANable/candleLight gs_usb, PEAK, Kvaser...) :
sudo ip link set can0 up type can bitrate 500000
# Passerelle série « slcan » (Lawicel, CANable en firmware slcan...) ; -s6 = 500 kbit/s :
sudo slcand -o -c -s6 /dev/ttyACM0 can0 && sudo ip link set can0 up
# Test sans matériel (interface virtuelle) ; candump can0 (paquet can-utils) affiche les trames :
sudo modprobe vcan && sudo ip link add dev can0 type vcan && sudo ip link set can0 up
```

- **Identifiant :** il s'écrit en hexadécimal. Il est étendu (29 bits) s'il a plus de 3 chiffres ou s'il dépasse `7FF`.
- **Envois :** un seul socket sert à tous les envois. En cas d'erreur (interface tombée, bus-off, aucun nœud n'acquitte la trame), il est fermé puis rouvert à l'envoi suivant.
- **`can_lire` :** ouvre son propre socket, avec un filtre noyau sur l'identifiant. Il ne voit donc que les trames reçues après le déclenchement du bouton.
- **Erreurs :** si l'interface est absente, « Interface can0 absente (passerelle CAN branchée ?) » s'affiche et la séquence s'interrompt. Il n'y a pas de mode simulé dans ce cas, pour ne pas masquer une passerelle débranchée. Seule une machine sans SocketCAN (Windows, macOS) passe en mode simulé.

### 11.9 Synthèse vocale (Piper)

[Piper](https://github.com/OHF-Voice/piper1-gpl) fonctionne hors ligne, y compris sur Raspberry Pi :

```bash
pip install piper-tts
python -m piper.download_voices fr_FR-siwis-medium   # crée fr_FR-siwis-medium.onnx + .onnx.json
```

puis `voix.modele: fr_FR-siwis-medium.onnx` dans la configuration (le `.onnx.json` doit être à côté).

- `parler` lance `piper -m MODELE -f fichier.wav --length_scale 1/vitesse` avec le texte sur l'entrée standard, puis joue le `.wav` (dossier temporaire supprimé ensuite). Un verrou empêche deux phrases de se chevaucher.
- Piper recharge le modèle à chaque phrase : compter environ une seconde de latence sur Raspberry Pi 4.
- Si la commande `piper` est introuvable, l'action est **simulée** dans la console. Un modèle absent, un échec de synthèse ou de lecture lèvent `ErreurAction` (« Voix : … »).

### 11.10 Telegram

Envoi par l'API Bot (`sendMessage`), avec `urllib` : aucune dépendance.

1. Créer un bot avec **@BotFather** : il fournit le jeton.
2. Chaque destinataire écrit d'abord au bot (un bot ne peut pas ouvrir une conversation). Son identifiant se lit dans `https://api.telegram.org/bot<JETON>/getUpdates` (`"chat": {"id": …}`). Pour un groupe, ajouter le bot au groupe : l'identifiant est négatif.
3. Renseigner `telegram.destinataires`, et le jeton dans `telegram.jeton` ou, de préférence, dans la variable d'environnement `TELEGRAM_BOT_TOKEN`.

- Vérifié au chargement : au moins un destinataire, nom de destinataire connu (avec suggestion), jeton présent.
- Délai maximum de 5 s. Le proxy système est utilisé (contrairement à `http_*`, c'est un service Internet).
- Erreurs : jeton refusé, destinataire injoignable (n'a jamais écrit au bot) ou Internet coupé lèvent `ErreurAction`. L'URL, qui contient le jeton, n'est jamais affichée.
- En cas de succès, la bulle « Message envoyé » s'affiche.

---

## 12. Banc de mesure (`banc/`)

`eyetracker-banc` mesure en moins de 3 minutes, calibration comprise, l'exactitude, la stabilité, la réactivité, la robustesse aux mouvements de tête et la fiabilité des clics d'un tracker, puis produit un rapport HTML autonome. Les résultats d'une première série de passations réelles sont analysés dans [analyse_banc_2026-12-09.md](analyse_banc_2026-12-09.md) ; la version actuelle du banc et du tracker applique ses recommandations (§ 7 de ce document).

```bash
pip install -e ".[banc]"                         # matplotlib pour les figures
eyetracker-banc                                  # tracker v1 ; --v2 pour la v2
eyetracker-banc --ecran-cm 34.5 --distance-cm 60 # unités physiques (sinon EDID + distance estimée)
eyetracker-banc --graine 1234                    # rejouer un ordre de cibles donné
eyetracker-banc --analyser resultats_banc/<passation>
eyetracker-banc --comparer resultats_banc/<a> resultats_banc/<b>
eyetracker-banc --simulation                     # tracker simulé aux défauts connus, sans caméra
eyetracker-banc --etapes poursuite               # une seule étape ; plusieurs : --etapes fixation,tete
eyetracker-banc --recal-direct                   # la sélection appelle la vraie recalibration au clic du tracker
eyetracker-banc --simulation --derive-y 600      # tracker simulé dont le regard dérive de 600 px/min vers le haut
eyetracker-banc --analyser resultats_banc/<passation> --disposition grille=2x2,zone_morte=30x20
eyetracker-banc --modele eth-xgaze-r18          # tracker « modèle de regard » (§ 6.13) ; passation « regard-… »
eyetracker-banc --sans-video                     # ne pas enregistrer la vidéo de la caméra (§ 12.6)
eyetracker-banc --video sans-perte               # vidéo sans perte (≈ 1 Go/min) au lieu de MJPG
eyetracker-banc --rejouer resultats_banc/<passation> [--v1|--v2]   # rejouer un tracker sur la vidéo (§ 12.7)
```

**Banc d'arbitrage des modèles de regard** (`python -m eyetracker.regard arbitrer`, § 6.13 et [modeles_regard.md](modeles_regard.md)) : outil séparé, hors ligne, qui compare la v2 et les modèles sur les mêmes images annotées (sous-ensemble de MPIIFaceGaze, ou une vidéo et ses cibles avec `--video` / `--cibles`) avec la même calibration courte.

**Diagnostics et calibration enregistrés.** `mesures.csv` contient, en plus des colonnes de regard, `ap` (ouverture moyenne des yeux), `fl` (iris par rapport au milieu des paupières), `bv` (blendshapes `eyeLookDown − eyeLookUp`), `lum` (luminosité), `theta` et `phi` (angles œil/tête avant correction, v2) et `paupiere_g`, `paupiere_d`, lus sur `tracker.diag` et `tracker.paupieres`. Les cellules sont vides quand le tracker ne les fournit pas (souris, simulation, anciens trackers), et les anciens `mesures.csv` sans ces colonnes se ré-analysent toujours. Après la calibration, le dossier de la passation reçoit `calibration.npz` (`tracker.save_calibration`) et `echantillons_calibration.npz` (`tracker.echantillons_calibration()`), de quoi réajuster le modèle hors ligne ; `session.json` garde `calibration_moyennes` (moyenne de `yaw`, `pitch`, `dist` et `ap` sur les échantillons) et `controle_calibration` (contrôle de dérive de fin de calibration). Tout ce que le tracker ne propose pas est simplement ignoré.

**Recalibration au clic réelle** (`--recal-direct`) : pendant la phase de sélection, chaque clic sur une case appelle `tracker.add_calibration_point` comme `main.py` (cible = mélange du centre de la case et du regard selon `recalibration_part_centre`, poids `main.poids_recalibration`), si le tracker le propose ; `session.json` note `"recal_direct": true`. Le regard enregistré est alors déjà corrigé : la variante « recalibration » du rejeu, qui applique un second décalage, n'est plus à interpréter.

**Rejouer avec une autre disposition** (`--analyser … --disposition`) : `grille=LxC`, `zone_morte=LARGEURxHAUTEUR` (en %) et `bandes=%`, séparés par des virgules. Les clics sont rejoués sur le regard enregistré avec la nouvelle disposition ; la case à atteindre est celle qui contient le centre de la case d'origine, et l'essai est ignoré si ce point tombe dans la zone morte. Le résultat est dans `selection.variantes.disposition` (avec `ignores`, le nombre d'essais ignorés) et dans une colonne du tableau « Fiabilité des clics ».

**Passer une partie du banc** (`--etapes`) : les noms possibles sont `fixation`, `poursuite`, `selection` et `tete`, séparés par des virgules. Les accents et les majuscules sont acceptés, un nom inconnu est refusé avec la liste des noms possibles (`protocole.lire_etapes`). Les étapes choisies sont toujours jouées dans l'ordre du protocole, et la calibration reste faite. `protocole.selectionner` construit le protocole complet, puis le filtre : avec la même `--graine`, une étape a exactement les mêmes cibles et le même rythme que dans une passation complète. `session.json` enregistre la liste dans `etapes` (`null` pour un banc complet, ou si les quatre étapes sont demandées). L'analyse ne calcule que les métriques des étapes présentes, et le rapport ajoute aux limites « Passation partielle (étapes : …) » : le verdict ne porte que sur les critères mesurés.

### 12.1 Modules

| Module | Rôle |
| --- | --- |
| `protocole.py` | Essais et phases, trajectoires, guide de la tête, tirage de l'ordre (graine), unités px → cm → degrés (`Unites`), contenu de `session.json` (version 2) |
| `simulation.py` | Œil humain (saccades, poursuite) et tracker simulé à défauts injectables : retard, biais, gain, courbure, sensibilité à la tête, bruit, clignements avec image aberrante, pics non détectés, latence d'affichage, dérive (dont une dérive verticale lente en px/min, `--derive-y`, avec un `diag` simulé dont `fl` la suit). Sert à valider l'analyse (`tests/test_banc.py`) et à la démonstration |
| `analyse.py` | Toutes les métriques et le verdict ; lecture/écriture de `mesures.csv` (tolérante aux colonnes absentes des anciennes passations) |
| `rapport.py` | `rapport.html` (figures matplotlib intégrées) et `resultats.json` ; page de comparaison |
| `app.py` | Passation pygame : calibration, phases, enregistrement dans `resultats_banc/<date>_<tracker>/` |
| `video.py` | Enregistrement de la vidéo brute de la caméra pendant la passation, et `CameraVideo` pour la relire comme une caméra (§ 12.6) |
| `chronologie.py` | Journal de la passation pour le rejeu : instant de chaque image traitée, cible de calibration affichée, commandes reçues par le tracker (§ 12.7) |
| `rejeu.py` | Rejeu d'un tracker sur la vidéo d'une passation, à l'horloge d'origine, et écart au regard d'origine (§ 12.7) |

### 12.2 Protocole

Le curseur est caché. Entre deux phases, l'utilisateur reprend avec Espace. Les mouvements de tête viennent en dernier : la tête peut ne pas revenir exactement à sa pose de départ, ce qui fausserait les phases suivantes (au banc du 9/12, la sélection faite juste après la phase tête avait un décalage nouveau, § 4.3 de l'analyse). L'ordre des cibles et la durée de chaque fixation sont tirés au hasard (graine enregistrée dans `session.json`), pour que l'œil ne puisse pas anticiper les sauts.

| Phase | Contenu | Durée |
| --- | --- | --- |
| Fixations | 15 cibles hors de la grille de calibration, centre au début, au milieu et à la fin ; 0,9 s exclues au début de chaque cible (`FIX_ETABLISSEMENT`), fenêtre de mesure tirée entre 1,0 et 1,4 s | ≈ 31,5 s |
| Poursuite | Lissajous lent 7 s puis cercle rapide 5 s (0,4 Hz), sens tiré au hasard | 14 s |
| Sélection | 20 essais sur les vraies cases de l'interface (chaque bande 2 fois, chaque case 4 fois en 2x2, sans répétition consécutive), avec la vraie durée de clic ; l'essai s'arrête 0,3 s après le clic, au plus tard à durée de clic + 1,5 s | ≈ 54 s, 70 s au plus |
| Tête | Yeux sur le centre ; un repère « nez » parcourt les bords de l'écran (droite, gauche, centre, haut, bas, centre) : ≈ ±15 à 20° en yaw, ±10 à 12° en pitch | 13 s |

Environ 112 s de mesures (129 s au plus, `duree_totale` / `duree_max`), plus la calibration (≈ 45 s en v1, ≈ 80 s en v2 avec le contrôle de dérive, § 6.9). Le banc renseigne `tracker.taille_ecran` et `tracker.largeur_ecran_cm` (EDID ou `--ecran-cm`) pour que l'erreur de calibration s'affiche en px et en degrés, affiche `tracker.message_calibration` et propose de recommencer quand `calibration_a_refaire` est vrai.

Chaque ligne de `mesures.csv` contient le regard filtré et brut, la pose de la tête, et trois horodatages : `t_capture` (image source, lu sur le tracker), `t_sortie` (regard disponible) et `t_affiche` (après le rafraîchissement de l'écran).

### 12.3 Métriques

- **Exactitude** : distance moyenne et médiane entre regard et cible, par cible, avec IC bootstrap ; décomposition de l'erreur (part corrigée par un recentrage, par une correction affine, plancher dû au bruit) ; rayon contenant 95 % / 99 % des mesures et grille la plus fine où ≥ 95 % des mesures tombent dans la bonne case.
- **Clignements** : chaque coupure ouvre une fenêtre exclue de 0,1 s avant à 0,4 s après (`CLIGNEMENT_AVANT`, `CLIGNEMENT_APRES`) ; un **pic** sans coupure (image à plus de 12 % de min(w, h) du milieu de ses 3 voisines de chaque côté, quand celles-ci sont d'accord) est exclu aussi. Les fenêtres sont retirées des fixations, de la poursuite, des sauts et de la dérive, mais pas des clics (rejoués tels que l'application les verrait). La stabilité (écart-type, RMS image par image, BCEA) est donnée avec et sans clignements, en moyenne et en médiane par cible ; une fixation n'est « douteuse » que si elle reste dispersée sans ses clignements.
- **Réactivité** : sur chaque saut de cible, t10 / t50 / t90 brut et filtré, dépassement ; **latence** mesurée directement = (prise de vue → affichage, d'après `t_capture` et `t_affiche`) + retard du filtre (t50 filtré − brut). Le retard de poursuite (corrélation croisée) n'est plus qu'une estimation secondaire : il mélange latence de l'œil, anticipation et retard système.
- **Dérive** : régression du biais x et y sur le temps, sur toutes les fixations (15 cibles et essais de sélection), avec la position de la cible en covariable et un IC95 de Student. Signalée seulement si elle est significative et dépasse max(0,5 × exactitude, 1 % de la diagonale).
- **Corrélations du biais vertical** (`fixation.correlations_biais_y`, seulement si `ap`, `fl` ou `lum` sont enregistrés) : corrélation de Pearson entre le biais vertical des fixations et le temps, l'ouverture des yeux, `fl` et la luminosité (moyennes par fixation). Elle sert à trancher entre les causes d'une dérive verticale (paupières, exposition de la caméra) ; le rapport l'affiche dans un petit tableau sous la dérive.
- **Tête** : pentes yaw et pitch (régression vectorielle de l'erreur sur les angles signés), en px/°, divisées par la valeur de 1° d'angle visuel à la distance mesurée : 0 = mouvement compensé, 1 = pas compensé, > 1 = amplifié. Un axe parcouru sur moins de 8° n'est pas noté. L'ancien rapport « erreur tête en mouvement / erreur au repos » reste en information : il avantageait un tracker déjà mauvais tête immobile.
- **Clics** : rejoués hors ligne avec le vrai `main.Selecteur` (tolérance de sortie enregistrée dans la session, détectée par `inspect.signature`), `Disposition.zone_at` et le mode safe. **Mauvaises cases** (action non voulue) et **omissions** (rien ne se passe, l'utilisateur recommence) sont comptées séparément, avec intervalles de Wilson. Trois variantes : sans correction, avec recentrage (décalage mesuré sur la première fixation du centre), et avec recalibration au clic approximée par un décalage (poids donné par `main.poids_recalibration`).

### 12.4 Verdict

Chaque critère reçoit un niveau (excellent, bon, moyen, insuffisant). Le verdict global est le pire des critères principaux : exactitude, mauvaises cases, omissions, marge de la grille.

| Critère | Excellent | Bon | Moyen | Insuffisant |
| --- | --- | --- | --- | --- |
| Mauvaises cases | 0 | < 2 % | < 5 % | au-delà |
| Omissions | < 5 % | < 10 % | < 30 % | au-delà |
| Tête (pire axe, rapport à 1°) | < 0,25 | < 0,5 | < 1 | au-delà |
| Latence totale | < 100 ms | < 150 ms | < 250 ms | au-delà |

Un encadré « fiabilité de la mesure » rappelle ce qui limite la portée du résultat : un seul utilisateur et une seule passation, distance estimée (sans `--distance-cm`), moins de 15 clics, amplitude de tête insuffisante, ou ancienne passation (ordre fixe, tête non guidée, latence non mesurée).

### 12.5 Validation

Chaque métrique est vérifiée dans `tests/test_banc.py` sur le tracker simulé : on injecte un défaut connu (biais, retard, sensibilité à la tête, clignements avec image aberrante, pics, latence de 100 ms + 20 ms, dérive, mauvaises cases) et l'on vérifie que l'analyse le retrouve. Les 4 passations réelles du 9/12/2026 ré-analysées donnent les mêmes conclusions que le document d'analyse, avec un écart-type par cible de 37 à 44 px une fois les clignements retirés (70 à 100 px avant).

Limites : la recalibration au clic est rejouée comme un simple décalage (le tracker ajuste offset + gain) ; la latence ne voit pas le retard interne de la webcam avant l'horodatage (il faudrait un flash filmé) ; la phase tête ne guide pas l'avancer-reculer et ne donne pas d'intervalle de confiance sur les pentes (mesures fortement corrélées).

### 12.6 Vidéo de la caméra

Chaque idée d'amélioration du tracker coûtait une nouvelle passation, et les écarts entre deux passations (fatigue, pose, lumière) noyaient les effets. Le banc enregistre donc, avec les trackers v1 et v2, la vidéo brute de la caméra dans le dossier de la passation : on pourra rejouer n'importe quelle version du tracker sur exactement les mêmes images.

| Fichier | Contenu |
| --- | --- |
| `camera.avi` | Les images telles que la caméra les donne au tracker (`tracker.cap.read()`), **avant le miroir** et tout traitement |
| `camera_temps.csv` | Une ligne par image écrite : `image` (rang dans la vidéo), `lecture` (rang de lecture par le tracker : un trou = image perdue), `t` (`time.monotonic` juste après la lecture) |
| `session.json`, clé `video` | `format`, `fourcc`, `codec`, `qualite`, `camera` (index, backend : V4L2, PICAMERA2…), `resolution`, `cadence_nominale` (annoncée par la caméra), `cadence_mesuree`, `images` (écrites), `perdues` (dont `perdues_file_pleine`), `lues`, `octets`, `arret_espace_disque`, `erreur` |

`t` est sur la même horloge que la colonne `t` de `mesures.csv` (`tracker.now`, pris quelques ms plus tard, après le miroir et la conversion de couleurs) : l'image d'une mesure est la dernière image de `camera_temps.csv` dont `t` est inférieur ou égal au `t` de la mesure. La vidéo couvre toute la passation, écrans d'attente et calibration compris. La cadence écrite dans l'en-tête AVI n'est qu'indicative : la cadence réelle varie (exposition automatique), seuls les horodatages font foi.

**Sans ralentir le tracker.** `video.demarrer` enveloppe la caméra du tracker (`tracker.cap`, `cv2.VideoCapture` ou `CameraPicamera2`) dans une `CameraEnregistree`, avant le premier `step()`. Ni `utils.py` ni `utils_v2.py` ne changent. Chaque image lue est datée et déposée par `put_nowait` dans une `queue.Queue` bornée (≈ 150 Mo d'images au plus, 60 images en 640x480, soit 2 s). Un thread `banc-video` l'encode et l'écrit. Si la file est pleine, l'image est comptée perdue au lieu de bloquer. Le tracker ne fait donc qu'ajouter un élément à une file, et l'image n'est pas copiée (le tracker ne la modifie pas : `cv2.flip` en fait une copie). Le tracker simulé et la souris n'ont pas de caméra (`tracker.cap` absent) : rien n'est enregistré, sans erreur.

**Place disque.** Avant la passation, le banc estime la taille de la vidéo (débit du format × (`duree_max` + 180 s) × 1,5). Si le disque n'a pas cette place au-delà d'une réserve de 500 Mo (`ESPACE_MINI`), l'avertissement s'affiche sur l'écran d'accueil et dans la console. Pendant l'écriture, l'espace libre est vérifié toutes les 2 s : sous la réserve, l'enregistrement s'arrête (`arret_espace_disque`), la passation continue, et les résultats ont encore la place d'être écrits.

**Choix du format.** Mesures faites avec l'OpenCV du venv (4.x, FFmpeg) sur 150 images 640x480 d'un visage (photos de test d'OpenCV et scikit-image), avec de petits mouvements sous-pixel et un bruit de capteur gaussien σ = 2 et 4 niveaux. L'effet sur les landmarks est l'écart moyen des iris (468, 473) entre MediaPipe sur l'image d'origine et sur l'image décodée. Référence : la même scène avec un autre tirage du bruit de capteur déplace déjà les iris de 0,18 à 0,69 px.

| Format | Mo/min (30 img/s) | Encodage | Iris déplacé | Remarque |
| --- | --- | --- | --- | --- |
| FFV1 (sans perte) | 750 – 910 | 31 – 64 ms/img | 0 | trop lent : plus que la période d'une image |
| HuffYUV `HFYU` (sans perte) | 970 – 1220 | 3 – 8 ms/img | 0 | `--video sans-perte` |
| **MJPG qualité 95** (encodeur d'OpenCV) | **150 – 220** | 5 – 9 ms/img | 0,14 – 0,58 px | **défaut** ; PSNR 35 – 39 dB |
| MJPG (FFmpeg, qualité par défaut) | 45 – 75 | 4 – 9 ms/img | 0,25 – 0,67 px | |
| MPEG-4 `mp4v` / `XVID` | 8 – 19 | 4 – 9 ms/img | 0,24 – 0,88 px | compression entre images |
| H.264 `avc1` | – | – | – | absent de cet OpenCV |

Le défaut est **MJPG qualité 95** (`CAP_OPENCV_MJPEG`) : l'encodeur interne d'OpenCV existe dans toutes les versions, Raspberry Pi compris, sans dépendre de FFmpeg. Sa perte déplace les iris moins qu'un nouveau tirage du bruit de capteur, et chaque image est compressée seule : pas de pompage d'une image clé à l'autre, qui fausserait les mesures de stabilité image par image (RMS, pics). Une passation (≈ 4 à 5 min avec la calibration et les pauses) prend ≈ 0,7 à 1 Go en 640x480 (la taille croît avec la résolution et le bruit de l'image). Le format sans perte HuffYUV garantit des images identiques mais prend ≈ 1 Go/min, soit 4 à 6 Go par passation, et ≈ 20 Mo/s d'écriture, trop pour une carte SD de Raspberry Pi. Les formats plus compressés (mp4v) font gagner un facteur 10 en place, mais compressent entre les images. Si l'encodeur demandé manque, l'enregistrement repasse en MJPG. Pour comparer deux versions du tracker, toutes deux voient les mêmes images décodées : la comparaison reste équitable quel que soit le format, seule la valeur absolue diffère un peu de la passation en direct.

Limite : une webcam qui envoie déjà du MJPG a compressé l'image une première fois ; l'enregistrement ajoute une seconde compression (le flux de la caméra n'est pas recopié tel quel).

**Relecture.** `video.CameraVideo(chemin)` lit `camera.avi` et `camera_temps.csv` avec l'interface de `cv2.VideoCapture` qu'utilisent les trackers (`read`, `get`, `set`, `isOpened`, `release`, `getBackendName` = `VIDEO`). Après chaque `read()`, `t_image` et `lecture` donnent l'horodatage et le rang de lecture d'origine. `temps_reel=True` respecte les écarts entre les horodatages. `set` est refusé (rien à régler sur une vidéo). En fin de vidéo, `read()` retourne `(False, None)` et le tracker s'arrête comme sur une caméra débranchée. `video.brancher(tracker, CameraVideo(...))` remplace la caméra d'un tracker avant son premier `step()`.

Le **banc de rejeu** (§ 12.7) fait tourner un tracker sur cette vidéo.

### 12.7 Rejeu d'un tracker sur la vidéo

```bash
eyetracker-banc --rejouer resultats_banc/2026-12-18_10h00_v2        # même tracker que la passation
eyetracker-banc --rejouer resultats_banc/2026-12-18_10h00_v2 --v1   # un autre tracker sur les mêmes images
eyetracker-banc --rejouer DOSSIER --nom filtre_fort config/essai.yaml   # autre configuration, nom de sortie
eyetracker-banc --comparer DOSSIER DOSSIER/rejeu_v2_master DOSSIER/rejeu_v2_v2.e-vertical-drift
eyetracker-banc --rejouer DOSSIER --modele eth-xgaze-r18:fusion  # tracker « modèle de regard » (§ 6.13)
```

Le rejeu fait tourner le code **de la branche courante** sur les images d'une passation, aux instants d'origine, et écrit `DOSSIER/rejeu_<nom>/` (`mesures.csv`, `session.json`, `rapport.html`, `resultats.json`). `--analyser` et `--comparer` le lisent comme une passation. Par défaut `<nom>` vaut `<tracker>_<branche git>` : on rejoue une même passation depuis chaque branche, puis on compare les dossiers. Le tracker est celui de la passation, sauf avec `--v1`, `--v2` ou `--modele NOM[:fusion|:hybride]`. Pour une passation faite avec `--modele`, il est relu dans `session.json` (clé `modele`, écrite par le banc ; à défaut, le nom `regard-NOM[-fusion]` est décodé par `rejeu.tracker_de_la_session`), et le dossier de sortie s'appelle `rejeu_regard-NOM[-fusion]_<branche>`. La configuration est la copie faite au début de la passation (`config_passation.yaml`), sauf si on en donne une. Si ce code ne sait pas la lire, le rejeu prend `config/` et le signale.

**Ce que la passation enregistre en plus de la vidéo** (`chronologie.Journal`, seulement quand la vidéo est enregistrée). Le journal enveloppe, sur l'instance du tracker, `step()` et les commandes (`start_calibration`, `cancel_calibration`, `recenter`, `reset`, `add_calibration_point`…). Ni le tracker ni `Passation` ne changent.

| Fichier | Contenu |
| --- | --- |
| `chronologie.csv` | Une ligne par `step()` : `pas`, `lecture` (rang de l'image, comme dans `camera_temps.csv`), `t` (`tracker.now` en pleine précision), `calibration` (numéro de la calibration en cours, 0 hors calibration), `cal_x`, `cal_y` (cible affichée, d'après `calibration_state()`), `cal_idx`, `cal_t0`, `cal_retries` (état de la machine de calibration), `cal_type` (type de la cible, attribut `kind` : `fix` ou `head` ; vide pour la calibration v1 ; absent des chronologies plus anciennes) |
| `commandes.json` | Chaque commande : `pas` (step au début duquel elle s'exécute ; une commande reçue pendant un step vaut pour le suivant), `t` (instant de l'appel), `nom`, `args`, `kw` |
| `config_passation.<ext>` | Copie du fichier de configuration utilisé |
| `session.json`, clé `chronologie` | Nombre de pas et de calibrations, `start_time` du tracker (origine des horodatages MediaPipe), version du code (commit, branche, fichiers modifiés) |

**Le temps.** Pendant le rejeu, l'attribut `time` de chaque module du paquet `eyetracker` est remplacé par une `rejeu.Horloge`. Sa méthode `monotonic()` rend l'instant d'origine du step en cours (colonne `t`), ou l'instant d'appel pendant une commande rejouée. Le reste du module `time` est inchangé. Le filtre One Euro, la durée des cibles de calibration, les clignements, la recalibration et les horodatages MediaPipe (`start_time` repris de la passation) voient donc exactement les instants d'origine, sans aucune modification des trackers. Le rejeu tourne aussi vite que le tracker calcule (× 35 à 40 sur les tests, où le détecteur est factice ; avec MediaPipe, environ le temps de calcul du tracker). Ce remplacement vaut pour tout le processus : le rejeu doit y tourner seul. Les trackers sont construits pendant le remplacement, avec `ouvrir_camera` qui rend la vidéo (`rejeu.camera_imposee`), et `calibration_file` à `None` : le rejeu n'écrit jamais dans `calibration/`.

**Les commandes** sont rejouées avant le même step, horloge à leur instant d'appel (`add_calibration_point` sans `t` reprend donc le même instant). Une commande tombée sur une image perdue à l'enregistrement passe avant l'image suivante. `load_calibration` et `save_calibration` sont ignorées.

**Les cibles de calibration.** Le tirage aléatoire des cibles est remplacé, juste après la création de la calibration, par les cibles affichées pendant la passation (`imposer_cibles` : `targets` de `utils.Calibration`, `steps` de `utils_v2.Calibration3D`). Avant chaque step, `idx`, `t0` et `retries` de la machine de calibration sont recalés sur leur valeur d'origine après le step précédent (`recaler_calibration`). Pour le même tracker, ce recalage ne change rien. Pour une variante qui garde ou rejette un point autrement, la calibration suit quand même la chronologie de la vidéo : un point que l'original a gardé et qu'elle voudrait refaire est passé, et ses échantillons ne comptent que pour la cible réellement affichée. Si la calibration d'origine se termine alors que celle du rejeu continue (protocole plus long, comme les cibles « tête » de la v2 sur une passation v1), elle est terminée au step suivant (`terminer_calibration`), avec les seuls points vus. `session.json` du rejeu compte les images recalées (`calibration_recalee`), celles où la cible du rejeu diffère de celle affichée (`calibration_differente`) et les fins forcées. **Rejeu par un tracker d'un autre protocole** (passation v2 rejouée par le tracker « modèle de regard » aux 9 cibles fixes, ou l'inverse ; passation v2 rejouée en v1). Grâce à `cal_type`, `protocole_different` le détecte : la vidéo a plus de cibles que la calibration rejouée, ou une cible n'y a pas le même type (une calibration sans type, comme celle du v1, n'a que des cibles « fix »). La liste de cibles du tracker rejoué est alors **remplacée en entier** par celle de la vidéo, avec les types d'origine (`steps`) : la calibration suit exactement les cibles affichées, `calibration_differente` reste à 0 et rien n'est terminé de force. Son seuil de cibles fixes validées (`min_points`, s'il existe) est ramené au plus au nombre de cibles fixes de la vidéo moins 2 (une v2 qui en exige 10 accepte une passation à 9 cibles), et les consignes de plissement sont oubliées (on ne sait pas où l'utilisateur a plissé les yeux). Le modèle ajusté reste celui du tracker rejoué. Sans `cal_type` (chronologie ancienne), les cibles sont remplacées une à une comme avant. **Une branche qui change le protocole de calibration** (autre classe, autres attributs) doit compléter `imposer_cibles` et `ETAT_CALIBRATION`. Sinon, ses cibles ne sont pas imposées et `calibration_differente` le signale.

**Les mesures** sont prises aux mêmes images que dans la passation (même `t`), attribuées au même essai, par le même `Passation._enregistrer` (les colonnes ajoutées par une branche suivent). `t_sortie` et `t_affiche` sont ceux d'origine : le rejeu ne mesure pas le temps de calcul. La latence rapportée reste donc celle de la passation, plus l'éventuel retard d'image propre au tracker rejoué (`t_capture`). Les cibles du protocole et la fin des essais de sélection sont celles de `session.json` : un tracker rejoué qui « cliquerait » plus tôt ne raccourcit pas l'essai.

**Fidélité.** `session.json` du rejeu donne, dans `rejeu.ecart_original`, l'écart image par image entre le regard d'origine et le regard rejoué (médiane, p95, max en px, et nombre d'images dont la validité diffère). Mesuré dans `tests/test_banc_rejeu.py` (et `tests/test_banc_rejeu_modele.py` pour le tracker « modèle de regard », avec un estimateur factice et un visage synthétique en 3D), sur une passation complète faite par `app.main` (calibration v1 réelle avec un point refait, clignements), avec une caméra et un détecteur synthétiques. Un second test y ajoute un recentrage et un point de recalibration au clic, rejoués à l'identique.

| Vidéo | Écart médian | p95 | max | Validité différente |
| --- | --- | --- | --- | --- |
| Sans perte (HuffYUV) | 0,0004 px | 0,0006 px | 0,0007 px | 0 |
| MJPG qualité 95 | 0,3 px | 1,1 px | 1,8 px | 0 |

Sans perte, l'écart restant est l'arrondi à 10⁻⁶ de `mesures.csv` : le rejeu est exact, calibration comprise (même erreur validée). Même résultat pour le tracker « modèle de regard », seul ou en fusion, avec le réseau une image sur 2 (médiane 0,0004 px, max 0,0007 px) : le réseau tourne sur les mêmes images qu'à l'enregistrement, car le découpage « une image sur N » suit un compteur d'images avec visage, remis à zéro à la création du tracker, et le filtre de fusion lit l'instant de l'image (horloge du rejeu). Les rejeux croisés v2 → modèle, v2 → fusion et fusion → v2 calibrent sur les cibles de la vidéo et produisent un `mesures.csv` analysable.

**Vitesse avec le vrai réseau** (`eth-xgaze-r18`, 2 fils, PC chargé, vidéo synthétique où MediaPipe est factice) : 22 ms par image en fusion avec le réseau à chaque image, 10 ms avec une image sur 3, 2 ms pour la v2. Sur une vraie vidéo, ajouter ≈ 13 ms de MediaPipe par image : ≈ 35 ms par image (à peu près le temps réel à 30 images/s) avec le réseau à chaque image, ≈ 23 ms avec une image sur 3, ≈ 15 ms pour la v2. En MJPG, l'écart vient seulement de la compression des images. Sur une vraie vidéo, MediaPipe ajoute la perte MJPG sur les landmarks (≈ 0,2 à 0,7 px d'iris, § 12.6).

Limites : les images perdues à l'enregistrement (`perdues` > 0) ne sont pas rejouées, et le filtre voit un trou que l'original n'avait pas (`images_perdues_enregistrement`). Une passation enregistrée avant le journal (sans `chronologie.csv`) ne se rejoue pas. Seuls les trackers v1, v2, « modèle de regard » (`--modele`) et leurs variantes de branche se rejouent, pas la simulation ni la souris.

---

## 13. Prototypes (`prototypes/`)

Ces fichiers sont les étapes qui ont mené à `src/eyetracker/`. Ils ne sont plus utilisés par l'interface.

| Fichier | Ce qu'il fait |
| --- | --- |
| [prototypes/main.py](../prototypes/main.py) | Premier prototype **sans calibration** : grille 3×3. La position de l'iris dans l'orbite (ratio entre les coins et les paupières) est seuillée directement en zones (`H_SPLITS`, `V_SPLITS`), avec une moyenne exponentielle (0,35) et une fixation de 0,8 s. Suppose une tête immobile. |
| [prototypes/test_xav.py](../prototypes/test_xav.py) | Tracker « précision » autonome : repère de l'œil, blendshapes, compensation de la tête, calibration 16 points + ridge + LOPO, One Euro, gel au clignement. `src/eyetracker/utils.py` en est la version découpée en briques réutilisables. |
| [prototypes/landmarks_visu.py](../prototypes/landmarks_visu.py) |
| [prototypes/Commandes.py](../prototypes/Commandes.py) | Premières commandes KNX (`knxtool groupswrite`) codées en dur, remplacées par les actions `knx_*`. | Affiche en direct les landmarks MediaPipe sur l'image de la webcam (outil de visualisation). |

---

## 14. Points d'attention et limites connues

- **Clavier non branché** : `touches` et `ecrire` ne font qu'afficher dans la console (§ 11.5). La table AZERTY d'`ecrire` pour uinput est prête (`azerty.py`).
- **Calibration sauvegardée liée à la fenêtre** : le regard est normalisé dans la fenêtre ; une calibration faite en plein écran et rechargée dans une fenêtre de taille différente (ou après avoir déplacé l'écran / la caméra) est faussée. Recalibrer (C) dans ce cas.
- **Seuils de qualité** : les seuils de luminosité et d'instabilité sont des valeurs raisonnables, pas encore réglées avec de vrais utilisateurs.
- **Valeurs par défaut incohérentes** : l'en-tête de `config.yaml` affirme que « les valeurs écrites ici SONT les valeurs par défaut », mais plusieurs diffèrent de `DEFAUTS` dans `config.py` (plein écran, bandes, zone morte, recalibration ; tableau § 10.3). Supprimer une ligne du YAML ne redonne donc pas la valeur écrite.
- **En-tête comptée comme première ligne** : pour `zone_at`, regarder la bande d'en-tête au-dessus d'une case de la première ligne vise cette case.
- **Erreur inattendue dans une séquence** : une `ErreurAction` interrompt la séquence, mais une autre exception (bug, programme introuvable pour `lancer`…) affiche « Erreur : … » et **laisse continuer** les étapes suivantes.
- **Décalage après certains clignements** : au banc du 9/12 (13h14, fixation 7), le regard brut lui-même est resté décalé d'environ 250 px pendant 0,7 s après un clignement. `SortieRegard` ne corrige pas ce cas : ce n'est pas une image isolée.
- **Retard d'une image** : le tampon de `SortieRegard` ajoute ≈ 40 ms au regard, en échange du rejet des images aberrantes avant un clignement.
- **Exposition fixe non testée** : `avance.exposition_camera` est codée et testée sans caméra, mais pas encore sur une vraie webcam ; l'unité dépend du pilote.
- **Degrés dans l'application** : la largeur physique de l'écran n'y est pas connue, l'erreur de calibration ne s'affiche donc qu'en pixels (le banc, lui, renseigne `largeur_ecran_cm`).
- **v2 : ouverture des yeux non validée en conditions réelles** : le terme `ap` (§ 6.7) est testé sur données synthétiques, pas encore avec une vraie caméra. Les calibrations v2 sauvegardées avant son ajout (23 paramètres, pas de `ap_ref`) sont refusées (« autre version ») : recalibrer. Un plissement trop appuyé peut être pris pour un clignement et écarter des images.
- **v2 : calibrations d'avant la correction de `bv`** : la v2 lisait `feats[2]` (`fl`, qui dépend des paupières) à la place de `bv` (`feats[3]`). Corrigé : les anciennes calibrations v2 sont refusées (« autre version ») et il faut recalibrer. Les calibrations v1 ne sont pas concernées.
- **v2 : dérive après la calibration** : sur les passations du 14 et du 16/12, le regard dérivait vers le haut dans la minute suivant la calibration. La correction de `bv` est la piste principale, pas encore confirmée par une passation. En attendant, le contrôle de dérive (§ 6.9) prévient l'utilisateur, et la mise en place de la recalibration au clic (§ 6.10) accélère la correction.
- **Géométrie supposée** : champ de la caméra de 60°, IPD de 6,3 cm, rayon du globe de 1,15 cm, écran dans le plan de la caméra. La calibration en corrige une partie (focale, inclinaison de l'écran, gains), mais une webcam très grand-angle ou un écran très éloigné de la caméra dégradent le résultat.
- **Tests limités** : `tests/` couvre la configuration, l'analyse des actions, le filtre One Euro, la table AZERTY, le diagnostic de qualité, la sortie du regard (clignements, sauts, filtre), le `Selecteur` (tolérance de sortie), le poids de la recalibration au clic, les contrôles de fin de calibration, le banc de mesure (sur tracker simulé), la sauvegarde de la calibration (trackers construits avec une caméra et un détecteur factices, sans visage) et l'en-tête de l'interface ; pas encore la géométrie v2 ni le suivi sur un vrai visage.
