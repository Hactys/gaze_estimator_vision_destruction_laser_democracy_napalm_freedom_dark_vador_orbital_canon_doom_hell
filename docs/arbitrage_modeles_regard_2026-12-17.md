# Modèles de regard préentraînés : arbitrage du 17 décembre 2026

Ce compte rendu répond à la question de la branche `v2.f-gaze-model` (voir
[BUT_BRANCHE.md](BUT_BRANCHE.md)) : un modèle « appearance-based » vaut-il mieux que la mesure de
l'iris de la v2, en particulier pour la verticale, et lequel choisir ? Mode d'emploi des outils :
[modeles_regard.md](modeles_regard.md).

## 1. En bref

- **Oui, sur images fixes.** Sur 1 796 images de MPIIFaceGaze (15 personnes, 60 sessions), avec la
  même calibration courte de 9 points pour tous, **ETH-XGaze ResNet-18** (`eth-xgaze-r18`) fait une
  erreur verticale de **3,3°** contre **5,6°** pour la v2 (× 0,59), horizontale de 3,2° contre 4,3°,
  et un rapport V/H de **1,02** contre 1,31. Il fait mieux que la v2 en vertical pour **les
  15 personnes**.
- **Il est aussi plus stable** : sous un bruit de capteur simulé, le point prédit bouge de 17 × 19 px
  contre 88 × 35 px pour la v2. La mesure de l'iris, qui tient en quelques pixels, est très sensible
  au bruit. Un réseau qui lit toute la région de l'œil l'est beaucoup moins.
- **Les autres modèles sont moins bons.** GazeTR vient ensuite (V 4,1°), puis L2CS-Net ResNet-50 et
  MobileGaze ResNet-50 (V 4,0 et 4,2°, mais 8 fois plus coûteux). Les petits modèles Gaze360
  (MobileNet-V2, MobileOne-S0) ne font pas mieux que la v2.
- **L'hybride ne sert à rien** : garder l'horizontale de l'iris et prendre la verticale du modèle
  donne moins bien que le modèle seul (5,8° contre 5,1° au total pour ETH-XGaze).
- **Les limites sont fortes** : ce sont des images fixes et uniques, de webcams de portables, avec
  une calibration sur 9 images isolées. Ces conditions défavorisent la v2 bien plus que le banc réel
  (1,0° × 1,4° en validation le 16/12). Et sur des images fixes, on ne mesure **pas la dérive
  verticale**, qui est le défaut principal de la v2 en usage.
- **Coût** : 20 ms par image sur le PC avec 2 fils (45 Mo de poids). C'est 35 à 50 ms dans le
  tracker quand la machine est chargée. Sur le Pi 5, on estime 80 à 180 ms par image : ça ne tient
  pas 30 images/s, il faudra mesurer, et sans doute alléger.
- **Licences** : tous les poids viennent de données **non commerciales** (ETH-XGaze, Gaze360,
  MPIIFaceGaze). C'est acceptable pour le projet ISAE, pas pour un produit.

**Recommandation : retenir `eth-xgaze-r18` (fusion « modele ») comme candidat**, et le confirmer
par des passations réelles au banc (§ 6) avant de le préférer à la v2. Confiance : **moyenne** pour
« plus précis et plus stable que la v2 en vertical » ; **faible** pour « la dérive verticale
disparaît », qui n'a pas pu être mesurée ; **faible** pour l'usage sur Raspberry Pi 5 sans
optimisation.

## 2. Ce qui a été fait

- **Architecture** (`src/eyetracker/regard/`, § 6.13 de [FONCTIONNEMENT.md](FONCTIONNEMENT.md)) :
  - une interface d'estimateur qui renvoie un vecteur de regard dans le repère caméra ;
  - des adaptateurs ONNX pour 8 modèles ;
  - un tracker `GazeTrackerModele`, qui est la v2 dont les angles des yeux viennent du réseau
    (`--modele NOM` dans `eyetracker` et `eyetracker-banc`) ;
  - une calibration courte de 10 paramètres ;
  - la conversion sûre des poids ;
  - le banc d'arbitrage.
- **Modèles essayés** : les 8 du registre, tous convertis et mesurés (§ 4).
- **Données** : un sous-ensemble de MPIIFaceGaze (Zhang et al., 2017, CC BY-NC-SA 4.0). Il compte
  15 personnes, 4 jours chacune et 30 images tirées au hasard par jour, soit 1 800 images ; MediaPipe
  a trouvé un visage dans 1 796. Seuls 127 Mo des 942 Mo de l'archive ont été téléchargés, par
  requêtes HTTP Range. Chaque image donne la cible regardée sur l'écran et sa position 3D dans le
  repère de la caméra, avec la caméra et l'écran calibrés.

## 3. Protocole

Le détail est dans [modeles_regard.md](modeles_regard.md), § 4.

- **Une session = une personne, un jour** (60 sessions d'environ 30 images). Calibration sur K
  images de la session, choisies bien réparties sur l'écran ; test sur les autres images
  (1 256 images de test pour K = 9).
- **Toutes les méthodes passent par le même modèle géométrique** (celui de la v2 : pose de la tête,
  rayon de regard, plan de l'écran). Seuls changent les angles œil/tête en entrée :
  - « v2 » : angles de l'iris ;
  - « NOM » : angles du réseau ;
  - « NOM+v2 » : horizontale de l'iris, verticale du réseau.
- **Deux calibrations** :
  - « courte » : affine de l'écran, plus offset et gain des deux angles, soit 10 paramètres ;
  - « complète » : les 25 paramètres de la v2.
- **Erreurs** :
  - angulaires, en degrés : le point prédit est replacé en 3D sur l'écran du jeu de données et
    comparé à la cible, vue depuis le centre du visage ;
  - en px de l'écran du jeu (environ 3,5 px par mm, soit environ 30 px par degré à 50 cm).
- **Stabilité** : une image sur 6 est rejouée avec 4 perturbations (bruit σ = 3, décalage d'un
  demi-pixel, ± 5 % de luminosité). On mesure la dispersion du point prédit, après calibration.

## 4. Résultats

### 4.1 Calibration courte, 9 points (configuration retenue)

| Méthode | H ° | V ° | V/H | total ° | px (x / y) | stabilité x / y px |
| --- | --- | --- | --- | --- | --- | --- |
| **v2** (iris) | 4,26 | 5,56 | 1,31 | 7,83 | 228 / 243 | 88 / 35 |
| **eth-xgaze-r18** | **3,20** | **3,27** | **1,02** | **5,12** | **133 / 139** | **17 / 19** |
| eth-xgaze-r18+v2 (hybride) | 3,64 | 3,74 | 1,03 | 5,81 | 151 / 159 | 27 / 19 |
| gazetr | 3,11 | 4,06 | 1,31 | 5,68 | 128 / 171 | 21 / 23 |
| l2cs-r50 | 4,65 | 4,03 | 0,87 | 6,87 | 196 / 175 | 31 / 27 |
| mobilegaze-r50 | 4,13 | 4,22 | 1,02 | 6,58 | 172 / 181 | 47 / 43 |
| mobilegaze-r18 | 6,16 | 4,80 | 0,78 | 8,64 | 263 / 209 | 73 / 54 |
| mobilegaze-mnv2 | 6,02 | 4,67 | 0,78 | 8,52 | 252 / 200 | 75 / 57 |
| mobilegaze-mobileone | 5,71 | 5,33 | 0,93 | 8,67 | 242 / 228 | 86 / 70 |
| *mpiifacegaze-r14 (p00 seul, voir § 5)* | *0,77* | *1,01* | — | *1,42* | — | *5 / 8* |

Avec 16 points (calibration courte), tout s'améliore un peu et l'ordre reste le même :

| | v2 | ETH-XGaze |
| --- | --- | --- |
| H | 3,65° | 2,79° |
| V | 4,67° | 2,99° |
| total | 6,58° | 4,57° |

Pour GazeTR : H 2,56°, V 3,63°, total 4,95°.

La **calibration complète** (25 paramètres) est nettement moins bonne avec si peu de points (v2 :
13,6° avec 9 points, 7,7° avec 16) : elle surapprend sur des images isolées. Ce n'est pas le cas en
usage, où chaque cible réunit une trentaine d'images. Pour les modèles, la calibration courte suffit
et doit rester la règle (c'est celle du tracker `--modele`).

**Par personne** (9 points, calibration courte) :

| Méthode | V médian | V min | V max | V meilleur que la v2 |
| --- | --- | --- | --- | --- |
| v2 | 5,4° | 4,1° | 7,8° | — |
| eth-xgaze-r18 | 3,3° | 1,9° | 4,9° | 15 personnes sur 15 |
| gazetr | 4,2° | 1,9° | 6,4° | 13 sur 15 |
| l2cs-r50 | 3,6° | 2,7° | 7,0° | 14 sur 15 |
| mobilegaze-r50 | 3,8° | 2,5° | 6,8° | 13 sur 15 |
| mobilegaze-mobileone | 5,0° | 3,9° | 7,5° | 8 sur 15 |

### 4.2 Sans calibration, coût, licences

| Modèle | Sans calibration H / V / total ° | Biais V ° | Poids | GFLOP | ms PC 1 / 2 / 4 fils | Pi 5 estimé | Licence des poids / données |
| --- | --- | --- | --- | --- | --- | --- | --- |
| eth-xgaze-r18 | 3,9 / 7,2 / 8,7 | −6,0 | 45 Mo | 3,6 | 35 / 20 / 20 | 80–180 ms | MIT annoncée ; ETH-XGaze CC BY-NC-SA |
| gazetr | 3,9 / 7,8 / 9,3 | −6,8 | 46 Mo | 3,6 | 34 / 18 / 11 | 80–180 ms | aucune licence ; ETH-XGaze CC BY-NC-SA |
| l2cs-r50 | 4,9 / 6,7 / 9,1 | −2,7 | 95 Mo | 32,7 | 294 / 156 / 102 | 0,7–1,6 s | MIT + Gaze360 (NC) |
| mobilegaze-r50 | 5,9 / 5,2 / 8,8 | +1,8 | 95 Mo | 32,7 | 306 / 170 / 97 | 0,7–1,6 s | MIT + Gaze360 (NC) |
| mobilegaze-r18 | 7,4 / 6,9 / 11,0 | +0,9 | 45 Mo | 14,5 | 126 / 63 / 35 | 0,3–0,7 s | MIT + Gaze360 (NC) |
| mobilegaze-mnv2 | 6,6 / 6,9 / 10,5 | −0,3 | 10 Mo | 2,4 | 33 / 19 / 18 | 50–120 ms | MIT + Gaze360 (NC) |
| mobilegaze-mobileone | 7,1 / 8,7 / 12,3 | +2,3 | 5 Mo | 2,2 | 22 / 13 / 8 | 50–110 ms | MIT + Gaze360 (NC) |
| mpiifacegaze-r14 | (biaisé, § 5) | | 12 Mo | 2,8 | 27 / 15 / 9 | 60–140 ms | MIT annoncée ; MPIIFaceGaze CC BY-NC-SA |

Les temps PC sont ceux de l'inférence seule, sur une machine à 8 cœurs partagée avec d'autres
calculs. Dans le tracker, sur la même machine chargée, le réseau ETH-XGaze a pris 47 ms par image et
le pas complet 92 ms (35 ms sans le réseau). Il faudra mesurer ce coût sur une machine au repos
(§ 6).

Le Pi 5 est estimé à partir des GFLOP et d'un débit effectif de 20 à 45 GFLOP/s ; ce n'est pas une
mesure.

## 5. Limites

1. **Images fixes et uniques.** Il n'y a ni vidéo ni durée : la **dérive verticale** des passations
   v2 (140 à plus de 1000 px/min) ne peut pas être évaluée ici. On peut supposer qu'un réseau qui lit
   la paupière et l'iris ensemble est moins sensible au relâchement des paupières, mais ce n'est pas
   démontré. Il a pu apprendre lui aussi que « paupière basse » veut dire « regard bas ».
2. **Conditions défavorables à la v2** :
   - des webcams de portables de 2015 (1280 × 720) ;
   - des visages à environ 50 cm, donc un iris de quelques pixels ;
   - une calibration sur 9 images isolées au lieu de 1,5 s par cible ;
   - pas de phase « tête en mouvement ».

   Les chiffres absolus de la v2 (7,8°) sont donc loin de ceux du banc réel (2,9° en usage le 16/12).
   L'avantage relatif des modèles pourrait se réduire avec la caméra de l'utilisateur et une vraie
   calibration.
3. **Stabilité simulée** : le bruit ajouté imite le bruit du capteur, pas les micro-mouvements des
   yeux, ni le lissage de MediaPipe en mode vidéo.
4. **MPIIFaceGaze n'est pas neutre** :
   - `mpiifacegaze-r14` a été entraîné sur ces données. Son 1,0° en vertical sur p00 (contre 1,7°
     sur les autres personnes) laisse penser que p00 a lui aussi été vu à l'entraînement : ce
     modèle est hors concours ;
   - aucun des autres modèles n'a vu MPIIFaceGaze à l'entraînement.

   Le chiffre montre tout de même qu'un modèle entraîné sur des images proches de l'usage atteint
   1°. Un réglage fin sur les calibrations de l'utilisateur est une piste.
5. **Prétraitement approché** :
   - la pose de tête vient du modèle de tête de la v2 (échelle fixée par la distance
     inter-pupillaire moyenne), pas de la calibration du jeu ;
   - les boîtes de visage (L2CS, MobileGaze) viennent des landmarks MediaPipe, pas de RetinaFace.

   Les biais sans calibration (−6° en vertical pour ETH-XGaze) en viennent probablement ; la
   calibration les absorbe.
6. **Conventions vérifiées sur les données** : les sorties de GazeTR sont dans l'ordre (yaw, pitch).
   Cela a été découvert pendant l'arbitrage et corrigé (commit `c258cee`). Les signes et l'ordre des
   autres modèles sont confirmés par les corrélations avec la vérité (pentes de 0,67 à 0,84).
7. **Versions** : le banc a utilisé MediaPipe 1.4 (venv séparé), l'application 1.0.1.
8. **Test temporel instable** : `tests/test_iris_ellipse.py::test_affiner_iris_assez_rapide_pour_le_temps_reel`
   échoue quand la machine est chargée (11 ms par œil au lieu de 8). Il échoue aussi sur le commit de
   départ de la branche : ce n'est pas une régression.

## 6. Passations à faire pour confirmer

Sur la machine de l'utilisateur, avec la vraie caméra. Une fois, dans un environnement séparé,
préparer les poids (voir [modeles_regard.md](modeles_regard.md), § 2) :

```bash
PYTHONPATH=src ../venv-gaze/bin/python -m eyetracker.regard preparer eth-xgaze-r18
```

Puis, dans le venv de l'application (onnxruntime y est déjà installé ; depuis ce worktree, remplacer
`eyetracker-banc` par `PYTHONPATH=src venv/bin/python -m eyetracker.banc`), alterner la v2 et le
modèle, au moins deux passations chacun, dans la même séance et la même lumière :

```bash
eyetracker-banc --v2 --recal-direct
eyetracker-banc --modele eth-xgaze-r18 --recal-direct
eyetracker-banc --v2 --recal-direct
eyetracker-banc --modele eth-xgaze-r18 --recal-direct
eyetracker-banc --comparer resultats_banc/<v2_a> resultats_banc/<regard_a> resultats_banc/<v2_b> resultats_banc/<regard_b>
```

À lire dans les rapports :

- exactitude y et rapport y/x ;
- **dérive verticale en px/min** : c'est le point que cet arbitrage n'a pas pu trancher ;
- omissions et mauvaises cases ;
- stabilité en fixation ;
- latence, et images par seconde du tracker (le réseau ajoute 20 à 50 ms par image).

Si l'exactitude verticale et la dérive sont meilleures avec le modèle, faire aussi :

```bash
eyetracker-banc --modele eth-xgaze-r18:hybride --recal-direct   # contrôle : doit être moins bon
eyetracker --modele eth-xgaze-r18                               # usage réel quelques minutes
```

Sur le Raspberry Pi 5, copier `models/regard/eth-xgaze-r18.onnx` et mesurer d'abord le débit :

```bash
python -c "from eyetracker.regard.arbitrage import mesurer_temps; print(mesurer_temps('eth-xgaze-r18', (1, 2, 4)))"
```

Au-delà d'environ 60 ms, il faudra :

- soit lancer le réseau une image sur deux ;
- soit le quantifier en int8 ;
- soit le faire tourner dans un fil séparé, l'iris de la v2 servant entre deux estimations.

## 7. Annexe : reproduire

```bash
PYTHONPATH=src ../venv-gaze/bin/python -m eyetracker.regard extraire-mpii ../venv-gaze/donnees/mpiifacegaze
OMP_NUM_THREADS=2 PYTHONPATH=src ../venv-gaze/bin/python -m eyetracker.regard arbitrer \
    ../venv-gaze/donnees/mpiifacegaze --sortie resultats_banc/arbitrage_regard
```

Durée : environ 55 min sur 2 fils, dont 18 pour les mesures de la v2 (MediaPipe sur 1 800 images et
1 200 variantes) et 12 pour chaque ResNet-50. Les tableaux complets (4 calibrations × 17 méthodes)
sont dans `resultats_banc/arbitrage_regard/synthese.md` et `resultats.json`.
