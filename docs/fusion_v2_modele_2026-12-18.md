# Fusion de la v2 et du modèle de regard : compte rendu du 18 décembre 2026

Ce compte rendu répond à la question de la branche `v2.f.2-fusion-v2-modele` (voir
[BUT_BRANCHE.md](BUT_BRANCHE.md)) : combiner la v2 (iris + géométrie) et le modèle de regard
ETH-XGaze ResNet-18 vaut-il mieux que le modèle seul, et le réseau peut-il ne tourner qu'une image
sur N ? Fonctionnement : § 6.13 de [FONCTIONNEMENT.md](FONCTIONNEMENT.md). Arbitrage des modèles :
[arbitrage_modeles_regard_2026-12-17.md](arbitrage_modeles_regard_2026-12-17.md).

## 1. En bref

- **La fusion fait mieux que le modèle seul**, sur les mêmes images et avec la même calibration de
  9 points (1 256 images de test, 60 sessions de MPIIFaceGaze) :
  - erreur totale **4,75°** contre 5,12° (× 0,93) ;
  - horizontale **2,65°** contre 3,20° (− 17 %) ;
  - verticale 3,34° contre 3,27° (+ 2 %, dans la marge de 5 % fixée).

  Le gain vient de l'horizontale : les erreurs de la v2 et du modèle y sont presque indépendantes
  (corrélation 0,02). En vertical, la v2 est trop mauvaise sur ces images pour apporter quelque chose.
  La fusion apprend seule à le voir, et y donne peu de poids à la v2 (environ 0,2 en médiane).
- **L'hybride de v2.f reste le moins bon** (5,81°), et une moyenne 50/50 aussi (5,44°). Ce qui
  compte, c'est de pondérer selon la fiabilité.
- **Avec le réseau une image sur 3, on ne perd presque rien** (séquences construites, § 4.2) :
  - précision en fixation : 4,85°, comme avec le réseau à chaque image, contre 5,16 à 5,17° pour le
    modèle seul (à chaque image ou une sur 3) ;
  - coût du réseau divisé par 3 : 7 ms par image au lieu de 21 sur le PC ;
  - sur une image sur 5 : 4,90°.

  Le prix est payé juste après les saccades. Sur les 200 ms qui suivent, l'erreur passe de 4,9° à
  6,1° (une image sur 3), mais elle reste meilleure que celle du modèle seul sur une image sur 3
  (6,8°).
- **Le modèle corrige la dérive de la v2.** Avec une dérive verticale simulée de 6 °/min, l'erreur
  verticale de la fusion reste à 3,4°. Sans la correction du biais lent, elle monte à 3,8°, et la
  v2 seule à 7,9°.
- **Stabilité** : la dispersion en fixation reste celle du modèle filtré dans la plupart des
  sessions (médiane 6 × 7 px contre 7 × 8 px). Avec le réseau une image sur 3 ou 5, la **moyenne**
  monte à 22 × 11 px (32 × 15 px), à cause de quelques sessions où le bruit de l'iris est très
  lourd. Ce critère n'est pas rempli en moyenne (≤ 1,5 × le modèle) ; il l'est en médiane.
- **Coût** (PC, 2 fils, machine chargée) :
  - MediaPipe et la v2 : 13 ms par image ;
  - réseau : 21 ms par image ;
  - filtre de fusion : 0,05 ms par image.

  Une image coûte donc 34 ms avec le réseau à chaque image, et 20 ms avec le réseau une image sur 3.

**Recommandation : retenir `eth-xgaze-r18:fusion` à la place de `eth-xgaze-r18` seul**, avec le
réseau à chaque image sur le PC (`avance.modele_une_image_sur: 1`), et une image sur 3 sur le
Raspberry Pi 5 (à mesurer). Le confirmer par des passations réelles (§ 6).

Niveaux de confiance :
- **moyenne** pour « la fusion est au moins aussi juste que le modèle seul » : le résultat est
  mesuré, mais sur des images fixes, défavorables à la v2 ;
- **faible à moyenne** pour « une image sur 3 ne coûte presque rien en fixation » : c'est mesuré sur
  des séquences construites, pas sur de vraies vidéos ;
- **faible** pour la correction de la dérive en usage réel : la dérive est simulée, linéaire et
  verticale.

En usage réel, la v2 est bien meilleure que sur MPIIFaceGaze (1,0° × 1,4° en validation au banc).
La fusion lui donnera donc plus de poids, et son gain pourrait être plus grand qu'ici, surtout en
horizontal. Ce n'est pas démontré.

## 2. La fusion retenue

`fusion.FiltreFusion` (détail au § 6.13 de FONCTIONNEMENT.md). Chaque source a sa propre calibration
courte. Elle donne un point de l'écran dont l'erreur a deux parts, apprises à la calibration, par
axe :

- une part **systématique**, constante pendant une fixation (`sys`) : validation croisée par cible ;
- un **bruit** d'image (`bruit`) : dispersion robuste des images d'une même cible.

Le filtre fonctionne ainsi :

1. Il tient, depuis la dernière saccade, une moyenne à oubli exponentiel par source (0,5 s).
2. Le regard est la moyenne pondérée par l'inverse de sys² + bruit²/n. Le bruit se moyenne, pas
   l'erreur systématique : le réseau lancé une image sur N garde presque tout son poids.
3. Il détecte les saccades sur la source la plus fiable présente. Sur une image sans réseau, un saut
   de la v2 doit être confirmé par l'image suivante.
4. Il gonfle la variance de la v2 quand les deux sources sont en net désaccord (iris aberrant).
5. Il retire de la v2 son biais lent (moyenne sur 20 s de l'écart v2 − réseau, au-delà de son propre
   bruit).

Variantes essayées et écartées, ou gardées en option :

- **Poids fixes 85/15** (optimum global a posteriori) : − 2,5 % seulement, et il faudrait les régler
  à la main pour chaque caméra.
- **Variances par session sans rétrécissement** (« brut ») : à peu près aussi bon (4,76°), mais le
  vertical est un peu moins bon. Avec 9 cibles, une variance n'est connue qu'à ± 50 % près.
- **Rétrécissement vers les rapports mesurés sur MPII** (« mpii ») : 4,73°. C'est le meilleur
  vertical (3,26°), mais il suppose que la v2 est aussi mauvaise qu'ici, ce qui est faux en usage.
- **Retenu : rétrécissement vers la moyenne des deux sources** (« commun », 4,75°). Il ne suppose
  rien sur la meilleure des deux.
- **Sans correction du biais lent** : un peu meilleur sans dérive (4,82° contre 4,85°), nettement
  moins bon avec dérive (5,17° contre 4,89°). La correction est gardée : la dérive est le défaut
  connu de la v2.
- **Première version, sans confirmation des saccades de la v2 ni borne du bruit** : avec le réseau
  une image sur 3, les images aberrantes de l'iris passaient pour des saccades. L'erreur montait à
  5,28° et la dispersion à 167 × 49 px. Ces deux règles ont ramené l'erreur à 4,85°.

## 3. Protocole

Le banc est `regard/banc_fusion.py`. On le lance avec
`python -m eyetracker.regard fusion resultats_banc/arbitrage_regard`. Il réutilise les mesures de
l'arbitrage de v2.f : MediaPipe, les angles de l'iris et le regard d'ETH-XGaze sur les mêmes
1 796 images.

- **Calibration** : par session, sur 9 images bien réparties sur l'écran, avec l'ajustement court
  pour chaque source et pour l'hybride. Le test porte sur les autres images. Les `sys` viennent de la
  validation croisée sur les 9 images de calibration (8 pour ajuster, 1 pour tester). Le `bruit` vient
  des variantes perturbées de la session (voir ci-dessous). Aucune donnée de test ne sert à régler
  la fusion.
- **Images fixes** : `fusion.fusion_statique` sur chaque image de test, avec le réseau à chaque
  image.
- **Séquences construites** (MPIIFaceGaze n'a pas de vidéo) :
  - les images de test d'une session deviennent une suite de fixations de 0,8 à 1,5 s à
    30 images/s, sur 2 minutes (les images reviennent dans un nouvel ordre) ;
  - dans une fixation, chaque image répète le point prédit pour l'image fixe, c'est-à-dire son erreur
    systématique ;
  - on y ajoute un bruit d'image tiré des variantes perturbées de la session. Le bruit du capteur, le
    décalage d'un demi-pixel et la luminosité y sont pris ensemble, et les couples (v2, modèle) sont
    tirés ensemble pour garder leur corrélation ;
  - le réseau ne donne une estimation qu'une image sur N, avec une phase tirée au hasard ;
  - deux tirages par session, avec deux dérives verticales de la v2 : 0 et 6 °/min.
- **À armes égales** : toutes les méthodes « filtrées » passent par le même filtre de fixation
  (`FiltreFusion` à une source). Les méthodes « brutes » donnent la mesure de l'image, et le modèle
  y est maintenu entre deux estimations.
- **Métriques** :
  - erreurs angulaires horizontale, verticale et totale, en fixation établie (après 200 ms) ;
  - erreur de **transition** (les 200 ms qui suivent une saccade) ;
  - **stabilité**, en px de l'écran du jeu (≈ 30 px par degré) : écart-type du point dans une
    fixation, en moyenne et en médiane sur les fixations.

## 4. Résultats

### 4.1 Images fixes, réseau à chaque image

| Méthode | H ° | V ° | total ° | x / y px |
| --- | --- | --- | --- | --- |
| v2 | 4,26 | 5,56 | 7,83 | 228 / 243 |
| modèle seul (`eth-xgaze-r18`) | 3,20 | 3,27 | 5,12 | 133 / 139 |
| hybride de v2.f | 3,64 | 3,74 | 5,81 | 151 / 159 |
| moyenne 50/50 | 3,08 | 3,77 | 5,44 | 148 / 159 |
| fusion, variances brutes | 2,68 | 3,31 | 4,76 | 112 / 138 |
| **fusion retenue** (rétrécie vers la moyenne commune) | **2,65** | 3,34 | **4,75** | **110** / 139 |
| fusion, a priori MPII | 2,71 | 3,26 | 4,73 | 113 / 136 |

### 4.2 Séquences construites, sans dérive

| Méthode | réseau 1 image sur | H ° | V ° | total ° | transition ° | stabilité x / y px (moyenne ; médiane) | réseau ms/image (PC) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v2 filtrée | – | 4,33 | 5,60 | 7,90 | 9,27 | 30 / 11 ; 6 / 5 | 0 |
| hybride filtré | 1 | 3,74 | 3,75 | 5,90 | 7,51 | 36 / 5 ; 6 / 4 | 21,4 |
| modèle brut | 1 | 3,27 | 3,30 | 5,21 | 5,21 | 22 / 24 ; 22 / 24 | 21,4 |
| modèle filtré | 1 | 3,24 | 3,27 | 5,16 | 5,19 | 8 / 8 ; 7 / 7 | 21,4 |
| modèle filtré | 3 | 3,25 | 3,27 | 5,17 | 6,75 | 8 / 9 ; 7 / 8 | 7,1 |
| modèle filtré | 5 | 3,25 | 3,28 | 5,17 | 8,31 | 10 / 10 ; 8 / 9 | 4,3 |
| **fusion** | **1** | **2,74** | 3,37 | **4,85** | **4,89** | 7 / 7 ; 6 / 6 | 21,4 |
| **fusion** | 2 | 2,75 | 3,37 | 4,86 | 5,67 | 6 / 7 ; 6 / 6 | 10,7 |
| **fusion** | **3** | **2,75** | 3,36 | **4,85** | 6,13 | 22 / 11 ; 6 / 7 | **7,1** |
| **fusion** | 5 | 2,79 | 3,39 | 4,90 | 6,86 | 32 / 15 ; 7 / 7 | 4,3 |

### 4.3 Séquences construites, dérive verticale de la v2 de 6 °/min

| Méthode | réseau 1 image sur | H ° | V ° | total ° | transition ° |
| --- | --- | --- | --- | --- | --- |
| v2 filtrée | – | 4,32 | 7,86 | 9,88 | 11,10 |
| hybride filtré | 1 | 3,73 | 6,83 | 8,51 | 9,88 |
| modèle filtré | 3 | 3,25 | 3,27 | 5,17 | 6,75 |
| fusion sans correction du biais | 3 | 2,71 | 3,79 | 5,17 | 6,52 |
| **fusion** | **1** | 2,75 | 3,43 | **4,89** | 4,93 |
| **fusion** | **3** | 2,75 | 3,42 | **4,89** | 6,20 |
| **fusion** | 5 | 2,79 | 3,45 | 4,95 | 6,97 |

Pour l'hybride, la dérive simulée est appliquée à tout son point, alors que son vertical vient du
réseau : son chiffre avec dérive l'exagère et n'est pas à retenir. Sans dérive (§ 4.2), il reste de
toute façon moins bon que le modèle seul.

### 4.4 Coût par image

Mesures sur le PC, avec 2 fils de calcul, sur une machine chargée (charge ≈ 3 sur 8 cœurs) et des
images de 1280 × 720 :

| Étape | ms par image |
| --- | --- |
| MediaPipe (FaceLandmarker) | 12,9 |
| v2 : pose de la tête, angles de l'iris, modèle géométrique | 0,3 |
| réseau ETH-XGaze, prétraitement compris | 21,2 |
| filtre de fusion | 0,05 |
| **total, réseau à chaque image** | **≈ 34** |
| **total, réseau une image sur 3** | **≈ 20** (moyenne ; 34 sur l'image du réseau) |
| total, réseau une image sur 5 | ≈ 17,5 |

Sur le Raspberry Pi 5, on estime le réseau à 80 à 180 ms (§ 4.2 de l'arbitrage). Avec une image
sur 3, cela fait 27 à 60 ms par image en moyenne. Mais l'image du réseau reste longue, ce qui donne
une saccade de cadence toutes les 3 images. La prochaine étape serait de faire tourner le réseau
**dans un fil séparé**, la fusion recevant son estimation avec un peu de retard. Elle le supporte
déjà, puisqu'elle accepte une source absente à n'importe quelle image.

## 5. Limites

1. **Images fixes et séquences construites.** Il n'y a ni mouvement réel de l'œil ou de la tête
   pendant une fixation, ni lissage de MediaPipe en mode vidéo. L'erreur systématique de chaque image
   est figée, et le bruit d'image est simulé à partir de variantes perturbées. Les séquences mesurent
   le **coût du sous-échantillonnage** et la **logique** du filtre, pas une précision absolue.
2. **Conditions défavorables à la v2** (voir l'arbitrage, § 5) : webcams de portables, iris de
   quelques pixels, calibration sur 9 images isolées. En usage, la v2 est bien meilleure. Les poids
   s'adaptent seuls, mais le gain réel reste à mesurer.
3. **Dérive synthétique** : linéaire, verticale, de 6 °/min, et appliquée au point de la v2. La
   dérive réelle (paupières, posture) n'est pas forcément lente ni linéaire, et le réseau peut dériver
   lui aussi : la fusion suppose qu'il ne dérive pas.
4. **Bruit à queue lourde** : sur ces images, l'iris donne parfois des points aberrants (jusqu'à
   30 000 px). La stabilité moyenne avec le réseau une image sur N en souffre. Elle reste à vérifier
   en vidéo, où MediaPipe lisse et où `SortieRegard` rejette déjà des pics.
5. **Calibration** : dans le tracker, la v2 de la fusion a l'ajustement court (10 paramètres), comme
   au banc, pas les 25 paramètres de la v2 seule. Ce choix est fidèle à ce qui a été mesuré, mais il
   pourrait coûter un peu en horizontal à la v2 réelle.
6. **Un seul modèle** : la fusion n'a été mesurée qu'avec `eth-xgaze-r18`, le meilleur de
   l'arbitrage. Elle accepte n'importe quel modèle du registre.

## 6. Passations à faire pour confirmer

Sur la machine de l'utilisateur, avec la vraie caméra, les poids préparés (voir
[modeles_regard.md](modeles_regard.md), § 2) et onnxruntime. Depuis ce worktree, remplacer
`eyetracker-banc` par `PYTHONPATH=src venv/bin/python -m eyetracker.banc`.

**1. La fusion face au modèle seul et à la v2**, dans la même séance et la même lumière, en
alternant :

```bash
eyetracker-banc --modele eth-xgaze-r18:fusion --recal-direct
eyetracker-banc --modele eth-xgaze-r18 --recal-direct
eyetracker-banc --v2 --recal-direct
eyetracker-banc --modele eth-xgaze-r18:fusion --recal-direct
eyetracker-banc --modele eth-xgaze-r18 --recal-direct
eyetracker-banc --v2 --recal-direct
eyetracker-banc --comparer resultats_banc/<fusion_a> resultats_banc/<modele_a> resultats_banc/<v2_a> \
    resultats_banc/<fusion_b> resultats_banc/<modele_b> resultats_banc/<v2_b>
```

À lire dans les rapports :
- exactitude x et y ;
- **dérive verticale en px/min** : la fusion doit être au niveau du modèle, nettement sous la v2 ;
- stabilité en fixation ;
- omissions et mauvaises cases ;
- images par seconde du tracker.

**2. Le réseau une image sur 3**. Mettre `modele_une_image_sur: 3` dans `config/config.yaml`
(appliqué à chaud), puis lancer :

```bash
eyetracker-banc --modele eth-xgaze-r18:fusion --recal-direct
```

On attend la même exactitude qu'au point 1, un léger retard après les saccades (phase poursuite et
latence) et des images par seconde plus élevées.

**3. Sur le Raspberry Pi 5** : mesurer d'abord le réseau seul
(`python -c "from eyetracker.regard.arbitrage import mesurer_temps; print(mesurer_temps('eth-xgaze-r18', (2, 4)))"`),
puis faire le point 2 avec N = 3, et N = 5 si le Pi ne tient pas.

**4. Comparer v2, modèle et fusion sur exactement les mêmes images** (banc de rejeu, § 12.7 de
FONCTIONNEMENT.md). Une passation enregistrée avec sa vidéo, avec n'importe quel tracker, est rejouée
par les autres :

```bash
eyetracker-banc --v2 --recal-direct                                   # une passation avec vidéo (DOSSIER)
eyetracker-banc --rejouer DOSSIER --modele eth-xgaze-r18
eyetracker-banc --rejouer DOSSIER --modele eth-xgaze-r18:fusion
eyetracker-banc --comparer DOSSIER DOSSIER/rejeu_regard-eth-xgaze-r18_<branche> \
    DOSSIER/rejeu_regard-eth-xgaze-r18-fusion_<branche>
```

Pour une passation faite avec `--modele …:fusion`, `eyetracker-banc --rejouer DOSSIER` rejoue le
même tracker, et `--v2` rejoue la v2 sur les mêmes images. Pour comparer les valeurs de N, mettre
`modele_une_image_sur` dans une copie de la configuration et la donner au rejeu
(`eyetracker-banc --rejouer DOSSIER --modele eth-xgaze-r18:fusion --nom fusion_n3 config_n3.yaml`).
Le rejeu croisé garde la calibration et le protocole de la vidéo : un tracker qui a d'habitude une
autre grille de calibration est calibré sur les cibles réellement affichées.

Vitesse du rejeu avec le vrai réseau (PC, 2 fils) : environ 35 ms par image avec le réseau à chaque
image, environ 23 ms avec une image sur 3. Une passation de 5 minutes se rejoue donc en 4 à
6 minutes.

`banc_fusion.evaluer_trace` peut en plus comparer v2, modèle et fusion pour plusieurs N sans
relancer MediaPipe, à partir d'une trace image par image (`tracker.sources_regard` : instant, point
v2, point modèle).

## 7. Annexe : reproduire

```bash
# mesures de l'arbitrage (v2.f), si elles n'existent pas déjà
OMP_NUM_THREADS=2 PYTHONPATH=src ../venv-gaze/bin/python -m eyetracker.regard arbitrer \
    ../venv-gaze/donnees/mpiifacegaze --modeles eth-xgaze-r18 --sortie resultats_banc/arbitrage_regard
# banc de la fusion (≈ 10 min sur 2 fils, < 1 Go de mémoire)
OMP_NUM_THREADS=2 PYTHONPATH=src venv/bin/python -m eyetracker.regard fusion resultats_banc/arbitrage_regard \
    --modele eth-xgaze-r18 --repetitions 2
```

Les résultats sont écrits dans `resultats_banc/arbitrage_regard/fusion_eth-xgaze-r18.md` et
`fusion_eth-xgaze-r18.json`. Les mesures de cette branche ont repris le `mesures_v2.npz` et le
`regard_eth-xgaze-r18.npz` produits par v2.f, sans les recalculer.
