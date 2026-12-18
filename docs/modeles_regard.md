# Modèles de regard préentraînés (`regard/`)

Ce document explique comment utiliser les modèles de regard « appearance-based » dans le projet :
préparer les poids, lancer l'application ou le banc avec un modèle, et refaire l'arbitrage. Le
fonctionnement interne est au § 6.13 de [FONCTIONNEMENT.md](FONCTIONNEMENT.md). Les résultats de
l'arbitrage et la recommandation sont dans
[arbitrage_modeles_regard_2026-12-17.md](arbitrage_modeles_regard_2026-12-17.md).

## 1. Modèles disponibles

`python -m eyetracker.regard liste` (ou `eyetracker-regard liste` après `pip install -e .`) affiche
les modèles et dit si leurs poids sont prêts.

| Nom | Modèle | Entrée | Données d'entraînement | Code | Poids |
| --- | --- | --- | --- | --- | --- |
| `eth-xgaze-r18` | ResNet-18 de ptgaze (hysts), entraîné sur ETH-XGaze | visage normalisé 224 px | ETH-XGaze, CC BY-NC-SA 4.0 | MIT | MIT selon l'auteur, mais dérivés de données NC |
| `gazetr` | GazeTR-Hybrid (Cheng et Lu, ICPR 2022) : ResNet-18 + 6 couches de transformeur | visage normalisé 224 px | ETH-XGaze, CC BY-NC-SA 4.0 | aucune licence publiée | aucune licence publiée |
| `mpiifacegaze-r14` | ResNet tronqué « simple » de ptgaze, entraîné sur MPIIFaceGaze (sauf p00) | visage normalisé 224 px | MPIIFaceGaze, CC BY-NC-SA 4.0 | MIT | MIT selon l'auteur, mais dérivés de données NC |
| `l2cs-r50` | L2CS-Net officiel (Abdelrahman et al., 2022), ResNet-50, copie safetensors de py-feat | boîte du visage 448 px | Gaze360 : recherche, usage commercial des modèles exclu | MIT | MIT + conditions Gaze360 |
| `mobilegaze-r18`, `-r50`, `-mnv2`, `-mobileone` | MobileGaze (yakhyo), dérivé de L2CS-Net, ONNX fournis | boîte du visage 448 px | Gaze360 (idem) | MIT | MIT + conditions Gaze360 |

**Licences, en bref :** tous ces poids viennent de jeux de données non commerciaux (ETH-XGaze,
MPIIFaceGaze : CC BY-NC-SA 4.0 ; Gaze360 : licence de recherche qui exclut l'usage commercial des
modèles entraînés). Un usage académique (projet ISAE) est couvert. Un produit commercial ne l'est
pas, quelle que soit la licence MIT du code. GazeTR n'a aucune licence publiée : même pour un usage
académique, il ne faut pas redistribuer ses poids.

Modèles écartés sans essai :
- **UniGaze** (2025, ViT-B/L/H, état de l'art en généralisation) : poids de 350 Mo à 2,5 Go,
  licence MG-BY-NC-RAI, et ViT-B demande environ 17 GFLOP par image, hors de portée du Pi 5 ;
- **ETH-XGaze officiel** (ResNet-50) : poids sur Google Drive, 2 fois plus coûteux que la ResNet-18
  de ptgaze, entraînée sur les mêmes données ;
- **gaze-estimation-adas-0002** (OpenVINO, Apache 2.0) : la seule licence permissive trouvée, mais
  il demande en entrée les deux yeux recadrés et les angles de la tête au format OpenVINO IR ; c'est
  une piste pour un usage commercial, pas pour cet arbitrage.

## 2. Préparer les poids

La conversion demande torch : on la fait **une seule fois**, dans un environnement séparé, pour ne
pas alourdir le venv de l'application.

```bash
python -m venv ../venv-gaze
../venv-gaze/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
../venv-gaze/bin/pip install -e ".[regard-conversion,regard-banc]" mediapipe
PYTHONPATH=src ../venv-gaze/bin/python -m eyetracker.regard preparer tous   # ou un nom
```

Le résultat est `models/regard/NOM.onnx` et `NOM.json` (empreintes SHA-256, taille, GFLOP), hors
git. L'application n'a ensuite besoin que d'onnxruntime (`pip install -e ".[regard]"`). Sur le
Raspberry Pi, il suffit de copier les fichiers `.onnx` préparés sur le PC.

Précautions (voir `regard/preparer.py`) : taille vérifiée avant chaque téléchargement (400 Mo au
plus), un dossier par source dans `models/regard/telechargements/`, safetensors de préférence,
`torch.load(weights_only=True)` sinon, architectures réécrites dans le projet et poids chargés en
mode strict. Aucun script des dépôts d'origine n'est exécuté. Les ONNX fournis par MobileGaze sont
vérifiés (`onnx.checker`, pas de données externes) avant d'être copiés.

## 3. Utiliser un modèle

```bash
eyetracker --modele eth-xgaze-r18               # application
eyetracker --modele eth-xgaze-r18:hybride       # θ (horizontal) de l'iris, φ (vertical) du modèle
eyetracker --modele eth-xgaze-r18:fusion        # v2 et modèle combinés selon leur fiabilité (recommandé)
eyetracker-banc --modele eth-xgaze-r18          # banc de mesure en direct (passation « regard-eth-xgaze-r18 »)
eyetracker-banc --modele eth-xgaze-r18 --recal-direct
```

La calibration (touche C) dure environ 45 s : 9 cibles fixes, puis 3 cibles en bougeant doucement la
tête, puis le contrôle de dérive de la v2. Elle est sauvegardée dans
`calibration/calibration_regard_<nom>_<fusion>.npz`, à part de celle de la v2.

**Fusion** (`:fusion`) : la v2 et le modèle sont calibrés chacun de leur côté, puis combinés image
par image selon leur fiabilité, apprise à la calibration, par axe ; le modèle corrige aussi la dérive
lente de la v2. Le réseau peut ne tourner qu'**une image sur N** (`avance.modele_une_image_sur` dans la
configuration, 1 par défaut) : la v2 assure les images intermédiaires. C'est la configuration à
essayer sur le Raspberry Pi 5 (N = 3). Fonctionnement : § 6.13 de FONCTIONNEMENT.md ; mesures :
[fusion_v2_modele_2026-12-18.md](fusion_v2_modele_2026-12-18.md).

Si les poids manquent ou si onnxruntime n'est pas installé, l'application et le banc affichent ce
qu'il faut faire, par exemple :

```
[REGARD] Poids du modèle « eth-xgaze-r18 » absents (models/regard/eth-xgaze-r18.onnx). Les préparer avec :
  eyetracker-regard preparer eth-xgaze-r18
```

## 4. Refaire l'arbitrage

```bash
# sous-ensemble de MPIIFaceGaze : 15 personnes × 4 jours × 30 images, ≈ 130 Mo lus par requêtes Range
PYTHONPATH=src ../venv-gaze/bin/python -m eyetracker.regard extraire-mpii ../venv-gaze/donnees/mpiifacegaze
# mesures puis compte rendu (≈ 45 min sur 2 fils ; chaque étape est reprise si elle est déjà faite)
OMP_NUM_THREADS=2 PYTHONPATH=src ../venv-gaze/bin/python -m eyetracker.regard arbitrer \
    ../venv-gaze/donnees/mpiifacegaze --sortie resultats_banc/arbitrage_regard
```

Le dossier de sortie reçoit `mesures_v2.npz` (landmarks et observations v2), un `regard_NOM.npz` par
modèle, `resultats.json` et `synthese.md`.

**Avec une vidéo enregistrée pendant le banc** : `--video FICHIER --cibles CSV`, où le CSV a les
colonnes `t,x,y[,groupe]` (instant en secondes depuis le début de la vidéo, cible en px, session).
Sans vérité 3D, seules les erreurs en px sont calculées. Le format exact dépendra de
l'enregistrement vidéo du banc, en cours sur `master` : il suffira d'écrire la `Source` qui lit
`mesures.csv` et la vidéo (voir `regard/donnees.py`).

**Banc de la fusion** (après `arbitrer`, il réutilise `mesures_v2.npz` et `regard_NOM.npz`) :

```bash
OMP_NUM_THREADS=2 PYTHONPATH=src venv/bin/python -m eyetracker.regard fusion resultats_banc/arbitrage_regard \
    --modele eth-xgaze-r18 --repetitions 2      # ≈ 10 min ; écrit fusion_NOM.md et fusion_NOM.json
```

### Ce que mesure l'arbitrage

- **Calibration** par session (même personne, même jour) sur K images bien réparties sur l'écran
  (K = 9 ou 16), puis test sur les autres images de la session. Deux ajustements : « court » (les 10
  paramètres de `ajuster_court`) et « complet » (les 25 paramètres de la v2). La v2 et les modèles
  passent exactement par le même ajustement.
- **Erreurs angulaires** horizontale et verticale séparées : le point prédit sur l'écran est replacé
  en 3D grâce à la géométrie de l'écran fournie par MPIIFaceGaze, et comparé à la cible vue depuis le
  centre du visage. Aussi **sans calibration** pour les modèles (regard brut contre vérité 3D).
- **Erreur en px** de l'écran du jeu de données (portables de 1280 × 800 à 1680 × 1050 px, environ 29 cm de large, soit 3 à 4 px par mm).
- **Stabilité** : une image sur 6 est rejouée 4 fois avec du bruit de capteur (σ = 3 niveaux), un
  décalage d'un demi-pixel et ± 5 % de luminosité ; dispersion du point prédit, en px. C'est une
  approximation du bruit d'une image à l'autre, faute de vidéo.
- **Temps** d'inférence (1, 2 et 4 fils) et estimation pour le **Raspberry Pi 5** à partir des
  GFLOP du réseau et d'un débit effectif de 20 à 45 GFLOP/s (4 cœurs Cortex-A76, fp32, onnxruntime).
  Ce n'est qu'une estimation : la mesure sur le Pi reste à faire.
- **Exclusions** : `mpiifacegaze-r14` n'est évalué que sur la personne p00, la seule qu'il n'a pas
  vue à l'entraînement si ptgaze a gardé la répartition par défaut de pytorch_mpiigaze (personne de test p00) ; le rapport compare p00 et les autres personnes pour le vérifier.
