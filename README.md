# Eye tracker — sélection par le regard

Interface de sélection par le regard (webcam + MediaPipe) pour piloter un ordinateur ou un
Raspberry Pi sans les mains : grille de boutons configurable en YAML/TOML/JSON, clic par
fixation, actions clavier, GPIO, HTTP, KNX, CAN, synthèse vocale et Telegram.

## Installation

```bash
python -m venv venv
source venv/bin/activate
pip install -e ".[dev]"            # + ".[voix,raspberry]" pour Piper et gpiozero
```

Python ≥ 3.11. Le modèle MediaPipe (`models/face_landmarker.task`) est téléchargé
automatiquement s'il manque.

## Utilisation

```bash
eyetracker                      # config/config.yaml, tracker v1
eyetracker --v2                 # tracker v2 (modèle 3D, robuste aux mouvements de tête)
eyetracker mon_layout.toml      # autre fichier de configuration
eyetracker --souris             # la souris remplace le regard (test sans caméra)
```

`python -m eyetracker` est équivalent.

### Éditeur de configuration

```bash
eyetracker-editeur              # édite config/config.yaml (créé à partir d'un exemple s'il manque)
eyetracker-editeur mon_layout.toml
```

Interface pygame pour régler l'écran, le comportement et les menus sans toucher au YAML :
validation en direct avec les règles de l'application, aperçu fidèle de chaque page de menu,
modèles d'actions, renommage des menus (les actions `ouvrir` suivent). L'enregistrement écrit un
fichier YAML commenté (ou TOML / JSON selon l'extension) et garde la version précédente dans
`<fichier>.bak` ; l'application, si elle tourne, le recharge aussitôt. Raccourcis : Ctrl+S,
Ctrl+Maj+S, Ctrl+O, Ctrl+N, Tab, Ctrl+ / Ctrl- / Ctrl+0 (zoom).

Sur un écran à haute densité (4K), la taille de l'interface suit `GDK_SCALE` / `QT_SCALE_FACTOR`,
ou à défaut la définition de l'écran ; on peut la forcer avec `--echelle 1.5` ou la variable
`EYETRACKER_ECHELLE`.

Touches : C = calibrer · Espace = recentrer · R = oublier la calibration · F = plein écran ·
D = image caméra · Échap = quitter.

La calibration est sauvegardée dans `calibration/` et rechargée au lancement suivant
(`avance.sauvegarder_calibration`) ; R l'oublie et efface le fichier.

### Banc de mesure (précision, réactivité, fiabilité)

```bash
pip install -e ".[banc]"              # matplotlib, pour les figures du rapport
eyetracker-banc                       # tracker v1 ; --v2 pour le tracker v2
eyetracker-banc --ecran-cm 34.5 --distance-cm 60   # pour avoir les résultats en cm et en degrés
eyetracker-banc --comparer resultats_banc/<passation v1> resultats_banc/<passation v2>
eyetracker-banc --analyser resultats_banc/<passation>  # refaire l'analyse / le rapport
eyetracker-banc --simulation          # démonstration sans caméra (tracker simulé aux défauts connus)
eyetracker-banc --graine 12345        # rejouer un ordre de cibles donné (défaut : tiré au hasard)
eyetracker-banc --etapes fixation,tete   # ne passer que certaines étapes (fixation, poursuite, selection, tete)
eyetracker-banc --recal-direct         # sélection : vraie recalibration au clic du tracker (add_calibration_point)
eyetracker-banc --simulation --derive-y 600   # tracker simulé qui dérive de 600 px/min vers le haut
eyetracker-banc --analyser resultats_banc/<passation> --disposition grille=2x2,zone_morte=30x20   # rejouer les clics
```

Moins de 3 minutes calibration comprise (≈ 110 s de mesures) : 15 fixations (exactitude, stabilité,
dérive, réponse aux sauts de cible), 2 poursuites (gain), 20 clics par fixation sur les vraies cases
de l'interface (rejoués avec la logique de sélection de l'application, sans puis avec recentrage et
recalibration au clic) et, en dernier, 13 s de mouvements de tête guidés par un repère « nez »
(robustesse, notée en px par degré de rotation). L'ordre et le rythme des cibles sont tirés au hasard (graine dans
`session.json`). Le rapport HTML (`resultats_banc/<date>_<tracker>/rapport.html`) donne un verdict par
critère (les mauvaises cases sont séparées des omissions), la latence mesurée de la prise de vue à
l'affichage, les clignements (comptés à part et exclus des fixations), la taille de cible fiable, la
grille la plus fine utilisable, la part de l'erreur corrigeable par recentrage ou recalibration, et
les intervalles de confiance. La largeur de l'écran est lue dans l'EDID quand c'est possible ; la
distance est estimée par le tracker si `--distance-cm` n'est pas donné. Les anciennes passations se
ré-analysent avec `--analyser`.

## Tests

```bash
pytest
```

## Structure

```
├── src/eyetracker/      code de l'application
│   ├── main.py          point d'entrée : boucle principale, navigation, sélection par fixation
│   ├── utils.py         tracker v1 (régression 2D) et briques partagées
│   ├── utils_v2.py      tracker v2 (modèle géométrique 3D)
│   ├── interface.py     disposition de l'écran et rendu pygame
│   ├── config.py        lecture et validation de la configuration
│   ├── editeur.py       éditeur graphique de la configuration (eyetracker-editeur)
│   ├── editeur_modele.py  données de l'éditeur et écriture YAML / TOML / JSON
│   ├── actions.py       registre et exécution des actions
│   ├── banc/            banc de mesure (eyetracker-banc) : protocole, analyse, rapport
│   └── chemins.py       emplacements de config/ et models/
├── config/              configuration par défaut (config.yaml) et exemples TOML / JSON
├── models/              modèle MediaPipe et voix Piper (models/voix/)
├── tests/               tests unitaires (pytest)
├── prototypes/          premières versions, conservées pour l'historique
└── docs/                fonctionnement détaillé, roadmap, rapport LaTeX
```

Documentation : [docs/FONCTIONNEMENT.md](docs/FONCTIONNEMENT.md) ·
[docs/ROADMAP.md](docs/ROADMAP.md) · rapport : [docs/rapport/](docs/rapport/).
