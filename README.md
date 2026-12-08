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

Touches : C = calibrer · Espace = recentrer · R = reset · F = plein écran · D = image caméra ·
Échap = quitter.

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
│   ├── actions.py       registre et exécution des actions
│   └── chemins.py       emplacements de config/ et models/
├── config/              configuration par défaut (config.yaml) et exemples TOML / JSON
├── models/              modèle MediaPipe et voix Piper (models/voix/)
├── tests/               tests unitaires (pytest)
├── prototypes/          premières versions, conservées pour l'historique
└── docs/                fonctionnement détaillé, roadmap, rapport LaTeX
```

Documentation : [docs/FONCTIONNEMENT.md](docs/FONCTIONNEMENT.md) ·
[docs/ROADMAP.md](docs/ROADMAP.md) · rapport : [docs/rapport/](docs/rapport/).
