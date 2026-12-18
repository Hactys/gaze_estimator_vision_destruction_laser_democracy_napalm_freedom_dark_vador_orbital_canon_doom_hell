# ROADMAP

Interface de sélection par le regard (webcam + MediaPipe) pour piloter un ordinateur / un
Raspberry Pi sans les mains : grille de boutons configurable en YAML/TOML/JSON, clic par
fixation, actions clavier, GPIO et HTTP.

## Plateformes cibles

- **Cible finale : Raspberry Pi OS 64 bits** (Debian Bookworm ou plus récent, architecture aarch64). C'est là que
  l'application tournera en production, avec GPIO réels.
- **Développement et usage secondaire : Windows 11** et **Arch Linux sous Wayland** (Hyprland).
- Le code doit donc rester indépendant de la plateforme : tout ce qui touche au système (clavier, programmes,
  caméra, démarrage automatique, GPIO) passe par une couche d'abstraction choisie à l'exécution, avec repli
  simulé quand le matériel ou l'outil est absent.

| Plateforme | Clavier | Caméra | GPIO | Démarrage auto |
|---|---|---|---|---|
| Pi OS 64 bits (Wayland `labwc` / X11) | `wtype` / `ydotool` (Wayland), `xdotool` (X11), `uinput` | V4L2 (`picamera2` éventuel) | gpiozero réel | systemd / autostart de session |
| Arch + Wayland | `wtype` / `ydotool`, `uinput` | V4L2 | simulé | unité systemd utilisateur |
| Windows 11 | `SendInput` (ctypes ou `pynput`) | DirectShow / Media Foundation | simulé | dossier Démarrage / tâche planifiée |

## État actuel

- [x] Prototypes de sélection par le regard (`prototypes/`)
- [x] Tracker v1 (`src/eyetracker/utils.py`) : calibration 16 points, ridge, compensation de tête, filtre One Euro, gel au clignement
- [x] Tracker v2 (`src/eyetracker/utils_v2.py`) : modèle 3D tête + globes oculaires, robuste aux mouvements de tête, phase de calibration « tête en mouvement »
- [x] Interface pygame (`src/eyetracker/interface.py`) : grille 2x2 / 2x3, bandes latérales de défilement, zone morte, thèmes, animations
- [x] Menus et actions décrits dans `config.yaml` (validation avec messages d'erreur lisibles)
- [x] Actions : `touches`, `ecrire`, `lancer`, `attendre`, `afficher`, navigation, `calibrer`, GPIO (gpiozero, simulé hors Pi), HTTP
- [x] Mode `--souris` pour tester un layout sans caméra
- [x] Recentrer à chaque clic en milieu de la cellule (recalibration continue au clic, `recalibration_*` dans la config)

## Priorité 1 — Le « beau backend » : rendre les actions réelles

Aujourd'hui `envoyer_combo` et `envoyer_texte` ([src/eyetracker/actions.py](../src/eyetracker/actions.py)) ne font
qu'un `print` : les boutons `touches` et `ecrire` n'ont aucun effet.

- [ ] Choisir et brancher un backend clavier selon l'environnement :
  - [ ] Wayland (Arch, Pi OS avec `labwc` / Wayfire) : `wtype` (ou `ydotool`)
  - [ ] X11 (Pi OS ancien ou session X11) : `xdotool`
  - [ ] Bas niveau / console : `uinput` via `python-evdev` (Linux uniquement, demande les droits sur `/dev/uinput`)
  - [ ] Windows 11 : `SendInput` (via `ctypes`, ou `pynput`), avec saisie Unicode (`KEYEVENTF_UNICODE`)
- [ ] Détection automatique du backend au démarrage (`sys.platform`, `XDG_SESSION_TYPE`, `WAYLAND_DISPLAY`,
      outils présents dans le `PATH`) + réglage `avance.backend_clavier` pour forcer
- [ ] Rendre `lancer` portable : ouverture d'un programme / d'une URL sans hypothèse Linux (`start` / `os.startfile`
      sous Windows, `xdg-open` sous Linux), commandes différentes selon l'OS dans la config si besoin
- [x] Gérer accents et caractères non ASCII dans `ecrire` (disposition AZERTY) : wtype / xdotool tapent l'Unicode
      tel quel ; pour uinput, table AZERTY avec touches mortes, AltGr et repli (`azerty.py`), à brancher avec le backend
- [ ] Message clair à l'écran si aucun backend n'est disponible (au lieu d'un échec silencieux)
- [ ] Éventuellement : actions souris (`clic`, `deplacer`) pour piloter des applis existantes
      (Wayland : `ydotool` / `uinput` ; Windows : `SendInput`)
- [x] README.md + installation

## Priorité 2 — Fiabilité et confort d'usage

- [x] Sauvegarder / recharger automatiquement la calibration au lancement (v1 et v2, `calibration/`,
      `avance.sauvegarder_calibration`, effacée par R)
- [ ] Afficher l'erreur de calibration (validation leave-one-out) et proposer de recommencer si elle est mauvaise
- [x] Indicateur de qualité du suivi (visage perdu, tête trop tournée, mauvaise lumière, regard instable) :
      `tracker.qualite`, affiché dans l'en-tête
- [x] Mesurer la précision réelle (erreur moyenne en px / degrés) sur un protocole fixe, v1 vs v2 (`eyetracker-banc`, `--comparer`)
- [ ] Régler les valeurs par défaut (`duree_clic`, filtres, zone morte) avec de vrais tests utilisateurs
- [ ] Mode "pause" activable au regard (ex. fixer la zone morte longtemps / fermer les yeux) pour éviter les clics involontaires
- [x] Mode "Safe" lorsque l'utilisateur ne regarde pas l'écran (regard hors de 110 % de l'écran, `avance.mode_safe` / `zone_safe` / `delai_safe`)

## Priorité 3 — Nettoyage du code

- [x] Fusionner `main.py` et `main_v2.py` : un seul point d'entrée, tracker v1 par défaut, `--v2` pour le tracker v2
- [ ] Sortir `Navigation`, `Selecteur`, `TrackerSouris` dans leur propre module
- [x] Structure de projet : package `src/eyetracker/`, `config/`, `models/`, `tests/`, `docs/`, prototypes archivés dans `prototypes/`, `pyproject.toml`
- [x] Ajouter `pyproject.toml` (dépendances, extras `voix` / `raspberry` / `dev`, commande `eyetracker`)
- [x] Ajouter `__pycache__/` au `.gitignore`
- [x] Tests unitaires : lecture de config, analyse des actions, filtre One Euro (`tests/`)
- [ ] Tests de la géométrie v2 (`umeyama`, pose de tête)
- [ ] Portabilité Windows 11 : chemins (`chemins.py`, `pathlib` partout), ouverture de la caméra (backend
      `CAP_DSHOW` / `CAP_MSMF` d'OpenCV), encodage UTF-8 explicite à la lecture des fichiers, pas de dépendance
      Linux à l'import (`evdev`, `gpiozero` importés paresseusement)
- [ ] Portabilité Wayland : fenêtre pygame/SDL2 (`SDL_VIDEODRIVER=wayland`), plein écran et position de la
      fenêtre, capture du regard sans dépendre de la position de la souris
- [ ] CI sur Linux et Windows (tests de la suite sans matériel), plus un test de la détection de backend avec
      des environnements simulés (Wayland, X11, Windows, rien)

## Priorité 4 — Déploiement Raspberry Pi OS (64 bits) et autres plateformes

- [ ] Valider l'installation sur Pi OS 64 bits (Debian) : roues `aarch64` de MediaPipe, OpenCV, pygame, gpiozero
      (versions de Python compatibles avec Bookworm)
- [ ] Vérifier les performances sur Pi (images/s, latence) et ajuster `resolution_camera`
- [ ] Vérifier la session Pi OS utilisée (Wayland `labwc` par défaut, X11 possible) et le backend clavier associé
- [ ] Lancement automatique au démarrage : service systemd ou autostart de la session (Pi OS / Arch),
      dossier Démarrage ou tâche planifiée (Windows 11)
- [ ] Script d'installation Pi OS / Debian (dépendances `apt`, droits `uinput` / GPIO, modèle MediaPipe)
- [ ] Notes d'installation pour Arch (paquets `pacman` : `wtype`, `ydotool`) et Windows 11 (Python, pip, caméra)

## Documentation

- [ ] README : présentation, installation par plateforme (Pi OS, Arch / Wayland, Windows 11), lancement, touches
      clavier, écrire sa config
- [ ] Exemples de configurations prêtes à l'emploi (communication oui/non, domotique, navigateur)
