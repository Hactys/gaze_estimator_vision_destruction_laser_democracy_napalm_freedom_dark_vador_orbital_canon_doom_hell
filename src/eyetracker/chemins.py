"""Emplacements des fichiers du projet (configuration, modèles), relatifs à la racine du dépôt.

Le package vit dans src/eyetracker/ : la racine est donc deux dossiers plus haut. La variable
d'environnement EYETRACKER_RACINE permet de pointer ailleurs (installation hors du dépôt).
"""
import os
from pathlib import Path

RACINE = Path(os.environ.get("EYETRACKER_RACINE", Path(__file__).resolve().parents[2]))
DOSSIER_CONFIG = RACINE / "config"
DOSSIER_MODELES = RACINE / "models"
DOSSIER_CALIBRATION = RACINE / "calibration"   # calibrations sauvegardées (propres à l'utilisateur, hors git)
DOSSIER_HISTORIQUE = DOSSIER_CALIBRATION / "historique"   # une copie horodatée par calibration réussie
