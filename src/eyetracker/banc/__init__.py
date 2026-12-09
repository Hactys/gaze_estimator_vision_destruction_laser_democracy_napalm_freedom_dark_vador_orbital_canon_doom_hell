"""Banc de mesure de l'eye tracker : précision, stabilité, réactivité, robustesse, fiabilité des clics.

    eyetracker-banc                 # passation avec le tracker v1 (≈ 2 min 30 à 3 min calibration comprise)
    eyetracker-banc --v2            # tracker v2
    eyetracker-banc --analyser DOSSIER          # refaire l'analyse d'une passation enregistrée
    eyetracker-banc --comparer DOSSIER DOSSIER  # comparer plusieurs passations (ex. v1 / v2)

Modules : protocole (essais, trajectoires, unités), simulation (tracker simulé à paramètres connus),
analyse (calcul des métriques), rapport (rapport HTML + figures), app (passation pygame).
"""
