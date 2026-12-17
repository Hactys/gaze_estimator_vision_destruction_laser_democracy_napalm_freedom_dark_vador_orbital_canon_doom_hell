"""Modèles de regard préentraînés (« appearance-based ») : ETH-XGaze, GazeTR, L2CS-Net et dérivés.

- `estimateurs` : interface commune, adaptateurs ONNX, registre des modèles et de leurs licences ;
- `geometrie` : conventions d'angles, normalisation du visage ;
- `calibration` : calibration courte (10 paramètres) sur le modèle géométrique de la v2 ;
- `tracker` : tracker qui prend le regard d'un modèle (interface commune des trackers) ;
- `preparer` : téléchargement vérifié et conversion des poids en ONNX (torch requis) ;
- `donnees`, `arbitrage` : banc d'arbitrage (MPIIFaceGaze, vidéos enregistrées).

Voir docs/modeles_regard.md.
"""
