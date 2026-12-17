# Branche `v2.f-gaze-model` : modèles de regard préentraînés

Branche partie de `v2.b` le 17/12/2026. Ce fichier dit **ce qu'on cherche à obtenir**, pas comment :
la méthode est libre.

> **État (17/12 au soir)** : architecture, tracker `--modele` et banc d'arbitrage faits ; résultats et
> recommandation dans [arbitrage_modeles_regard_2026-12-17.md](arbitrage_modeles_regard_2026-12-17.md).
> Reste à confirmer par des passations réelles au banc (§ 6 de ce compte rendu).

## Le problème

La v2 tire la direction du regard d'un modèle géométrique : la position 2D du centre de l'iris
(landmarks MediaPipe) est projetée sur une sphère d'œil fixe dans le repère de la tête. Toute
l'information verticale tient donc dans quelques pixels de l'iris, que la paupière supérieure
recouvre en partie. Résultat, mesuré au banc (voir
[ameliorations_v2_2026-12-16.md](ameliorations_v2_2026-12-16.md)) :

- l'erreur verticale est 2 à 3 fois l'erreur horizontale (exactitude y 254 px contre x 103 px le
  16/12, écart-type en fixation y 88 px contre x 36 px) ;
- le regard dérive verticalement de 140 à plus de 1000 px/min après la calibration.

Les modèles « appearance-based » (réseau de neurones qui lit directement l'image du visage ou des
yeux) apprennent la direction du regard sur des centaines de milliers d'images annotées : ETH-XGaze,
L2CS-Net, GazeTR, et d'autres. Ils voient toute la région de l'œil (paupières, ombres, forme du
limbe), pas seulement un point. Ils pourraient donc mieux mesurer la verticale, ou au moins y faire
des erreurs différentes. Mais ils sont plus lourds, leurs poids ont souvent une licence non
commerciale, et leur précision annoncée (4 à 5° sans calibration) est loin de ce que demande une
grille de boutons.

## Le but

1. **Rendre ces modèles utilisables comme source de regard** dans le projet, derrière une
   interface commune, sans casser la v1, la v2, ni la suite de tests quand ils sont absents.
2. **Arbitrer par des mesures** : quel modèle choisir, et surtout **est-ce pertinent** face à la v2
   (seul, ou combiné avec la géométrie de la v2), sur le PC et sur le Raspberry Pi 5.

Une réponse « aucun modèle ne vaut la v2 » est un résultat acceptable, s'il est chiffré.

## Contraintes

- Le tracker obtenu respecte l'interface commune des trackers (voir `CLAUDE.md`), se choisit au
  lancement de l'application et du banc, et peut passer le banc existant (`eyetracker-banc`) en
  direct.
- Un modèle absent ou une dépendance manquante donne un message clair, sans faire échouer
  l'application ni les tests.
- Calibration courte par utilisateur (quelques paramètres), pas plus longue que celle de la v2.
- Exécution sur CPU ; le Raspberry Pi 5 reste la cible. Latence et coût de calcul font partie de
  l'arbitrage.
- Les poids et jeux de données téléchargés sont des données non fiables : pas de pickle chargé sans
  précaution, aucun script tiers exécuté, rien de tout cela dans git.
- Les licences (code, poids, données d'entraînement) de chaque modèle font partie de l'arbitrage.
- Les conventions du projet s'appliquent : français, tests sans matériel ni réseau ni poids,
  nouveaux réglages déclarés partout où le projet l'exige, `FONCTIONNEMENT.md` à jour.

## Critères de réussite

Mesurés sur les mêmes données pour tous les candidats (v2 comprise), avec la même calibration
courte :

| Critère | Référence | Pour retenir un modèle |
| --- | --- | --- |
| Erreur angulaire verticale après calibration | celle de la v2 sur les mêmes données | nettement plus faible (≤ 0,8 × v2) |
| Rapport d'erreur y / x | v2 : 1,7 à 2,5 au banc | < 1,5 |
| Erreur en px après calibration courte | celle de la v2 | pas plus grande |
| Stabilité (dispersion en fixation) | celle de la v2 | pas plus grande après le filtre |
| Temps de calcul par image | budget de 33 ms (30 images/s) sur le PC | tient sur le PC ; estimation Pi 5 ≥ 10 images/s |
| Taille des poids | — | raisonnable pour le Pi (≲ 100 Mo) |
| Licence | — | compatible avec un projet académique, notée pour un usage commercial |

## À livrer

- L'architecture : interface d'estimateur, adaptateurs par modèle, tracker sélectionnable, avec ses
  tests (estimateurs factices).
- Un banc d'arbitrage qui compare les modèles et la v2 sur les mêmes données (jeu public annoté, et
  plus tard les vidéos enregistrées pendant le banc), et produit un compte rendu.
- Un compte rendu dans `docs/` qui tranche : modèle retenu ou non, chiffres, licences, limites, et
  les passations réelles à faire pour confirmer.
