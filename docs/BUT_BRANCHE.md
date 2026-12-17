# Branche `v2.d-enhanced-calib` : une calibration plus riche, en moins d'une minute

Branche partie de `v2.b` le 17/12/2026. Ce fichier dit **ce qu'on cherche à obtenir**, pas comment :
la méthode est libre.

## Le problème

La calibration v2 actuelle vise des points fixes, en deux phases : tête fixe, puis tête en mouvement.
S'y ajoutent les cibles « plisse les yeux » et le contrôle de dérive. Elle a trois défauts mesurés :

- **Elle ne prédit pas l'usage.** Le 16/12 à 10h42, l'erreur validée en fin de calibration était
  de 1,0° × 1,4°, puis l'usage a donné 2,9°. La validation croisée ne voit que des points vus dans
  les mêmes conditions.
- **Elle donne peu d'échantillons**, dans un état particulier : l'utilisateur fixe de petites cibles
  avec attention, les yeux souvent plus ouverts qu'ensuite.
- **La phase « tête en mouvement » est souvent mal faite** : sur 4 passations, 3 avertissent que la
  tête n'a pas assez bougé d'avant en arrière.

## Le but

Concevoir une calibration qui combine **quelques cibles fixes** et **des cibles en mouvement**
(poursuite), pour couvrir mieux l'écran, les positions de tête et l'état naturel des yeux. Elle doit
mieux prédire la précision réelle, et **ne pas durer plus d'une minute au total**, consignes et
contrôle de fin compris.

Sont à décider dans cette branche : la part de cibles fixes et mobiles, les trajectoires et leur
vitesse, la façon d'exploiter un regard qui suit avec un retard, le rejet des saccades de rattrapage,
la manière de faire bouger la tête, et la validation de fin.

## Contraintes

- **Durée totale < 60 s**, mesurée du début de la calibration à son résultat.
- Aussi simple pour l'utilisateur qu'aujourd'hui : consignes courtes, pas de geste difficile.
  Le projet vise des personnes qui ne peuvent pas utiliser leurs mains.
- Fonctionner pour la v2 ; pour la v1 aussi si c'est raisonnable, ou dire pourquoi non.
- Garder l'interface des trackers (`start_calibration`, `calibrating`, `calibration_hint`…), et
  l'imiter dans le banc, `TrackerSouris` et le tracker simulé si elle change.
- Une calibration sauvegardée dans un format incompatible doit être refusée proprement, sans
  planter.
- Les conventions du projet s'appliquent : français, tests sans matériel, réglages déclarés dans
  `config.py`, `editeur_modele.REGLAGES`, `config.yaml` et `FONCTIONNEMENT.md`.

## Critères de réussite

Comparés à la calibration de `v2.b`, sur au moins deux passations complètes du banc :

| Critère | v2.b (16/12) | Objectif |
| --- | --- | --- |
| Durée de la calibration | à mesurer | < 60 s |
| Exactitude en usage | 290 à 533 px (2,9° et plus) | < 150 px (1,5°) |
| Écart entre l'erreur annoncée en fin de calibration et l'erreur en usage | 1,4° annoncé, 2,9° mesuré | < 0,5° |
| Erreur pendant la phase « tête » du banc | 72 à 528 px | réduite et régulière |
| Avertissement « la tête n'a pas assez bougé » | 3 passations sur 4 | rare |

## À livrer

- Le nouveau protocole de calibration, derrière un réglage permettant de revenir à l'ancien pour
  comparer.
- Ses tests, et sa description dans `FONCTIONNEMENT.md`.
- Un compte rendu chiffré de la comparaison, dans `docs/`.

## État d'avancement (17/12/2026)

- **Fait.** Le protocole `riche` (`CalibrationRiche`, réglage `avance.calibration_protocole`, par défaut) enchaîne :
  - 5 cibles fixes ;
  - une poursuite, dont le retard est estimé et les saccades de rattrapage écartées ;
  - la tête guidée par un cercle « nez » ;
  - 4 cibles de contrôle, qui donnent l'erreur annoncée puis entrent dans le modèle final.

  L'ancien protocole reste disponible (`grille`). Le banc enregistre la durée de la calibration (`duree_calibration`). Un utilisateur virtuel (`banc/simulation_v2.py`) compare les deux protocoles sans caméra.
- **En simulation.**
  - Durée : 48 s contre 80 s (50 s contre 118 s à 7,5 images/s).
  - Écart entre l'erreur annoncée et l'usage : 0,20° contre 0,36°.
  - Avertissement « tête » : 0/8 contre 3/8.
  - Exactitude en usage : pas meilleure (0,77° contre 0,69°).
  - Détails : [calibration_riche_2026-12-17.md](calibration_riche_2026-12-17.md).
- **Reste à faire.** Les passations réelles de comparaison (§ 5 du compte rendu) : c'est sur elles que se jugent les critères ci-dessus.
