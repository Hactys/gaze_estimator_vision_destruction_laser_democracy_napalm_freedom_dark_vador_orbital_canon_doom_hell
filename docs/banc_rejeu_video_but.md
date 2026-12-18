# Branche `banc-rejeu-video` : rejouer un tracker sur la vidéo d'une passation

Branche partie de `master` le 18/12/2026. Ce fichier dit **ce qu'on cherche à obtenir**. La méthode
est libre. Elle sera ensuite fusionnée dans toutes les autres branches (v2.a à v2.g, `loupe-regard`,
`retour-confiance`…).

## Le problème

Chaque idée d'amélioration du tracker coûte une nouvelle passation au banc. D'une passation à l'autre,
la fatigue, la pose, la lumière et la caméra changent, et ces écarts noient l'effet de la modification.
Les branches v2.c à v2.f ont toutes été validées sur simulation ou sur une seule passation réelle.

`master` enregistre déjà la vidéo brute de la caméra pendant une passation (`camera.avi`,
`camera_temps.csv`) et sait la relire comme une caméra (`video.CameraVideo`). Il manque l'outil qui
**fait tourner un tracker sur cette vidéo** et produit des mesures analysables.

Trois obstacles :

- **Le temps.** Le filtre One Euro, la calibration (durée de chaque cible), les horodatages MediaPipe,
  la détection des clignements et la recalibration lisent `time.monotonic()`. Rejouer en temps machine
  fausserait tout, et il faut pouvoir rejouer plus vite que le temps réel.
- **Les cibles.** L'utilisateur regardait les cibles réellement affichées. Le tirage des cibles de
  calibration est aléatoire : au rejeu, le tracker ne doit pas inventer d'autres cibles que celles de la
  vidéo. Rien n'enregistre aujourd'hui la chronologie de la calibration.
- **Les commandes.** Début de calibration, annulation, recentrage, recalibration au clic : il faut les
  rejouer au même instant que pendant la passation.

## Le but

Une commande qui rejoue un tracker (v1, v2, puis les variantes des branches v2.x) sur la vidéo d'une
passation, avec les horodatages d'origine, et produit un dossier analysable par `--analyser` et
`--comparer`. On pourra ainsi comparer plusieurs versions du tracker **sur exactement les mêmes images**.

## Contraintes

- **Changements localisés.** La branche sera fusionnée dans des branches qui ont beaucoup modifié
  `utils.py`, `utils_v2.py` et `banc/app.py`. Il faut des modules nouveaux et des points d'accroche
  courts, sans rien renommer ni réorganiser.
- Ne pas ralentir la passation : l'enregistrement de la chronologie doit coûter très peu.
- Les conventions du projet s'appliquent : français, tests sans matériel, `FONCTIONNEMENT.md` à jour.
- Le rejeu ne doit jamais écrire dans `calibration/` (calibration sauvegardée de l'utilisateur).

## Critères de réussite

| Critère | Objectif |
| --- | --- |
| Fidélité : même tracker, même vidéo sans perte | regard rejoué identique à l'original (écart < 10⁻⁶) |
| Fidélité : même tracker, vidéo MJPG | écart médian faible devant l'exactitude (mesuré dans un test) |
| Cibles de calibration | celles de la vidéo, dans le même ordre, aux mêmes instants |
| Commandes | rejouées avant la même image que pendant la passation |
| Vitesse | plus rapide que le temps réel si le tracker l'est |
| Sortie | `mesures.csv` et `session.json` lus tels quels par `--analyser` et `--comparer`, avec la version du code |

## À livrer

- L'enregistrement de la chronologie pendant la passation (images, calibration, commandes).
- Le rejeu : `eyetracker-banc --rejouer DOSSIER [--v1|--v2]`, avec ses tests (vidéos synthétiques).
- La documentation dans `FONCTIONNEMENT.md` (§ 12.6) : conception, fichiers, usage, limites.
- La liste des points à vérifier sur une vraie passation.

## État d'avancement (18/12/2026)

Fait (voir `FONCTIONNEMENT.md` § 12.7) :

- `banc/chronologie.py` : la passation enregistre `chronologie.csv`, `commandes.json` et une copie de la
  configuration, sans toucher au tracker (enveloppes posées sur l'instance).
- `banc/rejeu.py` et `eyetracker-banc --rejouer DOSSIER [--v1|--v2] [--nom N]` :
  - horloge d'origine par remplacement du module `time` des modules du paquet ;
  - commandes rejouées avant le même step ;
  - cibles de calibration imposées et calibration recalée sur la chronologie ;
  - sortie `DOSSIER/rejeu_<tracker>_<branche>/`, avec la version du code et l'écart au regard d'origine.
- Fidélité mesurée sur une passation synthétique : exacte en vidéo sans perte (écart 0,0004 px, l'arrondi du
  CSV), médiane de 0,3 px et maximum de 1,8 px en MJPG. Rejeu environ 40 fois plus rapide que le temps
  réel avec un détecteur factice.

Reste : une vraie passation avec caméra, puis le rejeu du même tracker, pour mesurer l'écart avec MediaPipe.
Ensuite, le rejeu de chaque branche v2.x sur les mêmes passations.
