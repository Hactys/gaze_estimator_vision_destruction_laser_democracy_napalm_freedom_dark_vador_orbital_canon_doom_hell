# Branche `v2.f.2-fusion-v2-modele` : fusionner la v2 et le modèle de regard

Branche partie de `v2.f-gaze-model` le 18/12/2026. Ce fichier dit **ce qu'on cherche à obtenir**,
pas comment : la méthode est libre.

> **État (18/12)** : fusion `--modele NOM:fusion`, réglage `avance.modele_une_image_sur` et banc de
> la fusion faits ; résultats et recommandation dans
> [fusion_v2_modele_2026-12-18.md](fusion_v2_modele_2026-12-18.md). Reste à confirmer par des
> passations réelles (§ 6 de ce compte rendu).

## Le problème

`v2.f` a comparé la v2 (iris + modèle géométrique 3D) à 8 modèles de regard préentraînés sur
MPIIFaceGaze (images fixes, 15 personnes, calibration courte de 9 points ; voir
[arbitrage_modeles_regard_2026-12-17.md](arbitrage_modeles_regard_2026-12-17.md)). Le meilleur,
ETH-XGaze ResNet-18 (`eth-xgaze-r18`), fait 3,2° en horizontal et 3,3° en vertical, contre 4,3° et
5,6° pour la v2, et il est 2 à 5 fois plus stable.

Mais il faut **choisir** aujourd'hui entre deux sources, alors que chacune a ses atouts :

- la v2 coûte peu (quelques ms par image), compense très bien les mouvements de la tête en réel, et
  son horizontale est bonne en vidéo (1,0° en validation au banc le 16/12) ;
- le modèle est plus juste et plus stable, surtout en vertical, mais il coûte environ 20 ms par
  image sur le PC et sans doute 80 à 180 ms sur le Raspberry Pi 5 : il ne tient pas 30 images/s
  sur la cible.

La seule combinaison essayée, l'« hybride » de v2.f (horizontale de la v2, verticale du modèle),
fait **moins bien** que le modèle seul (5,8° contre 5,1° au total) : prendre un axe à chaque source,
sans tenir compte de leur fiabilité, ne suffit pas.

## Le but

1. **Combiner les deux estimations au lieu d'en choisir une**, selon leur fiabilité, par axe et
   dans le temps (pondération apprise à la calibration, filtrage, correction du biais de l'une par
   l'autre, contexte… la méthode est libre).
2. **Garder l'essentiel du gain en ne lançant le réseau qu'une image sur N** (N = 2 à 5), la v2
   assurant les images intermédiaires : c'est ce qui rendrait le modèle utilisable sur le Pi 5.
3. **Trancher par des mesures** : la fusion vaut-elle mieux que le modèle seul, et à quel N ?

« La fusion n'apporte rien par rapport au modèle seul » est un résultat acceptable, s'il est chiffré.
« Elle n'apporte rien à chaque image, mais permet N = 3 sans perte » en est un aussi.

## Contraintes

- Même interface que les autres trackers ; choix au lancement de l'application et du banc
  (`--modele NOM:fusion` ou équivalent) ; la v1, la v2, `--modele NOM` et `NOM:hybride` restent
  inchangés.
- Calibration pas plus longue que celle du tracker `--modele` (9 cibles fixes + phase tête), et pas
  de nouveau paramètre à régler à la main pour que ça marche : ce qui doit être appris l'est à la
  calibration.
- La recalibration au clic, le contrôle de dérive et la sauvegarde de la calibration continuent de
  fonctionner.
- Exécution sur CPU, Raspberry Pi 5 en cible ; coût par image mesuré.
- Évaluation honnête : MPIIFaceGaze ne contient que des images fixes. Toute composante temporelle
  doit être évaluée sur des séquences construites explicitement (et leurs limites dites), puis sur
  les vidéos du banc de rejeu (`banc-rejeu-video`) dès qu'elles existent.
- Conventions du projet : français, tests sans matériel ni réseau ni poids ni torch (estimateurs
  factices), nouveaux réglages déclarés partout où le projet l'exige, `FONCTIONNEMENT.md` à jour,
  mémoire bornée pendant les mesures (une évaluation à la fois, 3 Go au plus).

## Critères de réussite

Sur les mêmes données que l'arbitrage de v2.f (MPIIFaceGaze, 9 points, calibration courte), pour
v2 seule, modèle seul, hybride et fusion :

| Critère | Référence | Pour retenir la fusion |
| --- | --- | --- |
| Erreur angulaire totale, réseau à chaque image | modèle seul (5,1°) | ≤ modèle seul, idéalement ≤ 0,95 × |
| Erreur horizontale et verticale | modèle seul (3,2° / 3,3°) | aucun axe plus mauvais de plus de 5 % |
| Erreur totale, réseau une image sur 3 | modèle seul à chaque image | ≤ 1,1 × |
| Stabilité (dispersion simulée) | modèle seul (17 × 19 px) | pas plus de 1,5 × |
| Coût moyen par image | v2 + réseau à chaque image | divisé par ≈ N avec le réseau une image sur N |
| Robustesse | — | une source absente (réseau pas lancé, iris perdu) ne fait pas sauter le regard |

Les critères temporels (dérive, retard au changement de cible) sont mesurés sur des séquences
construites, puis à confirmer sur vidéo réelle.

## À livrer

- Une ou plusieurs fusions, avec leurs tests (estimateurs factices, séquences synthétiques).
- Leur évaluation, sur le banc d'arbitrage de v2.f prolongé : tableau comparatif (axes, stabilité,
  coût, réseau une image sur N), et une évaluation prête pour les vidéos du banc de rejeu.
- L'intégration dans le tracker (`--modele NOM:fusion`), sa doc (§ 6.13 de `FONCTIONNEMENT.md`,
  `modeles_regard.md`) et un réglage si nécessaire (une image sur N).
- Un compte rendu dans `docs/` qui tranche : fusion retenue ou non, à quel N, avec quel niveau de
  confiance, et les passations réelles à faire pour confirmer.
