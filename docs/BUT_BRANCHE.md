# Branche `v2.g-filtre-temporel` : un filtre qui distingue fixations et saccades

Branche partie de `v2.b` le 17/12/2026. Ce fichier dit **ce qu'on cherche à obtenir**, pas comment :
la méthode est libre.

## Le problème

Le filtre One Euro du regard (`utils.OneEuroFilter`, appliqué par `SortieRegard`) fait **un seul
compromis** entre bruit et retard. Sur la passation v2 du 16/12 à 10h42 :

- en fixation, l'écart-type du regard filtré reste de **36 px en x et 88 px en y** ;
- le retard total (capture → regard filtré) est de **95 ms** ;
- le temps de montée du regard brut sur un saut de cible (phase « échelons ») est de **0,46 s**.

Régler la coupure plus bas réduit le bruit mais ajoute du retard sur les sauts ; la régler plus haut
fait l'inverse. Un seul filtre linéaire adaptatif (One Euro) ne peut pas faire les deux.

## Le but

Un filtre qui **distingue les régimes du regard** :

- en **fixation**, il lisse fort : moins de bruit ;
- sur une **saccade**, il saute vite : moins de retard ;
- en **poursuite**, il suit sans traîner.

Pistes, sans rien imposer : Kalman à changement de régime, détection de saccade par vitesse ou
accélération, réutilisation de `fixation.py`, filtre médian ou robuste aux images aberrantes.

## Contraintes

- Le One Euro reste le défaut tant que le nouveau filtre n'a pas été mesuré **en réel**. Le filtre se
  choisit par un réglage.
- Ne pas dégrader la poursuite, ni la précision en fixation, ni le nombre de clics réussis.
- Aucune mauvaise case de plus : un filtre qui saute à tort sur du bruit ne doit pas faire déclencher
  de mauvais boutons.
- Les trackers v1 et v2, le banc, `TrackerSouris` et le tracker simulé gardent la même interface.
- Mesure hors ligne possible : `mesures.csv` contient le regard **brut** (`rx`, `ry`) et **filtré**
  (`gx`, `gy`) de chaque image, on rejoue donc n'importe quel filtre sur le signal brut réel.
- Les conventions du projet s'appliquent : français, tests sans matériel, nouveau réglage déclaré
  partout où le projet l'exige (`config.py`, `editeur_modele.REGLAGES`, `config/config.yaml`,
  `FONCTIONNEMENT.md`).

## Critères de réussite

Sur les passations réelles rejouées (v1 et v2), face au One Euro :

| Critère | One Euro (16/12 10h42) | Objectif |
| --- | --- | --- |
| Écart-type en fixation (x / y) | 36 / 88 px | −30 % au moins |
| Temps de montée sur un saut de cible | 0,46 s | pas plus long que le brut + 50 ms |
| Retard total | 95 ms | ≤ 95 ms |
| Retard en poursuite | celui du One Euro | pas plus grand |
| Clics réussis (rejeu `Selecteur`) | celui du One Euro | ≥ |
| Mauvaises cases | celles du One Euro | ≤ |

## À livrer

- Le filtre, derrière un réglage (One Euro par défaut), avec ses tests.
- Un outil de rejeu hors ligne des filtres sur les passations de `resultats_banc/`.
- Un compte rendu chiffré dans `docs/` : filtres essayés, tableau comparatif sur données réelles, et
  les passations réelles restant à faire pour valider le choix.
