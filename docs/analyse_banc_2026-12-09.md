# Analyse des résultats du banc de mesure — 9 décembre 2026

Analyse des quatre passations de `eyetracker-banc` (dossier `resultats_banc/`), faite à partir des rapports HTML et des données brutes (`mesures.csv`, `resultats.json`, `session.json`).

## Sommaire

1. [Conditions des passations](#1-conditions-des-passations)
2. [En bref](#2-en-bref)
3. [Tableau comparatif](#3-tableau-comparatif)
4. [Les passations une par une](#4-les-passations-une-par-une)
5. [Ce que les rapports ne disent pas](#5-ce-que-les-rapports-ne-disent-pas)
6. [Limites du protocole](#6-limites-du-protocole)
7. [Recommandations](#7-recommandations)
8. [Annexe : détail des données](#8-annexe--détail-des-données)

---

## 1. Conditions des passations

| Passation | Tracker | Calibration | Ligne de calibration |
| --- | --- | --- | --- |
| `2026-12-09_13h07_v1` | v1 | tête strictement fixe | erreur validée x 2,6 % y 4,9 % (train x 1,5 % y 3,2 %), λ 0,002, tête : yaw 0,1° pitch 0,2° |
| `2026-12-09_13h11_v1` | v1 | cercles lents avec le nez | erreur validée x 4,0 % y 7,6 % (train x 3,4 % y 5,8 %), λ 0,002, tête : yaw 2,7° pitch 2,6° |
| `2026-12-09_13h14_v2` | v2 | tête strictement fixe | erreur validée x 2,1 % y 4,6 % (train x 1,6 % y 3,2 %), tête en mouvement x 1,0 % y 3,4 % |
| `2026-12-09_13h18_v2` | v2 | cercles lents avec le nez | erreur validée x 4,6 % y 9,7 % (train x 4,2 % y 8,8 %), tête en mouvement x 3,2 % y 9,2 % |

Communs aux quatre passations :

- écran 3840 × 2160 px, 29,4 cm de large (lu dans l'EDID d'eDP-1), soit 130,6 px/cm ;
- distance œil–écran non fournie, estimée par le tracker : 37,4 / 37,0 cm (v1), 38,9 / 40,2 cm (v2). 1° d'angle visuel vaut environ 85 px (v1) à 90 px (v2) ;
- grille 2x2 (cases 1433 × 937 px), bandes de 12 %, zone morte 30 × 40 %, durée de clic 2,0 s, délai de perte 0,5 s ;
- One Euro : `min_cutoff` 0,6 Hz, `beta` 3,0 ;
- après la calibration, tête immobile pendant le banc, sauf pendant la phase « mouvements de tête ».

Les données confirment que la tête est restée immobile hors de la phase « tête » : écart-type de 0,1 à 0,7° en yaw et en pitch, et de 0,1 à 0,3 cm en distance.

**Remarque sur le protocole.** La consigne de la v1 demande de bouger doucement la tête pendant toute la calibration : 13h11 suit le protocole, 13h07 non. La v2 demande la tête immobile pour les 16 premières cibles, puis en mouvement pour les 3 dernières : **aucune des deux passations v2 ne suit ce protocole**. 13h14 a gardé la tête fixe pendant la phase 2, et 13h18 a bougé la tête pendant la phase 1.

---

## 2. En bref

- **Calibrer la v1 avec la tête immobile donne de très mauvais résultats** (13h07) : 524 px d'erreur et 5 clics réussis sur 10, dont 4 dans la mauvaise case. Pourtant, c'est l'une des meilleures erreurs validées à la calibration. L'erreur affichée à la fin de la calibration ne permet donc pas de prévoir le comportement en usage.
- **v1 calibrée en bougeant la tête (13h11) et v2 calibrée tête fixe (13h14) se valent, tête immobile** : environ 125 à 130 px d'erreur (≈ 1,5°). Aucune des deux ne résiste aux mouvements de tête.
- **Seule la v2 calibrée en bougeant la tête (13h18) résiste aux mouvements de tête.** En contrepartie, elle a un décalage vertical d'environ 200 px. Ce décalage ne varie pas, donc un recentrage ou la recalibration au clic le corrigent.
- **Le vrai match v1 contre v2 n'a pas encore été mesuré**, puisqu'aucune passation v2 ne suit le protocole de la v2.
- **Les clignements expliquent une grande partie des défauts** : toutes les fixations « douteuses », l'essentiel de la note « moyenne » en stabilité, et un clic raté.

---

## 3. Tableau comparatif

| | v1 tête fixe (13h07) | v1 tête bouge (13h11) | v2 tête fixe (13h14) | v2 tête bouge (13h18) |
| --- | --- | --- | --- | --- |
| Erreur validée à la calibration (x / y) | **2,6 / 4,9 %** | 4,0 / 7,6 % | 2,1 / 4,6 % | 4,6 / 9,7 % |
| Exactitude moyenne au banc | **524 px · 4,0 cm · 6,1°** | 125 px · 1,0 cm · 1,5° | 132 px · 1,0 cm · 1,5° | 260 px · 2,0 cm · 2,8° |
| IC95 de l'exactitude | 445–601 px | 81–178 px | 82–188 px | 202–322 px |
| Exactitude médiane / pire cible | 470 / 783 px | 81 / 334 px | 77 / 381 px | 230 / 513 px |
| Biais global (x, y) | −176, **−475** | +42, −9 | +43, +5 | −37, **+236** |
| Erreur après recentrage (validation croisée) | 200 px | 134 px | 138 px | 145 px |
| Plancher dû au bruit | 58 px | 60 px | 68 px | 56 px |
| Écart-type en fixation (moyenne / médiane par cible) | 70 / 53 px | 75 / 43 px | 100 / 37 px | 72 / 44 px |
| Dérive (passages au centre) | 356 px | 70 px | 237 px | 16 px |
| Retard en poursuite filtré / brut | 275 / 218 ms | 283 / 213 ms | 295 / 233 ms | 260 / 195 ms |
| Gain en poursuite lente (x / y) | 0,83 / 0,97 | 0,95 / **0,57** | 0,93 / 0,78 | 0,98 / 0,89 |
| Erreur tête en mouvement | 1231 px | 737 px | 1292 px | **316 px** |
| Amplitude réalisée yaw / pitch | 14° / 13° | 34° / 37° | 34° / 38° | 22° / 29° |
| Pente tête yaw / pitch (px/°) | 124 / 209 | 42 / 80 | **215** / 46 | **18 / 27** |
| Clics réussis | 5/10 (4 mauvaises cases, 1 omission) | 10/10 | 8/10 (2 omissions) | 10/10 |
| Mesures dans la bonne case (grille 2x2) | 57,6 % | 99,4 % | 98,5 % | 89,6 % |
| Grille fiable à 95 % | 1x2 | 3x4 | 3x4 | 2x3 |
| Diamètre de cible fiable (95 %) | 1643 px | 726 px | 697 px | 1056 px |
| Perte de données | 1,0 % | 1,2 % | 3,4 % | 1,6 % |
| Coupures (nombre, plus longue) | 5, 268 ms | 6, 242 ms | 14, 300 ms | 8, 299 ms |
| Mesures par seconde | 25,0 | 25,9 | 23,9 | **19,8** |
| Mesures hors zone safe (110 %) | **25,9 %** | 0,2 % | 1,0 % | 3,0 % |
| Verdict du banc | faible | bonne | faible | limitée |

---

## 4. Les passations une par une

### 4.1 13h07, v1, tête fixe : la calibration la plus flatteuse est la pire en usage

Pendant la calibration, l'écart-type de la tête était de 0,1° en yaw et 0,2° en pitch. Les coefficients « tête » de la régression ridge sont donc appris presque sans données. La normalisation des colonnes est bornée par `SD_FLOORS`, mais les coefficients restent arbitraires dès que la tête s'éloigne de la pose de calibration.

Pendant la séance, la tête a doucement piqué vers le bas :

| Phase | Yaw moyen | Pitch moyen |
| --- | --- | --- |
| Fixation | −2,2° | 3,8° |
| Poursuite | −2,1° | 6,3° |
| Sélection | −0,9° | 7,3° |

Conséquences :

- **Couplage parasite du pitch vers l'axe x** : sur les 15 fixations, le biais horizontal suit le pitch moyen de l'essai (r = 0,81, p = 0,0003, pente ≈ +143 ± 29 px/°). Il passe de −316 px (pitch 2,9°) à +23 px (pitch 4,9°). Un modèle correct n'aurait pas de lien entre le pitch et l'axe x. C'est le signe d'une extrapolation incontrôlée des termes de tête. Attention : l'ordre des cibles se confond en partie avec le temps, donc la corrélation est indicative.
- **Curseur systématiquement trop haut** : le biais vertical est de −475 px en moyenne, jusqu'à −782 px pour la cible (0,5 ; 0,12), soit un regard prédit au-dessus de l'écran.
- **Clics** : les 4 erreurs vont toutes vers le haut ou le côté (case 3 → 1, case 2 → 0 deux fois, bande droite → case 1), plus une omission.
- **Mode safe** : 26 % des mesures sont hors de la zone de 110 %. En usage réel, l'écran serait souvent voilé.
- **Poursuite** : 941 à 1287 px d'erreur avec des gains corrects (0,83 à 1,11) : c'est le même décalage global, pas un problème de dynamique.
- **Tête** : 124 et 209 px/°, soit 1,5 et 2,5 fois l'erreur qu'on aurait sans aucune compensation (≈ 85 px/°). Le modèle amplifie les mouvements de tête au lieu de les compenser.

Le code prévient déjà quand l'écart-type de la tête est inférieur à 0,8° (§ 5.3 de FONCTIONNEMENT.md), et ce cas aurait déclenché l'avertissement. Il montre qu'un simple avertissement ne suffit pas.

### 4.2 13h11, v1, tête bougeant : très bien tant que la tête reste immobile

- Exactitude de 125 px (médiane 81 px), biais global quasi nul, dérive de 70 px, 10 clics réussis sur 10, grille 3x4 tenable.
- Le banc l'indique : la correction affine et le recentrage n'apportent rien (134 et 123 px en validation croisée). L'erreur restante est locale (coins à 190 px contre 59 px au centre) ou due au bruit.
- **Compression verticale** : le gain vertical en poursuite est de 0,57 (lente) et 0,58 (rapide), contre 0,95 et 1,01 en horizontal. On la retrouve en fixation : les cibles extrêmes sont ramenées vers le centre, avec des biais de +227 px pour (0,12 ; 0,12), −299 px pour (0,5 ; 0,88), −132 px pour (0,88 ; 0,88) et −109 px pour (0,12 ; 0,88).
  - Hypothèse : pendant la calibration en cercles, le pitch de la tête et l'angle vertical de l'œil varient en sens inverse (on garde les yeux sur la cible). Les colonnes sont corrélées, et la ridge répartit le signal vertical entre les deux. Une fois la tête immobile, la part attribuée à l'œil est trop faible.
- **Pitch non compensé** : 80 px/° en pitch, contre ≈ 84 px/° pour 1° à 37 cm, ce qui correspond à une absence totale de compensation. Le yaw est compensé à moitié (42 px/°). Erreur de 737 px tête en mouvement, avec des pointes au 95e centile à 3038 px.

### 4.3 13h14, v2, tête fixe : exacte, mais très fragile aux mouvements de tête

- Exactitude de 132 px (médiane 77 px), équivalente à 13h11.
- **Mouvements de tête** : 215 px/° en yaw, soit 2,5 fois l'erreur sans compensation. C'est ce que prévoit FONCTIONNEMENT.md au § 6.9 : sans mouvement de tête dans la phase 2, le gain des angles de l'œil et l'échelle de distance (`P_KF`) ne se distinguent pas. L'erreur moyenne est de 1292 px, mais l'erreur de la position moyenne n'est que de 51 px : les erreurs sont symétriques, ce qui confirme un problème de gain et non un décalage.
- L'erreur « tête en mouvement » de la calibration (1,0 / 3,4 %) paraissait excellente. Elle ne mesurait rien, puisque la tête n'a pas bougé pendant cette phase.
- **Fixations douteuses n° 1, 4 et 7** (écarts-types de 346, 226 et 402 px) : ce sont des clignements (voir § 5.1). Sans elles, l'exactitude moyenne passe à 125 px, et l'écart-type médian par cible (37 px) est le plus faible des quatre passations.
- **Dérive « notable » de 237 px** : elle repose uniquement sur le dernier passage au centre (biais vertical de −216 px, fixation 14). Les deux premiers passages étaient à 52 et 33 px.
- **Les deux clics ratés sont des omissions**, sans aucune mauvaise case :
  - essai 1 (case 0, cible à y = 0,28) : le regard reste vers y ≈ 0,46 à 0,51 pendant toute la durée de l'essai, au bord de la case. Il passe sans doute de la case à la marge entre les cases, ce qui remet le chrono à zéro (66 % du temps dans la case). La fixation 11, à un endroit proche, n'avait que 22 px de biais vertical. Cet essai suit directement la phase « tête », où la distance est montée jusqu'à 47 cm. La distance moyenne passe ensuite de 38,8 cm (fixations) à 39,6 cm (sélection). La tête s'est probablement replacée un peu autrement, et ce modèle est sensible à la distance (`P_KF` mal déterminé). La case 0 est réussie plus tard, à l'essai 6 ;
  - essai 4 (bande gauche) : regard stable dans la bande pendant 1,9 s, puis pic à y = 1,88 (bien en dessous de l'écran) pendant environ 0,1 s, retour vers y ≈ 0,8 en 0,5 s. Aucune image invalide dans cet essai : c'est très probablement un début de clignement non détecté (score inférieur à 0,6). Ce seul pic, par la zone safe ou la sortie de case, a annulé 1,9 s de fixation sur les 2 s nécessaires (93 % du temps dans la case).

### 4.4 13h18, v2, tête bougeant : seule passation vraiment robuste aux mouvements de tête

- **Tête** : 18 px/° en yaw et 27 px/° en pitch, soit une compensation de 70 à 80 % des rotations. L'erreur est de 316 px, rapport de 1,5. L'amplitude réalisée était plus faible (22° / 29° contre 34° / 37° pour 13h11 et 13h14), ce qui avantage un peu cette passation, mais les pentes en px/° restent nettement meilleures.
- **Décalage vertical constant** : +236 px en moyenne (regard prédit trop bas), et une dérive de 16 px seulement (+201, +178 et +199 px aux trois passages au centre). Le banc estime qu'un recentrage ferait passer l'erreur de 260 à 145 px (validation croisée). En usage réel, la recalibration au clic le corrigerait aussi.
- La calibration est moins bonne (y 9,7 %). C'est logique : la tête a bougé pendant les 16 cibles où la consigne de la v2 demande de la garder immobile. On ne sait pas d'où vient exactement le décalage ; une piste est que la pose moyenne pendant la calibration (centre des cercles) ne correspond pas à la pose de repos.
- 10 clics sur 10 malgré seulement 89,6 % des mesures dans la bonne case (voir § 5.5).
- **Cadence de 19,8 mesures/s** (intervalle médian de 50 ms, contre 40 ms pour les autres). Deux explications possibles : le coût de calcul de la v2 par image (Procrustes robuste), ou plus probablement l'auto-exposition de la webcam, qui réduit la cadence quand la lumière baisse. 13h14 (v2 aussi) était à 23,9 mesures/s.

---

## 5. Ce que les rapports ne disent pas

### 5.1 Les fixations « douteuses » sont des clignements

Les rapports écrivent que l'utilisateur « a peut-être quitté la cible des yeux ». Les séries temporelles montrent un autre scénario, le même à chaque fois :

1. une image aberrante juste avant la coupure, parce que la paupière qui commence à se fermer n'atteint pas encore le seuil de clignement (0,6) ;
2. une coupure de 150 à 300 ms (clignement détecté, puis `BLINK_HOLD_S`) ;
3. au retour, le regard filtré reste décalé pendant 300 à 400 ms, parce que le filtre One Euro a absorbé l'image aberrante.

Exemple, 13h14, fixation 7 (erreur en px au fil du temps) : `1.4 s : 95` → `1.5 s : 1718` → coupure → `1.7 s : 749` → `1.8 s : 500` → `1.8 s : 304` → `1.9 s : 142`.

Saut du regard brut entre les deux images qui précèdent chaque coupure (hors phase « tête ») :

| Passation | Coupures | Saut médian avant la coupure | Sauts > 300 px avant | Sauts > 300 px après |
| --- | --- | --- | --- | --- |
| 13h07 v1 | 5 | 403 px | 4 | 2 |
| 13h11 v1 | 6 | 1378 px | 4 | 4 |
| 13h14 v2 | 14 | 862 px | 11 | 7 |
| 13h18 v2 | 8 | 310 px | 4 | 7 |

Au total, 23 coupures sur 33 sont précédées d'un saut de plus de 300 px.

Conséquence sur la stabilité : l'écart-type médian par cible est de 37 à 53 px (≈ 0,5°), contre 70 à 100 px en moyenne. Le RMS image par image médian est de 7 à 10 px, contre 17 à 66 px en moyenne. **La note « moyen » en stabilité vient surtout des clignements, pas du bruit du tracker.**

On remarque aussi que la fixation n° 1 (premier saut vers le coin (0,12 ; 0,12)) est signalée douteuse dans 3 passations sur 4.

### 5.2 La robustesse aux mouvements de tête est notée sur un rapport

Le banc note ce critère sur le rapport entre l'erreur tête en mouvement et l'erreur tête immobile au centre. Cela fausse le classement :

- 13h07, déjà mauvaise tête immobile (référence 528 px), obtient « moyen » avec 1231 px (rapport 2,3) ;
- 13h11, très bonne tête immobile (référence 64 px), obtient « insuffisant » avec 737 px (rapport 11,5).

L'amplitude des mouvements n'est pas contrôlée : 14° / 13° à 13h07, 34° / 37° à 13h11, 22° / 29° à 13h18. Un utilisateur qui bouge moins est avantagé.

**Une mesure plus juste est la pente en px/°**, à comparer à l'erreur qu'on aurait sans aucune compensation (1° ≈ 85 à 90 px à cette distance) :

| Passation | Yaw | Pitch | Lecture |
| --- | --- | --- | --- |
| 13h07 v1 fixe | 124 px/° (1,5×) | 209 px/° (2,5×) | amplifie les mouvements |
| 13h11 v1 bouge | 42 px/° (0,5×) | 80 px/° (≈ 1×) | yaw à moitié compensé, pitch pas du tout |
| 13h14 v2 fixe | 215 px/° (2,5×) | 46 px/° (0,5×) | yaw fortement amplifié |
| 13h18 v2 bouge | 18 px/° (0,2×) | 27 px/° (0,3×) | compense 70 à 80 % |

### 5.3 La mesure de latence n'est pas cohérente

- Le rapport affirme que l'œil suit une cible prévisible presque sans retard, et attribue donc tout le retard de poursuite (200 à 360 ms) au système.
- Or la réponse à un saut de cible commence 210 à 260 ms après le saut (10 % du mouvement), latence saccadique humaine comprise (environ 180 à 250 ms d'après le rapport lui-même). Cela laisse peu de place à un retard système de 250 ms.
- Le retard brut dépend de la trajectoire : 250 à 295 ms en poursuite lente, contre 140 à 175 ms en poursuite rapide. Un retard purement système ne dépendrait pas de la vitesse. En poursuite lente (0,1 Hz en x), la fenêtre d'analyse couvre environ une seule période : la corrélation croisée est mal conditionnée, et sensible aux erreurs de décalage et de gain.
- Les cibles apparaissent toujours dans le même ordre, toutes les 2,6 s, dans les quatre passations : l'œil peut anticiper les sauts, ce qui réduit la latence saccadique mesurée.

Aucune des deux mesures n'est propre. Ce qui est fiable : **le filtre ajoute environ 30 ms sur un saut et 60 à 70 ms en poursuite** (différence filtré − brut). Le retard supplémentaire en poursuite lente est cohérent avec le One Euro, dont la coupure est basse à faible vitesse.

### 5.4 Les écarts de taux de clics ne sont pas significatifs

Avec 10 essais :

- 8/10 contre 10/10 : test exact de Fisher, p = 0,47 → pas de différence démontrée ;
- 5/10 contre 10/10 : p = 0,03 → différence significative.

Le banc met aussi dans le même taux les **omissions** (rien ne se déclenche : sans conséquence, l'utilisateur recommence) et les **mauvaises cases** (une action non voulue est déclenchée). 13h14 est classée « confiance faible » à cause de 2 omissions, alors qu'elle n'a déclenché aucune mauvaise case.

### 5.5 Pour des grandes cases, les pics ponctuels comptent plus que le biais

- 13h14 garde 98,5 % des mesures dans la bonne case, mais ne réussit que 8 clics sur 10.
- 13h18 n'en garde que 89,6 %, mais réussit les 10 clics.

Le `Selecteur` remet le chrono à zéro dès que la case visée change. Avec une grille 2x2, ce qui fait échouer un clic, c'est un pic bref (clignement non détecté, passage dans une marge entre cases) et non un biais constant qui laisse le regard dans la case.

### 5.6 L'erreur de calibration affichée ne prédit pas l'usage

| Passation | Erreur validée (x / y, en px) | Exactitude au banc |
| --- | --- | --- |
| 13h07 v1 fixe | 100 / 106 px | 524 px |
| 13h11 v1 bouge | 154 / 164 px | 125 px |
| 13h14 v2 fixe | 81 / 99 px | 132 px |
| 13h18 v2 bouge | 177 / 210 px | 260 px |

La validation LOPO ne réutilise que des données prises tête immobile dans la même pose. Elle ne dit rien de la généralisation à une pose légèrement différente, qui est le vrai problème de 13h07.

### 5.7 Le pourcentage vertical affiché à la calibration est trompeur

Le pourcentage y est calculé sur la hauteur de l'écran (2160 px) et le pourcentage x sur la largeur (3840 px). « x 2,6 % y 4,9 % » correspond en réalité à 100 px et 106 px : les erreurs horizontale et verticale sont proches en pixels. Afficher les erreurs en px (ou en degrés) éviterait de croire à un problème vertical spécifique.

### 5.8 La recalibration au clic n'est pas testée par le banc

Le banc rejoue la logique de sélection, mais sans la recalibration au clic ni le recentrage. En usage réel :

- le décalage stable de 13h18 serait corrigé après quelques clics ;
- à 13h07, la recalibration au clic aggraverait les choses : un clic dans la mauvaise case donne au tracker le centre de cette mauvaise case comme cible (`cible = a · centre + (1 − a) · regard`), ce qui renforce l'erreur. La recalibration au clic ne fonctionne que si l'erreur initiale est inférieure à une demi-case.

---

## 6. Limites du protocole

- **Un seul utilisateur, une seule passation par condition**, toujours dans le même ordre (v1 fixe → v1 bouge → v2 fixe → v2 bouge), en 11 minutes. La fatigue, l'apprentissage et la lumière se mélangent aux effets des trackers.
- **Cibles dans le même ordre et au même rythme** dans les quatre passations (anticipation possible).
- **Distance estimée**, pas mesurée : 37 à 40 cm, avec deux hypothèses (champ de caméra de 60°, écart entre les yeux de 6,3 cm). Toutes les valeurs en degrés en dépendent. Une webcam d'ordinateur portable a souvent un champ plus large que 60°.
- **10 clics seulement** : les intervalles de confiance sont très larges (72 à 100 % pour un 10/10).
- **Dérive calculée sur 3 passages au centre** en 37 s : un seul passage aberrant suffit à déclencher l'alerte « dérive notable » (13h14).
- **Régions de l'écran** évaluées sur 3 ou 4 cibles chacune : les conclusions « coins dégradés » reposent souvent sur une ou deux cibles contaminées par un clignement.
- **Phase « tête » non guidée** : amplitude et vitesse varient d'une passation à l'autre.

---

## 7. Recommandations

### 7.1 Tracker

1. **Clignements** :
   - retarder la sortie d'une image pour pouvoir jeter celle qui précède la détection (un tampon d'une image, environ 40 ms de retard) ;
   - ou détecter la montée du score de clignement (dérivée) plutôt que son seul dépassement du seuil ;
   - réinitialiser le filtre One Euro après une coupure, au lieu de lui faire absorber l'image aberrante ;
   - rejeter les sauts physiquement impossibles, par exemple un regard qui sort franchement de l'écran en une seule image.
2. **Sélection** : tolérer les sorties de case de moins de 150 à 200 ms sans remettre le chrono à zéro (période de grâce). C'est le seul défaut de 13h14, et cela rendrait le mode safe moins sensible aux pics isolés.
3. **v1** : refuser la calibration, ou proposer de la refaire, quand l'écart-type de la tête est trop faible, au lieu d'un simple avertissement.
4. **v2** : vérifier que la tête a vraiment bougé pendant la phase 2 (variation du yaw, du pitch et de la distance) et qu'elle était immobile pendant la phase 1, et prévenir sinon.
5. **Recalibration au clic** : ne pas l'appliquer (ou réduire son poids) quand le regard au moment du clic est loin du centre de la case, pour éviter de renforcer une erreur de case.
6. **Calibration** : afficher l'erreur en px ou en degrés plutôt qu'en pourcentage de chaque axe.
7. **Webcam** : fixer l'exposition pour garder 25 à 30 mesures/s.

### 7.2 Banc

1. Noter la robustesse à la tête en px/°, comparée à l'erreur sans compensation, et guider l'amplitude des mouvements (cible qui indique où tourner la tête).
2. Repérer les fenêtres de clignement (images autour de chaque coupure) et les exclure, ou les compter à part, au lieu de les présenter comme des « fixations douteuses ».
3. Séparer omissions et mauvaises cases dans le verdict des clics, et passer à 30 essais ou plus.
4. Tirer au hasard l'ordre et le rythme des cibles (avec une graine enregistrée dans `session.json`).
5. Mesurer la latence directement (horodatage de capture de l'image comparé à la sortie du regard, ou flash filmé), plutôt que de la déduire de la poursuite.
6. Calculer la dérive par régression sur toutes les fixations, avec un intervalle de confiance, plutôt que sur 3 passages au centre.
7. Ajouter une option qui rejoue la sélection avec la recalibration au clic et le recentrage, pour estimer les performances réelles.
8. Petit bug d'affichage : « le filtre le divise par 1 » devrait afficher 1,5 (RMS image par image de 25,2 → 17,3 px dans 13h11) ; l'arrondi est fait à l'entier.

### 7.3 Prochaine passation

Refaire la v2 **en suivant son protocole** : tête immobile pour les 16 cibles, puis en bougeant la tête pour les 3 dernières, avec `--distance-cm` mesuré. C'est le seul moyen de savoir si la v2 peut avoir à la fois l'exactitude de 13h14 et la robustesse à la tête de 13h18. Idéalement, répéter chaque condition 2 ou 3 fois, dans un ordre alterné.

---

## 8. Annexe : détail des données

### 8.1 Pose de la tête par phase (moyenne ± écart-type)

Les angles v1 et v2 ne sont pas dans le même repère (la v2 mesure la pose par rapport à son propre modèle de tête) : ne comparer que les passations d'un même tracker.

| Passation | Phase | Yaw | Pitch | Distance |
| --- | --- | --- | --- | --- |
| 13h07 v1 | fixation | −2,2 ± 0,2° | 3,8 ± 0,7° | 37,6 ± 0,3 cm |
| | poursuite | −2,1 ± 0,2° | 6,3 ± 1,0° | 37,4 ± 0,2 cm |
| | tête | −0,4 ± 3,2° | 5,9 ± 3,4° | 37,5 ± 1,0 cm |
| | sélection | −0,9 ± 0,3° | 7,3 ± 0,5° | 37,1 ± 0,2 cm |
| 13h11 v1 | fixation | −2,4 ± 0,3° | 1,9 ± 0,4° | 36,8 ± 0,3 cm |
| | poursuite | −2,8 ± 0,1° | 2,4 ± 0,5° | 36,6 ± 0,2 cm |
| | tête | −2,6 ± 8,3° | 1,2 ± 9,0° | 37,4 ± 1,4 cm |
| | sélection | −2,1 ± 0,2° | 1,9 ± 0,6° | 37,7 ± 0,2 cm |
| 13h14 v2 | fixation | −3,0 ± 0,2° | 17,1 ± 0,7° | 38,8 ± 0,2 cm |
| | poursuite | −2,7 ± 0,1° | 17,3 ± 0,6° | 38,8 ± 0,1 cm |
| | tête | −2,8 ± 7,5° | 16,8 ± 9,0° | 39,5 ± 2,3 cm |
| | sélection | −3,4 ± 0,2° | 17,1 ± 0,4° | 39,6 ± 0,1 cm |
| 13h18 v2 | fixation | −2,8 ± 0,2° | 13,4 ± 0,5° | 40,2 ± 0,1 cm |
| | poursuite | −3,2 ± 0,1° | 13,8 ± 0,6° | 40,2 ± 0,1 cm |
| | tête | −3,6 ± 5,6° | 14,3 ± 7,8° | 40,5 ± 1,9 cm |
| | sélection | −3,3 ± 0,2° | 13,8 ± 0,7° | 41,0 ± 0,1 cm |

### 8.2 Biais par fixation (px, x / y)

| n° | Cible | 13h07 v1 | 13h11 v1 | 13h14 v2 | 13h18 v2 |
| --- | --- | --- | --- | --- | --- |
| 0 | 0,50 ; 0,50 | −316 / −576 | +38 / −9 | +49 / +17 | −34 / +201 * |
| 1 | 0,12 ; 0,12 | −388 / −628 * | +137 / +227 | +355 / +138 * | −8 / +323 * |
| 2 | 0,50 ; 0,88 | −282 / −368 | +83 / −299 | +31 / +22 | −57 / +192 |
| 3 | 0,88 ; 0,12 | −370 / −350 | +26 / +1 | +41 / +295 | −236 / +260 |
| 4 | 0,12 ; 0,50 | −159 / −683 | 0 / +62 | −69 / +23 * | −112 / +67 |
| 5 | 0,31 ; 0,69 | −182 / −406 | +163 / +58 * | +27 / −43 | −5 / +46 |
| 6 | 0,88 ; 0,50 | −171 / −319 | −6 / −78 | +38 / +165 | −159 / +487 |
| 7 | 0,50 ; 0,50 | −107 / −432 | −67 / +14 | −29 / +16 * | −27 / +178 |
| 8 | 0,88 ; 0,88 | −202 / −169 | −22 / −132 * | −59 / −49 | −50 / +475 |
| 9 | 0,69 ; 0,69 | −136 / −250 | +81 / +9 | +88 / +5 | +81 / +351 |
| 10 | 0,69 ; 0,31 | −153 / −508 | −52 / +22 | −29 / −212 | −17 / +229 |
| 11 | 0,31 ; 0,31 | −76 / −728 | −11 / +90 | +60 / +22 | +91 / +272 |
| 12 | 0,12 ; 0,88 | −99 / −460 | +315 / −109 * | +168 / −76 | +135 / +20 |
| 13 | 0,50 ; 0,12 | −18 / −782 | −52 / +76 | −34 / −28 | −104 / +236 |
| 14 | 0,50 ; 0,50 | +23 / −470 | +3 / −69 | +7 / −216 | −50 / +199 |

\* fixation signalée « à dispersion anormale » par le banc.

### 8.3 Essais de sélection

| n° | Case visée | 13h07 v1 | 13h11 v1 | 13h14 v2 | 13h18 v2 |
| --- | --- | --- | --- | --- | --- |
| 0 | 3 | **erreur → 1** | réussi 2,41 s | réussi 2,35 s | réussi 2,36 s |
| 1 | 0 | réussi 2,31 s | réussi 2,44 s | **aucun** (66 % dans la case) | réussi 2,44 s |
| 2 | 2 | **erreur → 0** | réussi 2,30 s | réussi 2,34 s | réussi 2,33 s |
| 3 | 1 | réussi 2,34 s | réussi 2,37 s | réussi 2,67 s | réussi 2,49 s |
| 4 | gauche | réussi 2,34 s | réussi 2,51 s | **aucun** (93 % dans la case) | réussi 2,37 s |
| 5 | 1 | réussi 2,40 s | réussi 3,15 s | réussi 3,15 s | réussi 3,20 s |
| 6 | 0 | réussi 2,31 s | réussi 3,01 s | réussi 2,41 s | réussi 2,39 s |
| 7 | droite | **erreur → 1** | réussi 2,38 s | réussi 2,47 s | réussi 2,56 s |
| 8 | 2 | **erreur → 0** | réussi 2,40 s | réussi 2,34 s | réussi 2,33 s |
| 9 | 3 | **aucun** | réussi 2,40 s | réussi 2,31 s | réussi 2,43 s |

Le temps médian pour cliquer est de 2,33 à 2,41 s pour une durée de fixation de 2,0 s : la saccade et la convergence du filtre coûtent 0,3 à 0,4 s par clic.

### 8.4 Part des mesures dans la bonne case selon la grille

| Grille | 13h07 v1 | 13h11 v1 | 13h14 v2 | 13h18 v2 |
| --- | --- | --- | --- | --- |
| 1x2 | 100 % | 100 % | 99,6 % | 99,6 % |
| 2x2 | 63,3 % | 99,4 % | 98,7 % | 97,0 % |
| 2x3 | 62,9 % | 98,4 % | 97,5 % | 97,0 % |
| 3x3 | 23,6 % | 96,3 % | 96,6 % | 81,4 % |
| 3x4 | 22,1 % | 95,5 % | 95,3 % | 81,4 % |
| 4x4 | 13,7 % | 89,8 % | 90,4 % | 63,1 % |
| 4x5 | 13,7 % | 89,0 % | 88,7 % | 63,1 % |
| 5x6 | 4,9 % | 78,2 % | 69,9 % | 43,9 % |

(Mesures de fixation replacées au centre de chaque case, zone centrale seulement, bandes exclues. La ligne 2x2 diffère légèrement du critère « grille actuelle » du rapport, qui utilise les vraies dimensions des cases.)
