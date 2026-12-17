# Calibration riche du tracker v2 : conception, durée et premiers résultats (17/12/2026)

Branche `v2.d-enhanced-calib`. Le but est dans [BUT_BRANCHE.md](BUT_BRANCHE.md) et le fonctionnement détaillé au § 6.9 bis de [FONCTIONNEMENT.md](FONCTIONNEMENT.md#69-bis-calibration-riche-calibrationriche-réglage-avancecalibration_protocole).

**En bref.**
- Le nouveau protocole (`avance.calibration_protocole: riche`, par défaut) dure **48 s** en simulation, ajustement compris, contre **80 s** pour l'ancien (118 s à 7,5 images/s).
- Son erreur annoncée vient de cibles que le modèle n'a pas vues. En simulation, elle est plus proche de l'erreur en usage : 0,20° d'écart, contre 0,36° pour l'ancien.
- L'exactitude en usage n'est **pas meilleure en simulation** : 0,77° contre 0,69°, sur 8 utilisateurs virtuels, une différence non significative.
- **Rien n'est encore mesuré avec une vraie caméra.** Les critères de réussite de la branche se jugent au banc (§ 5).

## 1. Conception retenue

| Étape | Contenu | Durée |
| --- | --- | --- |
| Consigne | La première cible est affichée, avec 2 s de lecture en plus | 2,0 s |
| Cibles fixes | Centre puis 4 coins. On plisse les yeux sur 2 coins, pour le terme d'ouverture `ap` | 5 × 2,0 s |
| Poursuite | « 8 couché » sur tout l'écran : départ progressif depuis le centre, vitesse au plus 0,45 fenêtre/s (≈ 10°/s), retour au centre | 1,0 + 14,5 s |
| Tête | Les yeux restent sur une cible, le nez suit un cercle qui en fait le tour. Deux cibles | 2 × 6,2 s |
| Contrôle | 4 cibles jamais vues, au milieu des quadrants | 4 × 1,8 s |
| Ajustement | Levenberg-Marquardt, sans LOPO | 0,2 à 0,6 s |

Choix et raisons :
- **Peu de cibles fixes, aux coins.** La poursuite couvre l'intérieur et les milieux des bords, mais pas les coins, qui ancrent l'affine. Le centre vient en premier, parce que c'est la cible la plus facile à trouver.
- **Le retard du regard est estimé, pas supposé.** Au banc, le regard brut suit une cible mobile avec 0,26 à 0,32 s de retard à 28 images/s, et 0,6 s à 7,5 images/s : MediaPipe lisse les landmarks (temps de montée de 0,3 à 0,46 s sur un saut). Le retard est celui qui explique le mieux la cible décalée par un polynôme des angles œil/tête lissés. Les saccades de rattrapage et l'amorce de la poursuite sont écartées. La poursuite est lente, pour que le lissage se réduise à peu près à un retard pur.
- **Tête guidée par un cercle « nez ».** C'est le geste de la phase tête du banc, que les utilisateurs suivent bien (amplitude obtenue ≈ amplitude visée). La cible restant fixe, l'étiquette du regard est exacte. On ne demande plus d'avancer et de reculer la tête :
  - c'est l'avertissement qui revenait 3 fois sur 4 ;
  - la rotation autour du cou déplace déjà les yeux de plusieurs cm ;
  - les jauges et l'avertissement ne portent donc plus que sur gauche-droite et haut-bas.
- **Validation de fin sur des cibles non vues.** L'erreur annoncée est l'exactitude de ces cibles, au sens du banc : |biais| moyen par cible et par axe. La LOPO de l'ancien protocole, elle, valide sur des points vus dans le même état. Le biais moyen passe par le jugement du contrôle de dérive (1,5°), ce qui supprime la pause de 10 s et les 3 cibles de l'ancien contrôle. Le modèle final est ensuite **réajusté avec ces 4 cibles** : ce sont les données les plus récentes.
- **Ce qui ne change pas :**
  - le format du fichier de calibration ;
  - l'interface des trackers : `calibration_hint` et `calibration_state` délèguent maintenant à l'objet de calibration ;
  - `TrackerSouris` et le tracker simulé, qui ne calibrent pas ;
  - l'ancien protocole, toujours disponible avec `calibration_protocole: grille`.
- **La v1 garde sa grille.** Sans modèle de tête, la phase tête la dégraderait, et la poursuite demanderait une autre régression (§ 6.9 bis de FONCTIONNEMENT.md).

## 2. Comment c'est vérifié sans caméra

- **Tests** (`tests/test_v2_calibration_riche.py`, 22 tests) :
  - trajectoire : départ progressif, vitesse bornée, couverture de l'écran ;
  - estimation du retard : à ±20 ms près sur des retards de 0 à 0,4 s, à 30 et à 7,5 images/s, saccades écartées ;
  - durée nominale sous 50 s ; reprises limitées ;
  - consignes, cercle « nez » et jauges ;
  - ajustement complet avec un utilisateur virtuel : erreur annoncée < 0,8°, et à moins de 0,5° de l'erreur en usage ;
  - tracker complet parcouru par `step()` : statut, contrôle, rechargement du fichier ;
  - cibles de contrôle décalées : calibration à refaire ;
  - réglage, `creer_tracker` et réglage à chaud ;
  - dessin du cercle « nez ».
- **Utilisateur virtuel** (`banc/simulation_v2.py`). Une tête 3D synthétique est projetée en landmarks, puis passe par les vraies classes `Calibration3D`, `CalibrationRiche`, `ControleDerive`, `HeadModel` et `GeoGazeModel`. Paramètres tirés au hasard par utilisateur :
  - kappa, et gain mesuré des angles, avec un vertical écrasé (0,6 à 0,9) ;
  - effet des paupières sur φ, relâchement des paupières en 20 à 40 s, et « dérive cachée » que `ap` ne voit pas : 1 à 4°, vers le haut 3 fois sur 4 ;
  - lissage de type MediaPipe (0,08 à 0,18 s) et bruit (~0,4° par image) ;
  - saccades, et poursuite de gain 0,85 à 0,95 avec rattrapages ;
  - clignements ;
  - tête qui tourne autour du cou. Avec l'ancien protocole, elle fait des mouvements libres d'amplitude propre à l'utilisateur (avant-arrière de 0,2 à 2 cm) ; avec le cercle, elle le suit avec un gain de 0,6 à 1 et un retard de 0,25 à 0,5 s.

  Après la calibration (et le contrôle de dérive pour l'ancien protocole), l'usage est évalué 5 s plus tard. On rejoue les phases « fixation » (15 cibles du banc) et « tête » (repère nez du banc). Le regard est prédit image par image, sans filtre ni recalibration au clic, sur un écran de 3840 × 2160 px et 30 cm.

## 3. Résultats en simulation (8 utilisateurs, graines 0 à 7)

Commande : `PYTHONPATH=src venv/bin/python -m eyetracker.banc.simulation_v2 --n 8 [--fps 7.5] [--sans-derive] [--detail]`.

Colonnes :
- **annoncé** : l'erreur que voit l'utilisateur, hypot des deux axes du statut ;
- **usage** : exactitude moyenne des 15 fixations du banc ;
- **écart** : |annoncé − usage|, moyenne par utilisateur ;
- **tête** : erreur moyenne pendant la phase tête du banc ;
- **avert. tête** : avertissement « la tête n'a pas assez bougé ».

| Cas | Protocole | Durée | Annoncé | Usage | Écart | Tête | Avert. tête |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 30 images/s, avec dérive | grille | 80,1 s | 1,06° | 0,69° | 0,36° | 1,10° | 3/8 (1 avant-arrière) |
| | **riche** | **48,0 s** | 0,57° | 0,77° | **0,20°** | 1,14° | **0/8** |
| 7,5 images/s, avec dérive | grille | 118,0 s | 1,02° | 0,61° | 0,41° | 1,05° | 3/8 (1 avant-arrière) |
| | **riche** | **49,8 s** | 0,68° | 0,83° | **0,15°** | 1,08° | **0/8** |
| 30 images/s, sans dérive | grille | 79,7 s | 0,87° | 0,20° | 0,67° | 0,89° | 2/8 |
| | **riche** | **48,0 s** | 0,22° | 0,27° | **0,07°** | 0,97° | **0/8** |

Variantes du protocole riche (30 images/s, avec dérive, mêmes utilisateurs ; référence : usage 0,77°, écart 0,20°) :

| Variante | Annoncé | Usage | Écart | Lecture |
| --- | --- | --- | --- | --- |
| Sans poursuite (poids nul) | 1,11° | 0,72° | 0,39° | En simulation, la poursuite n'améliore **pas** l'exactitude en usage. Elle rend l'erreur annoncée plus juste : les cibles de contrôle, au milieu de l'écran, sont mieux prédites |
| Retard forcé à 0 | 0,58° | 0,81° | 0,23° | Estimer le retard est utile (+0,04°). Sans dérive, l'effet était plus net lors d'un essai antérieur aux réglages finaux du bruit et de l'estimateur : 0,43° → 0,61° |
| Cibles de contrôle hors du modèle final | 0,57° | 0,91° | 0,34° | Les réintégrer est ce qui aide le plus (0,91° → 0,77°) |

Lecture honnête :
1. **Durée.** L'objectif de moins de 60 s est atteint avec marge (48 à 50 s), même à 7,5 images/s. L'ancien protocole y passe à 118 s : à cette cadence, une cible fixe demande 15 images en 2 s, et la moindre perte la fait reprendre.
2. **Erreur annoncée.** Elle prédit mieux l'usage : 0,07 à 0,20° d'écart, contre 0,36 à 0,67°. Elle reste un peu optimiste quand le regard dérive encore après la calibration. Dans le simulateur, la LOPO de l'ancien protocole est **pessimiste** : elle moyenne l'erreur image par image, bruit compris. Au banc réel, elle était optimiste (1,4° annoncé, 2,9° mesuré). Le simulateur ne reproduit donc pas l'écart réel de l'ancien protocole : seule la passation réelle tranchera.
3. **Exactitude.** Elle est équivalente, voire un peu moins bonne (16 cibles fixes contre 5 + poursuite). Le simulateur suppose que l'état des yeux pendant une poursuite est celui des fixations. Or c'est là qu'est l'argument principal de la poursuite (yeux moins écarquillés) : il ne peut pas être démontré sans caméra.
4. **Mouvement de tête.** Le cercle donne toujours assez d'amplitude en simulation, mais c'est une hypothèse du simulateur (gain de suivi de 0,6 à 1). Au banc, la phase tête guidée était bien suivie. L'erreur pendant la phase tête du banc est la même avec les deux protocoles (≈ 1,1°, dominée par le bruit image par image).
5. **Données réelles non utilisées.** La seule passation avec les angles θ et φ (`2026-12-16_20h11_v2`) tourne à 7,5 images/s. Sa poursuite suit la trajectoire du banc (Lissajous et cercle), pas celle de la calibration : `estimer_retard` ne s'y applique pas tel quel. Je ne l'ai pas adapté, faute de temps et pour ménager la machine.

## 4. Limites connues et pistes

- Le facteur de distance `P_KF` est parfois loin de 0 (jusqu'à −1,07) sans mouvement d'avant en arrière. L'usage n'en souffre pas en simulation, où l'utilisateur ne change pas de distance. À surveiller au banc si la distance varie : remettre un léger avant-arrière dans le cercle (rayon qui varie) serait la suite naturelle.
- L'erreur annoncée repose sur 4 cibles : elle est bruitée, de l'ordre de ±0,2° en simulation.
- La dérive après la calibration (paupières, posture) n'est pas corrigée par ce protocole. Elle est seulement mieux annoncée, et en partie rattrapée par la réintégration des cibles de contrôle. C'est l'objet de la branche `v2.e`.

## 5. Passations réelles à faire (protocole de comparaison)

Même personne, même poste, même éclairage, distance mesurée au mètre ruban (ici 45 cm). Alterner les protocoles, pour que la fatigue ne favorise pas l'un d'eux. Au moins **deux passations complètes de chaque**, dans l'ordre riche, grille, riche, grille.

1. Préparer une configuration « grille » (dans `config/`, pour que les chemins relatifs restent justes ; ce fichier n'est pas à commiter) :
   ```bash
   cp config/config.yaml config/config_grille.yaml
   sed -i 's/^  calibration_protocole: riche/  calibration_protocole: grille/' config/config_grille.yaml
   ```
2. Passations (la calibration est faite par le banc, au début) :
   ```bash
   eyetracker-banc --v2 --distance-cm 45                              # protocole riche (config/config.yaml)
   eyetracker-banc config/config_grille.yaml --v2 --distance-cm 45    # ancien protocole
   ```
   À la fin de la calibration, si le message conseille de recommencer, **continuer quand même** (Espace) : on veut mesurer le protocole tel qu'il est, défauts compris. Noter seulement le message.
3. Comparer :
   ```bash
   eyetracker-banc --comparer resultats_banc/<riche_1> resultats_banc/<grille_1> resultats_banc/<riche_2> resultats_banc/<grille_2>
   ```
4. Relever, pour chaque passation :
   - **durée de la calibration** : `duree_calibration` dans `session.json`, aussi dans le rapport (« Durée de la calibration ») ;
   - **erreur annoncée** : ligne « erreur controle » (riche) ou « erreur validee » (grille) de `calibration` dans `session.json` ;
   - **exactitude en usage** : exactitude moyenne des fixations, rapport § fixation ;
   - **écart** entre les deux, en degrés ;
   - **erreur pendant la phase tête** du banc ;
   - **avertissement « la tête n'a pas assez bougé »** ;
   - **biais de contrôle** (`controle_calibration` dans `session.json`) ;
   - **retard de poursuite estimé** (« retard poursuite » dans le statut), à comparer au retard du banc en poursuite.
5. Hors ligne, `echantillons_calibration.npz` (types `fix`, `pour`, `head`, `val`, instants `t`, `retard`) permet de réajuster le modèle avec d'autres poids, sans nouvelle passation. Exemples :
   - poursuite seule ou sans poursuite ;
   - cibles de contrôle dans le modèle final ou non.

Critères de la branche (BUT_BRANCHE.md) à vérifier sur ces passations :
- durée < 60 s ;
- usage < 150 px (1,5°) ;
- écart annoncé/usage < 0,5° ;
- erreur pendant la phase tête réduite et régulière ;
- avertissement « tête » rare.
