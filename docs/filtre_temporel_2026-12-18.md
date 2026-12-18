# Filtrage temporel du regard : compte rendu (branche `v2.g-filtre-temporel`, 18/12/2026)

But : un filtre qui lisse fort en fixation et suit vite sur une saccade (voir [BUT_BRANCHE.md](BUT_BRANCHE.md)).
Tout est mesuré **hors ligne**, en rejouant le filtre sur le regard brut (`rx`, `ry`) des passations de
`resultats_banc/`, puis en relançant l'analyse du banc (`banc/analyse.py`, dont le rejeu de `main.Selecteur`).

## 1. Ce qui a été fait

- `src/eyetracker/filtre_regard.py` : `OneEuroFilter` (déplacé, toujours exporté par `utils`), `FiltreSaccade`
  (One Euro + saut sur détection de saccade) et `FiltreKalman` (position-vitesse à deux régimes).
- Réglage `avance.filtre_regard` : `oneeuro` (défaut), `saccade` ou `kalman`. Changement à chaud par
  `SortieRegard.regler_filtre`. Déclaré dans `config.py`, `editeur_modele.py`, `config/config.yaml`, les exemples et
  `FONCTIONNEMENT.md`.
- `src/eyetracker/banc/filtres.py` : rejeu hors ligne et tableau comparatif
  (`python -m eyetracker.banc.filtres <dossiers> --filtres oneeuro saccade kalman`). Le rejeu One Euro reproduit
  le regard enregistré à 10⁻⁶ près sur la passation v1 du 09/12 (13h07) et exactement sur 20h11. Sur 10h42 (v2),
  l'écart médian est de 0,2 % de la largeur (réglage ou recentrage non enregistré).
- `tests/test_filtre_regard.py` : 24 tests.

## 2. Constat principal : la marge du filtre est faible

Sur les passations réelles, le One Euro (β = 3) ajoute **peu de retard** : 26 à 42 ms de plus que le brut
au passage à 50 % sur un saut de cible (médiane de `retard_filtre`). Le temps de montée de 0,46 s du 10h42 est
**celui du regard brut** (0,456 s), pas celui du filtre : le regard estimé monte en rampe sur 0,5 à 0,8 s
(`t10` 0,25 s, `t90` 0,70 s), il n'y a pas de marche à détecter. Un détecteur de saccade ne peut donc
pas faire gagner la différence.

Le bruit est surtout **lent**. Sur le 10h42, pendant les fenêtres de fixation (1,2 s après exclusion) :

| écart-type (px) | x | y |
| --- | --- | --- |
| regard brut | 51 | 96 |
| regard filtré (One Euro) | 46 | 92 |
| brut lissé sur 1 s centré (non causal, borne basse) | 25 | 41 |
| brut moins ce lissage (bruit rapide) | 35 | 68 |

Un filtre causal qui doit rester réactif ne peut pas approcher la borne non causale : le bruit à moins de
0,5 Hz passe, et on ne peut pas le distinguer d'un début de poursuite. Les 36 / 88 px du 10h42 sont donc
proches de ce qu'un filtre temporel permet. Le gain doit venir d'ailleurs : médiane de fixation
(`fixation.py`, déjà dans `main.Visee`), modèle, mesure.

## 3. Filtres essayés

1. **One Euro + saut** (`saccade`). Si les 2 dernières mesures brutes s'écartent de plus de `seuil` du regard
   filtré, dans le même sens, le filtre saute sur leur moyenne et se relâche 0,15 s ; coupure de fixation plus basse.
   Avec β = 3, le One Euro suit déjà à moins de 0,03 de la mesure pendant une rampe : au seuil de 0,08
   **le saut ne se déclenche jamais** (résultats identiques au One Euro). À 0,02 (2 images), il se déclenche
   sur le bruit (s2s +15 à +19 %). Entre les deux : ±5 % sur tout, sans gain net.
   La première version avait un seuil en écarts-types du bruit estimé sur les résidus ; elle ne se déclenchait pas,
   car le bruit estimé enflait avec l'écart (boucle de rétroaction).
2. **Kalman à deux régimes** (`kalman`). Position-vitesse par axe, bruit de mesure estimé par la médiane des écarts
   d'image à image, passage au régime « mouvement » sur une innovation > 3 σ pendant 2 images. Il enlève du
   retard en poursuite et en montée, mais **laisse passer plus de bruit** : le bruit lent déclenche le régime
   « mouvement » en fixation. Réglage de `q_fixation` entre 0,01 et 0,1 : même bruit (le régime mouvement domine).

## 4. Tableau comparatif (7 passations réelles, v1 et v2, moyenne par passation)

Passations : 09/12 13h07 et 13h11 (v1), 13h14 et 13h18 (v2), 14/12 18h24 et 18h42 (v2), 16/12 10h42 (v2).
Les passations 14/12 18h37 (fragment), 16/12 20h11 et 20h23 (images à 7 Hz, trous de plus de 0,1 s : le filtre
repart de zéro à chaque trou) sont exclues des moyennes : leurs résultats sont identiques pour tous les filtres.

| Filtre | sd x (px) | sd y (px) | s2s (px) | montée (s) | retard saut (s) | retard poursuite (s) |
| --- | --- | --- | --- | --- | --- | --- |
| One Euro (défaut) | 31,1 | 40,9 | 12,4 | 0,296 | 0,034 | 0,294 |
| `saccade` défaut (seuil 0,08) | 31,1 | 40,9 | 12,4 | 0,296 | 0,034 | 0,294 |
| `saccade` min_cutoff 0,2, seuil 0,03, 3 images | 30,3 | 40,3 | 11,7 | 0,293 | 0,038 | 0,302 |
| `kalman` défaut | 36,3 | 48,4 | 18,7 | 0,227 | 0,044 | 0,240 |

Sur le 10h42 (la passation de référence du but) : One Euro 46 / 92 px, montée 0,49 s, retard saut 0,039 s,
retard poursuite 0,325 s ; `kalman` 52 / 103 px, montée 0,47 s, retard saut 0,022 s, poursuite 0,270 s.
(Ces sd viennent de `sd_xy` des essais, un peu plus hautes que les 36 / 88 px cités dans le but, calculés
autrement.)

Clics (rejeu de `Selecteur`, 7 passations, moyenne réussis / erreurs / aucun) : One Euro 10,6 / 1,1 / 2,6 ;
`saccade` identique ; `kalman` 10,4 / 1,3 / 2,3. Le Kalman ajoute **une mauvaise case** sur 09/12 13h07
(erreurs 4 → 5, aucun 1 → 0) et en retire un « aucun » sur 14/12 18h42 (4 → 3) ; une réussite de moins sur
16/12 10h42 (12 → 11).

## 5. Verdict

| Critère du but | Résultat |
| --- | --- |
| Écart-type en fixation −30 % | **Non atteint** : −3 % au mieux (`saccade`), +17 % pour `kalman` |
| Montée sur un saut ≤ brut + 50 ms | **Déjà vrai** avec le One Euro (+38 ms de retard) ; `kalman` −23 % de montée |
| Retard total ≤ 95 ms | `kalman` : poursuite −18 %, retard saut +10 ms (moyenne) |
| Clics réussis ≥, mauvaises cases ≤ | `kalman` : une mauvaise case de plus sur 7 passations ; `saccade` : identique |

**Filtre retenu : le One Euro reste le défaut.** Aucun filtre ne gagne sur tous les critères. `kalman` est le
seul candidat intéressant (montée −23 %, poursuite −18 %) mais coûte +17 % de bruit et une mauvaise case. `saccade`
est équivalent au One Euro. Les deux restent disponibles par `avance.filtre_regard` pour un essai en réel.

## 6. Passations réelles à faire

Le rejeu hors ligne suppose que le filtre n'influence pas l'utilisateur ; en direct, un curseur plus vif change son
comportement. À faire, 2 passations v2 de plus de 2 minutes par filtre, même éclairage, même posture, sans
recalibration manuelle (le banc enregistre `filtre_regard` dans la session) :

```bash
# One Euro (référence)
eyetracker-banc --v2
# Kalman : copie de la configuration avec avance.filtre_regard: kalman
sed 's/filtre_regard: oneeuro/filtre_regard: kalman/' config/config.yaml > config/config_kalman.yaml
eyetracker-banc --v2 config/config_kalman.yaml
# comparer les deux passations obtenues (chiffres côte à côte)
eyetracker-banc --comparer resultats_banc/<passation_oneeuro> resultats_banc/<passation_kalman>
# rejeu hors ligne des deux filtres sur le brut de chaque passation
python -m eyetracker.banc.filtres resultats_banc/<passation_oneeuro> resultats_banc/<passation_kalman> --filtres oneeuro kalman
```

À regarder : mauvaises cases (doit rester 0), `sd` en fixation, temps de montée et retard de poursuite
réels, ressenti du curseur (le Kalman peut sembler plus nerveux au repos).

Le banc enregistre `filtre_regard` dans `session["filtres"]` et l'affiche dans le rapport. Le tracker simulé (`--simulation`) garde son One Euro : il ne sert pas à comparer les filtres.
Supprimer `config/config_kalman.yaml` après l'essai.
