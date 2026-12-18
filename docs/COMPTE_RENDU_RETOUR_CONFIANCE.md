# Compte rendu : retour de confiance du suivi (branche `retour-confiance`)

18 décembre 2026. Partie de `v2.b`. But : [BUT_BRANCHE.md](BUT_BRANCHE.md). Rien n'a été essayé avec une
vraie caméra (pas de caméra sur la machine de développement).

## Ce qui est fait

1. **Estimation en direct de l'incertitude** (`src/eyetracker/confiance.py`, classe `Confiance`) : bruit du
   regard brut, erreur de calibration, écarts au clic, pose de la tête, lumière, perte du visage. Détail et
   constantes dans `FONCTIONNEMENT.md`, section « Confiance du suivi ».
2. **Halo** autour du curseur, de la taille de l'incertitude, qui passe à la couleur d'alerte quand un clic
   au centre d'une case n'est plus garanti (rayon > 0,5 demi-case).
3. **Messages** dans l'en-tête : la qualité du tracker (inchangée), puis « Le regard s'est décalé »,
   puis « Précision faible ».
4. **Proposition de recentrage au regard** : après 8 s de confiance basse, un anneau « Recentrer : fixe ce
   point » apparaît dans la zone morte. Le fixer pendant `duree_clic` recentre le tracker. Aucun bouton n'est
   dans la zone morte : la proposition ne peut rien déclencher d'autre, et ne fait rien sans fixation.
5. **Réglages** : `avance.confiance_halo` (oui), `avance.confiance_recentrage` (oui),
   `avance.confiance_delai_recentrage` (8 s, de 2 à 120). Déclarés dans `config.py`, `editeur_modele.py`,
   `config/config.yaml` et `FONCTIONNEMENT.md`.
6. **Refactorisations** : `Qualite` (stabilisation de l'alerte) déménage de `utils.py` vers `confiance.py`
   (réexportée par `utils`) pour que `main.py` n'importe pas MediaPipe ; les deux trackers exposent
   `angles_max` ; `TrackerSouris` a `head_pose`, `erreur_calibration` et `angles_max` (mode `--souris` sans halo).

## Qualité de l'estimation sur les données réelles

Rejeu de 8 passations v2 (`resultats_banc/`, 9, 14 et 16/12), phase de fixation, images propres après 0,8 s
d'établissement, 3118 images, 120 cibles. L'erreur est la distance du regard filtré à la cible.

| Niveau | Corrélation |
| --- | --- |
| Entre passations (n = 8) | **0,72** |
| Entre cibles (n = 120) | **0,30** |
| Image par image (n = 3118) | 0,17 |

Erreur moyenne par quartile d'incertitude estimée (px, écran 3840 px de large) :

| Incertitude estimée | 39–180 | 180–299 | 299–532 | > 532 |
| --- | --- | --- | --- | --- |
| Erreur moyenne mesurée | 233 | 336 | 411 | 392 |

- L'estimation croît bien avec l'erreur jusqu'au troisième quartile, puis sature.
- Elle vaut en moyenne 466 px pour une erreur de 343 px : c'est environ la **médiane** de l'erreur (l'erreur
  lui est inférieure dans 53 % des images). Les constantes (`K_BRUIT` = 3) ont été choisies sur une grille
  (1,5 / 3 / 5) : 3 donne le meilleur compromis corrélation / échelle ; 5 couvre 70 % mais double le rayon.
- **Limite principale** : l'erreur de ces passations est surtout un **décalage** (dérive verticale), pas du
  bruit. La dispersion du regard ne le voit pas. Seuls les écarts au clic le voient, et ils ne sont pas
  enregistrés dans les passations du banc : on les a remplacés hors ligne par l'écart moyen de la cible
  précédente (corrélation par cible 0,34, couverture 71 %), ce qui reste une approximation optimiste.
- L'erreur de calibration annoncée ne prédit pas l'erreur d'usage (corrélation 0,03 sur 90 cibles) ; elle
  n'est gardée que comme plancher (poids 0,5). La pose et la lumière n'ont pas pu être validées (une seule
  passation avec `lum`, pas de cas sombre).
- Ces corrélations sont verrouillées par un test (`test_confiance.py`, seuils 0,15 et 0,4), ignoré si
  `resultats_banc/` est absent.

## Ce qui n'est pas validé

- Les seuils d'affichage (0,5 demi-case ; 3 % pour « le regard s'est décalé » ; 8 s) sont des choix, pas des
  mesures. L'écart naturel de visée au clic (moitié de la demi-case) est supposé.
- Le message « Le regard s'est décalé » dépend des clics réels : jamais vu en vrai.
- Le gain réel (moins d'omissions grâce au recentrage proposé) reste à mesurer.

## À essayer avec une vraie caméra

```bash
eyetracker --v2                      # puis C pour calibrer ; regarder le halo autour du curseur
eyetracker --v2 --souris             # vérifie qu'aucun halo n'apparaît sans caméra
```

1. **Halo** : fixer un coin de l'écran, puis le centre. Le cercle doit être petit et stable (< 0,5 demi-case,
   couleur d'accent). Couvrir un peu l'objectif, ou se pencher de côté : le cercle grossit, puis passe à la
   couleur d'alerte avec « Lumière faible » / « Tête trop tournée » / « Précision faible ».
2. **Dérive** : attendre 1 à 2 minutes après la calibration (la v2.b dérive) et cliquer plusieurs fois sur les
   cases du bas : « Le regard s'est décalé » doit apparaître et le halo grossir.
3. **Recentrage** : quand la confiance reste basse 8 s, un anneau apparaît au milieu de l'écran. Le fixer 2 s
   (`duree_clic`) : « Regard recentré », le halo doit rétrécir. Regarder ailleurs le remet à zéro.
4. **Réglages** (dans `config/config.yaml`, rechargés à chaud) : `confiance_halo: non` supprime tout ;
   `confiance_recentrage: non` ne garde que le halo et les messages ; `confiance_delai_recentrage: 3` pour
   tester vite.
5. **Banc** : `eyetracker-banc` n'enregistre pas encore l'incertitude estimée. Pour mesurer son effet sur les
   omissions, il faudrait ajouter ce champ au `mesures.csv` (non fait).

Rejeu hors ligne des passations : `PYTHONPATH=src:tests python -c "import test_confiance as T; print(len(T.rejouer(T.PASSATIONS[0])))"`.
