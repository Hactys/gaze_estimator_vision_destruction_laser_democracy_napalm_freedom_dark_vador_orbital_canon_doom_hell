# Branche `v2.e-vertical-drift` : contrer la dérive verticale

Branche partie de `v2.b` le 17/12/2026. Ce fichier dit **ce qu'on cherche à obtenir**, pas comment :
la méthode est libre.

## Le problème

Après la calibration, le regard estimé par la v2 **glisse verticalement** pendant les 30 à 60
premières secondes, puis se stabilise loin de la cible. Le 16/12 à 10h42, le biais vertical au
centre passe de −32 px à −570 px en 30 s (environ 5,6°). Toutes les passations v2 des 14 et 16/12
dérivent, de 140 à plus de 1000 px/min. Conséquence : des omissions, surtout sur la rangée du bas,
que la recalibration au clic ne rattrape qu'après plusieurs clics réussis.

Ce qui est déjà acquis ou tenté (voir
[ameliorations_v2_2026-12-16.md](ameliorations_v2_2026-12-16.md) et `FONCTIONNEMENT.md`) :

- causes écartées : posture, distance, clignements, calibration ratée ;
- hypothèse principale, non démontrée : les paupières se relâchent après l'effort de la
  calibration ; autres hypothèses ouvertes : exposition automatique, lissage interne de MediaPipe ;
- déjà codé dans v2.1 et v2.b : vraie `bv`, `ap` comme covariable de φ, contrôle de dérive en fin de
  calibration, mise en place rapide de la recalibration au clic, filtre vertical séparé, centre
  d'iris par ellipse, réglages de caméra. Les passations du 16/12 au soir (`v2.b`) ne montrent pas
  encore d'amélioration nette (303 et 533 px d'exactitude).

## Le but

**Supprimer ou neutraliser la dérive verticale** pour que la précision en usage reste celle de la
fin de calibration, sur plusieurs minutes. On peut agir sur la cause (une fois identifiée), sur la
mesure, sur le modèle, sur la correction en cours d'usage, ou combiner ces moyens. Comprendre la
cause n'est pas exigé si la correction est mesurée et robuste, mais c'est préférable.

## Contraintes

- Ne pas demander d'effort supplémentaire à l'utilisateur pendant l'usage (pas de recalibration
  imposée toutes les minutes).
- Ne dégrader ni l'horizontale, ni la compensation des mouvements de tête, ni la latence (95 ms
  aujourd'hui).
- Aucune mauvaise case : corriger plus vite ne doit pas faire déclencher de mauvais boutons (il y
  en a eu 2 sur 20 dans deux passations du 16/12 au soir).
- Les essais doivent être vérifiables au banc. Il enregistre déjà `ap`, `fl`, `bv`, la luminosité,
  θ et φ, ainsi que la calibration, et `--simulation --derive-y` simule une dérive.
- Les conventions du projet s'appliquent : français, tests sans matériel, nouveaux réglages déclarés
  partout où le projet l'exige, `FONCTIONNEMENT.md` à jour.

## Critères de réussite

Sur au moins deux passations de plus de 2 minutes, sans recalibration manuelle :

| Critère | v2.b (16/12) | Objectif |
| --- | --- | --- |
| Dérive verticale (pente pendant les fixations) | 140 à > 1000 px/min | < 100 px/min |
| Exactitude moyenne | 290 à 533 px | < 150 px (1,5°) |
| Rapport d'erreur y / x | 1,7 à 2,5 | < 1,5 |
| Omissions | 2 à 8 sur 20 | ≤ 2 sur 20 |
| Mauvaises cases | 0 à 2 sur 20 | 0 sur 20 |

## À livrer

- La correction, derrière un réglage si elle change le comportement par défaut, avec ses tests.
- Un compte rendu dans `docs/` : ce qui a été essayé, ce qui a marché ou non, chiffres à l'appui,
  et la cause de la dérive si elle a été établie.

## État d'avancement (17/12/2026)

Analyse hors ligne et corrections : voir [derive_verticale_2026-12-17.md](derive_verticale_2026-12-17.md).

- Causes, sur la seule passation exploitable (16/12, 20h11) :
  - les entrées liées aux paupières (`fl`, terme `ap` appris sans plissement) dérivent quand l'ouverture des
    yeux change ;
  - une échelle du modèle trop grande (×2 à ×4) amplifie les déplacements de la tête.
- Codé :
  - ancrage de l'échelle sur la taille physique de l'écran (`avance.ancrage_echelle`, 0,2) ;
  - terme d'ouverture nul sans cibles à plisser ;
  - enregistrement de la position de la tête et des landmarks au banc ;
  - rejeu exact `eyetracker-banc --rejouer-modele`.
- Au rejeu de 20h11 :
  - dérive +254 → +76 px/min ;
  - mauvaises cases 2 → 0, omissions 2 → 1 ;
  - exactitude 303 → 349 px (plancher fixé par la calibration).
- Reste : les passations réelles du § 6 du compte rendu.
