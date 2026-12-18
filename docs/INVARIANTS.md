# Invariants du projet : preuves, contre-exemples et usages

Ce document recense les propriétés que le code de la v2 et des branches suivantes (v2.a à v2.g,
`loupe-regard`, `retour-confiance`) doit toujours respecter. Pour chacune, il dit si elle est
**prouvée** (pour toutes les valeurs réelles), **vérifiée** (des centaines de cas tirés au hasard sur
le vrai code, sans contre-exemple) ou **fausse** (contre-exemple reproduit, et issue ouverte). La
dernière partie explique comment s'en servir dans le projet. La v1 n'est pas couverte.

Analyse du 18/12/2026. Les numéros d'issue renvoient à `docs/ISSUES.md` de la branche indiquée : #21 à #27 sur v2.b (communes
à toutes les branches v2), #28 sur v2.d, #29 et #30 sur v2.f.2, #21 (variante) et #31 sur loupe-regard.

## 1. Outils et lancement

Tout est dans `verification/` (dossier hors de `tests/` : la suite habituelle ne le lance pas, et il
demande deux dépendances de plus, l'extra `verif` : `pip install -e ".[verif]"`).

| Fichier | Contenu |
| --- | --- |
| `verification/preuves_z3.py` | 27 preuves formelles avec le solveur z3 (arithmétique réelle exacte) |
| `verification/test_coeur.py` | propriétés du cœur commun (main, utils, utils_v2, fixation, interface) |
| `verification/test_branches.py` | propriétés propres à v2.d, v2.e, v2.f.2, v2.g, loupe-regard, retour-confiance |
| `verification/conftest.py` | choisit le code vérifié (`src/` du dépôt, ou `EYETRACKER_SRC`) |

```bash
venv/bin/python verification/preuves_z3.py                    # « PROUVÉ » pour chaque invariant
venv/bin/python -m pytest -q -c /dev/null --rootdir verification verification

# vérifier une autre branche sans quitter la sienne
git worktree add ../projet_vision-worktrees/v2.f.2-fusion-v2-modele v2.f.2-fusion-v2-modele
EYETRACKER_SRC=../projet_vision-worktrees/v2.f.2-fusion-v2-modele/src \
    venv/bin/python -m pytest -q -c /dev/null --rootdir verification verification
```

Les tests d'une fonctionnalité absente de la branche vérifiée sont sautés (`skipped`). Au 18/12, tous
les tests réussissent sur chaque branche : master 20, v2.b 25, v2.d 28, v2.e 26, v2.f.2 28, v2.g 29,
loupe-regard 23, retour-confiance 26.

**Lire un résultat.**
- `test_inv_*` : un invariant. Hypothesis cherche un contre-exemple ; s'il en trouve un, il le réduit
  au cas le plus simple et l'affiche (« Falsifying example »).
- `test_cex_*` : un contre-exemple **confirmé**. Le test réussit tant que le bug existe. Quand il se
  met à échouer, le bug est corrigé : transformer le test en `test_inv_*` (affirmer la propriété),
  et fermer l'issue. Les mêmes bugs ont aussi un test `xfail(strict=True)` dans `tests/` de leur
  branche, selon la règle de `ISSUES.md`.
- Preuve z3 : z3 cherche des réels qui violent la propriété. `PROUVÉ` (unsat) veut dire qu'il
  n'en existe aucun. Une preuve porte sur la **formule** transcrite dans `preuves_z3.py` : si le
  code change, il faut changer la transcription.

## 2. Catalogue

### 2.1 Sélection (main.py, commun à toutes les branches)

| Invariant | Statut |
| --- | --- |
| `Selecteur` ne déclenche que la cible regardée à cet instant, déclenchable (durée non nulle), après au moins `duree` secondes | vérifié |
| Une case non répétable ne se redéclenche pas tant qu'on ne l'a pas quittée plus de `grace` | vérifié |
| « La grâce ne retarde pas le clic suivant » (docstring) | **faux** si `tolerance_sortie > duree_clic` : le clic arrive après max(durée, grâce). Issue #25 (v2.b) |
| `poids_recalibration` est dans [0, 1], vaut 1 jusqu'à 0,5 demi-case, 0 au-delà de 0,9, et décroît avec l'écart | prouvé |
| `ModeSafe` est actif si et seulement si le regard est hors zone depuis `delai` (aux images près) | vérifié |
| Avec `zone_safe >= 100`, un regard sur l'écran n'est jamais hors zone | prouvé |
| Un regard NaN compte comme hors zone (mode safe) | observé : comportement sûr, non documenté |
| `VerrouYeux` ne s'active qu'après `delai` secondes les deux yeux fermés | vérifié |
| `VerrouYeux` ne se lève qu'avec deux clins volontaires du même œil, l'autre restant ouvert | **faux** : rouvrir les yeux en décalé compte comme un clin, et un clin compte même si l'autre œil s'est fermé. Issue #24 (v2.b) |
| `Navigation` : pile jamais vide, `principal` en bas, menus existants, page valide, `boutons()` de taille fixe, même après rechargement | vérifié |

### 2.2 Chaîne du regard (utils.py, fixation.py, v2.g filtre_regard.py)

| Invariant | Statut |
| --- | --- |
| `SortieRegard` : une image de retard exactement, l'image qui précède un clignement n'est jamais sortie, chaque image sort au plus une fois | vérifié |
| One Euro : α ∈ (0, 1], la sortie reste dans l'enveloppe convexe des mesures depuis la dernière remise à zéro | prouvé (récurrence) et vérifié |
| v2.g filtre à saccades : même enveloppe convexe | vérifié |
| v2.g Kalman : la covariance reste semi-définie positive, la variance de position ne croît pas à la mise à jour | prouvé et vérifié |
| v2.g Kalman : la sortie reste dans l'enveloppe des mesures | **faux, par nature** : il extrapole la vitesse (une rampe vers le bord donne x > 1). Pas un bug, mais la sortie doit être bornée par l'appelant (`main` le fait) |
| v2.g : le changement de filtre se fait dans le thread du tracker | vérifié |
| `TamponClignement`, `Qualite` (état adopté seulement après `delai` s sans changement) | vérifié |
| `Fixation` : la position est dans la boîte des échantillons retenus, n'existe qu'après `duree_min`, la mémoire ne dépasse pas `fenetre_max` | vérifié |
| `Fixation` : « un pic isolé est ignoré » | **faux** pour deux pics consécutifs de sens opposés (paupière qui descend puis remonte) : la fixation repart sur une position fausse. Issue #27 (v2.b) |

### 2.3 Modèle 3D et calibration (utils_v2.py)

| Invariant | Statut |
| --- | --- |
| `umeyama` rend une vraie rotation (det = +1, même si les données viennent d'une réflexion) et une échelle >= 0 | vérifié ; preuve à la main : le signe ne retourne que la plus petite valeur singulière |
| Levenberg-Marquardt ne dégrade jamais le coût (un pas n'est accepté que s'il le baisse) | vérifié |
| `observe` : l'intersection rayon / globe est continue (au point tangent, (b − √0)/a = b/a) | preuve à la main |
| Rejet des aberrants : chaque cible fixe garde au moins un échantillon | vérifié ; preuve : sur chaque axe, au plus ⌈n/2⌉ − 1 points dépassent 5,19 MAD, donc au plus n − 1 points rejetés |
| `group_weights` : moyenne 1, chaque cible pèse autant (×3 pour une cible « tête ») | vérifié |
| `cases_a_plisser` : n cases distinctes dans la grille ; sur 4×4, lignes et colonnes toutes différentes | vérifié exhaustivement jusqu'à 6×6 |
| On ne plisse jamais les yeux sur la première cible (grille et riche) | vérifié (300 tirages × 17 valeurs) |
| Une calibration ratée finit par « Calibration échouée » | **faux** : si aucune image n'est observable, `fit` lève `IndexError`, que `_finish_calibration` n'attrape pas ; l'écran de calibration reste bloqué. Issue #23 (v2.b, et master) |
| `tracker.alive` reflète la vie du thread | **faux** : une exception dans `step` tue le thread sans mettre `alive` à False. Issue #22 (v2.b) |
| Règle de CLAUDE.md : la boucle principale ne modifie jamais l'état du tracker | **fausse** pour `recal_points` dans `appliquer_au_tracker` : un point de recalibration peut être perdu. Issue #26 (v2.b) |
| v2.e : sans cibles à plisser, le terme d'ouverture est exactement nul (colonne nulle, gradient nul) | preuve à la main |
| v2.e : `echelle_fenetre` donne des échelles cohérentes en pixels carrés | vérifié |

### 2.4 Calibration riche (v2.d)

| Invariant | Statut |
| --- | --- |
| La cible de poursuite reste dans [0,08 ; 0,92] × [0,10 ; 0,90] ; le cercle « nez » reste dans l'écran | prouvé |
| La poursuite démarre sans à-coup (position et vitesse continues à la fin de la rampe) | prouvé |
| Le retard estimé reste dans [0 ; 0,6 s] et retrouve le vrai retard à 0,05 s près | vérifié |
| Durée « moins de 60 s » | **faux** avec reprises : nominale 47,1 s, pire cas mesuré 77,3 s (chaque cible ratée une fois). Issue #28 (v2.d) |

### 2.5 Fusion v2 + modèle de regard (v2.f.2, regard/fusion.py)

| Invariant | Statut |
| --- | --- |
| Le poids de la v2 est dans (0, 1) ; le regard fusionné est entre les deux moyennes, par axe | prouvé et vérifié |
| \|biais appliqué\| ≤ \|biais\| ; un pas du biais lent bouge d'au plus L | prouvé |
| Nombre effectif d'images n ∈ [1, 1/(1−q)] ; la moyenne d'une source reste entre l'ancienne et la mesure | prouvé |
| Le gonflement de variance est >= 1 et ne décroît pas dans une fixation | prouvé et vérifié |
| Le biais lent survit aux remises à zéro du filtre | **faux** : chaque recalibration au clic installe un nouveau `ModeleFusion`, et `predire` recrée alors le filtre. Issue #29 (v2.f.2) |
| Plancher `SYS_MIN` des écarts-types | **faux** si les résidus sont NaN : `np.maximum` propage NaN, et la fusion ne rend plus de regard. Issue #30 (v2.f.2) |

### 2.6 Interface (interface.py, loupe-regard)

| Invariant | Statut |
| --- | --- |
| Tout point de l'écran a une zone ; un point d'une carte dessinée est dans cette case (ou la zone morte) | vérifié |
| Une configuration acceptée s'affiche | **faux** : `largeur_bandes: 1` (dans les bornes) donne une bande de largeur négative, et pygame plante. Issue #21 (v2.b, master ; sur loupe-regard la largeur est forcée à 1 px et la bande chevauche la carte) |
| Loupe : envoie [a, b] sur [a, b], bords et foyer fixes, strictement croissante | prouvé |
| Loupe : la case qui contient le foyer le contient encore après déformation | prouvé et vérifié |
| Loupe : grossit près du foyer, au plus g + 1 fois | prouvé |
| Loupe : les cartes déformées ne se chevauchent pas entre elles, ni avec une bande de plus de 1 px, tant que la ligne 0 dépasse de l'en-tête | vérifié |
| Loupe : une bande trop étroite pour la marge est forcée à 1 px et ne chevauche pas la carte voisine | **faux** (variante de #21). Issue #21 (loupe-regard) |
| Loupe : l'en-tête ne cache aucune case | **faux** : avec une loupe forte et le regard en bas, la ligne 0 est détectée sous l'en-tête et sa carte fait 1 px ; regarder l'en-tête vise un bouton invisible (1280×720, grille 4×3, loupe 5). Issue #31 (loupe-regard) |
| Loupe : les bandes restent utilisables | observé : avec une loupe forte (5) et le regard au bord opposé, une bande de 5 à 7 % peut descendre à 7–17 px (zone de détection) et 1 px (dessin). C'est le rétrécissement voulu, mais il rend la page suivante difficile à atteindre d'un coup d'œil |

### 2.7 Retour de confiance (retour-confiance, confiance.py)

| Invariant | Statut |
| --- | --- |
| Avec un visage, l'incertitude est >= `PLANCHER` sur chaque axe ; sans visage, elle vaut None | prouvé et vérifié |
| `ecart_au_dela` garde la direction et vaut max(0, \|e\| − tolérance) | prouvé |
| La fenêtre du regard brut ne garde que les `fenetre` dernières secondes | vérifié |

## 3. Tirer parti des invariants

### 3.1 Supprimer les gardes inutiles, garder les nécessaires

Un invariant prouvé dispense de vérifier la même chose ailleurs ; un invariant faux montre où une
garde manque.

- **Loupe.** La case sous le foyer ne change pas quand la grille se déforme : inutile de remettre le
  `Selecteur` à zéro à chaque déformation, le chrono du clic n'est pas cassé par la loupe. La stricte
  croissance garantit que `bisect` sur `xs` et `ys` reste valide sans re-trier.
- **One Euro et filtre à saccades.** La sortie reste dans l'enveloppe des mesures : si on borne le
  regard **brut** (ou si on rejette les mesures hors de l'écran), le regard filtré est borné aussi.
  Le **Kalman** n'a pas cette propriété : tout code qui le branche doit borner sa sortie.
- **Fusion.** Le regard fusionné est entre les deux sources : un regard fusionné hors de l'écran
  signale une source hors de l'écran, à chercher en amont. `poids()` est dans (0, 1) : on peut
  l'afficher tel quel dans le banc.
- **Calibration.** Chaque cible garde au moins un échantillon après le rejet des aberrants :
  `group_weights` ne divise jamais par zéro pour les cibles fixes, inutile de le protéger.
  Levenberg-Marquardt ne dégrade jamais le coût : les réajustements courts (3 itérations de la
  validation croisée, 15 de la recalibration au clic) sont sans risque, on peut même les raccourcir
  pour gagner du temps sur le Raspberry Pi.
- **Confiance.** L'incertitude n'est jamais nulle : le rayon du halo et les rapports d'incertitude
  ne divisent jamais par zéro.
- **Calibration riche.** Les cibles et le cercle « nez » sont dans l'écran par construction : pas
  besoin de les borner au dessin. La durée est bornée (77 s au pire) : une borne utile pour le délai
  de garde du banc et pour la barre de progression.

### 3.2 Des oracles pour le banc et le rejeu

Le banc de rejeu vidéo fait tourner un tracker sur des passations enregistrées. Les invariants
donnent des **oracles** qui n'ont pas besoin de vérité terrain : on peut les vérifier sur chaque
rejeu, pour chaque branche, et refuser un rejeu qui les viole.

- Chaque clic enregistré (`mesures.csv`) doit viser la cible regardée depuis au moins `duree_clic`,
  aux sorties de moins de `tolerance_sortie` près (invariant du `Selecteur`).
- Le regard filtré doit rester dans l'enveloppe du regard brut (One Euro, saccade) ; un écart dit
  qu'un filtre ou un recentrage a été mal branché.
- Avec la fusion, le regard doit rester entre `v2` et `modele` sur chaque image de
  `sources_regard`.
- `n` de la fusion et `gonflement` doivent respecter leurs bornes : une valeur hors bornes signale une
  horloge qui recule (horodatages de la vidéo).

### 3.3 Des assertions bon marché en mode test

Les invariants vérifiés sont peu coûteux à tester à chaque image (quelques comparaisons). On peut les
activer dans le banc et la simulation, et les couper en usage. Par exemple :

```python
VERIFIER = os.environ.get("EYETRACKER_VERIFIER") == "1"
...
if VERIFIER:
    assert 0.0 < float(w.min()) and float(w.max()) < 1.0, w   # poids de la fusion
```

Cibles à privilégier : `Selecteur.update` (cible déclenchée == cible regardée),
`FiltreFusion._estimer`, `Navigation` (page dans les bornes), `Disposition.deformer` (frontières
croissantes).

### 3.4 Faire respecter la règle des threads

La règle « seul le thread du tracker modifie son état » a été violée deux fois (le réglage des
filtres, corrigé dans v2.g, et `recal_points`, issue #26). Un test peut la faire respecter : un faux
tracker qui interdit toute affectation hors d'une commande de `_cmds`.

```python
class TrackerSurveille(SimpleNamespace):
    en_commande = False
    def __setattr__(self, nom, valeur):
        if nom != "en_commande" and not self.en_commande:
            raise AssertionError(f"la boucle principale modifie tracker.{nom}")
        super().__setattr__(nom, valeur)
```

On appelle `appliquer_au_tracker` dessus, puis on exécute les commandes avec
`en_commande = True`. Les attributs que la boucle principale peut écrire par conception
(`taille_ecran`, `annotate`, `calibration_file`…) sont à lister explicitement.

### 3.5 Choisir les bornes de la configuration

Plusieurs contre-exemples viennent de bornes de `config.BORNES` qui laissent passer des combinaisons
incohérentes : `largeur_bandes` trop petite par rapport à la marge (#21), `tolerance_sortie` plus
grande que `duree_clic` (#25). Quand on ajoute un réglage, on peut écrire tout de suite le test de
propriété « toute configuration dans les bornes s'affiche et se comporte comme documenté »
(hypothesis tire les valeurs dans `BORNES`), avant même la première passation.

### 3.6 Ajouter un invariant

1. Écrire la propriété en une phrase, telle que la docstring ou la doc la promet.
2. Si c'est une formule (pas d'état, pas de boucle) : la transcrire dans `preuves_z3.py` avec
   `prouver(nom, hypothèses, conclusion)`.
3. Sinon : un `test_inv_*` avec hypothesis sur le vrai code, dans `test_coeur.py` (commun) ou
   `test_branches.py` (avec `module("eyetracker.xxx")` pour sauter les branches qui ne l'ont pas).
4. Si hypothesis trouve un contre-exemple : le figer dans un `test_cex_*` déterministe, ouvrir une
   issue, et ajouter le test `xfail(strict=True)` dans `tests/` de la branche concernée.
