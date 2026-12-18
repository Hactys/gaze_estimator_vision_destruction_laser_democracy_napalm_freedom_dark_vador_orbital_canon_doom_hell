# ISSUES

Bugs connus du projet, tenus comme l'onglet *Issues* de GitHub : un numéro par bug, un état
(ouvert / fermé), des étiquettes, et pour chacun la reproduction, le comportement attendu et le
test qui le démontre.

Relevés le 13 décembre 2026 lors d'un audit des tests (suite : 1226 tests verts, 19 xfail).

## Comment ça marche

- **Chaque bug ouvert a un test marqué `@pytest.mark.xfail(strict=True, reason="bug: ...")`.**
  `strict=True` veut dire que le jour où le bug est corrigé, le test passe et pytest le signale
  comme une erreur (`XPASS(strict)`) : on retire alors le marqueur `xfail`, et on ferme l'issue ici.
- **Fermer une issue** : cocher la case dans l'index, passer l'état à « Fermé » et noter le
  commit qui la corrige.
- **Ouvrir une issue** : prendre le numéro suivant, écrire si possible d'abord un test `xfail`
  qui la reproduit.
- **Lister les bugs encore ouverts** : `venv/bin/python -m pytest -q -rx` (ligne `XFAIL` par bug).

Étiquettes : `plantage` (exception non rattrapée), `résultat faux`, `validation` (la config
accepte une valeur qu'elle devrait refuser, ou l'inverse), `message` (erreur peu lisible),
`à discuter` (comportement peut-être voulu). Priorité : **haute** = l'application ou un outil
plante, **moyenne** = résultat faux ou erreur qui n'apparaît qu'à l'usage, **basse** = cosmétique.

## Index

| # | État | Priorité | Module | Titre |
|---|---|---|---|---|
| [1](#1) | [x] fermé | haute | tracker | Une calibration sauvegardée incomplète fait planter l'application au lancement |
| [2](#2) | [x] fermé | haute | éditeur | Fermer l'éditeur dès son ouverture le fait planter |
| [3](#3) | [x] fermé | haute | banc | L'analyse plante avec une seule fixation exploitable |
| [4](#4) | [x] fermé | haute | config | Un nom de menu numérique fait planter la validation |
| [5](#5) | [x] fermé | haute | actions | `parler` plante si `voix.piper` est vide |
| [6](#6) | [x] fermé | moyenne | éditeur | Un petit nombre décimal enregistré par l'éditeur rend le fichier invalide |
| [7](#7) | [x] fermé | moyenne | actions | Le port d'une adresse HTTP n'est pas vérifié |
| [8](#8) | [x] fermé | moyenne | banc | Une perte du regard en fin de phase compte la pause qui suit |
| [9](#9) | [x] fermé | moyenne | banc | Le rapport affiche « IC95 nan–nan » avec moins de 3 fixations |
| [10](#10) | [x] fermé | moyenne | actions | `can_envoyer 123 1 2` envoie un seul octet 0x12 |
| [11](#11) | [x] fermé | moyenne | config | Les réglages entiers acceptent un nombre décimal |
| [12](#12) | [ ] ouvert | basse | actions | `http_post` refuse un corps vide |
| [13](#13) | [ ] ouvert | basse | actions | Message d'erreur GPIO vide quand l'exception n'a pas de message |
| [14](#14) | [ ] ouvert | basse | config | Une faute de frappe sur `menus:` ne suggère pas « menus » |
| [15](#15) | [ ] ouvert | basse | éditeur | En TOML, l'ordre des menus change à la relecture |
| [16](#16) | [ ] ouvert | à discuter | actions | Après une exception inattendue, l'exécuteur continue la séquence |
| [17](#17) | [ ] ouvert | à discuter | tracker | Les valeurs d'une calibration relue ne sont pas vérifiées |
| [18](#18) | [ ] ouvert | à discuter | tracker | Après rejet des aberrants, les cibles ne comptent plus toutes autant |
| [19](#19) | [ ] ouvert | à discuter | banc | La fréquence des clignements est sous-estimée |
| [20](#20) | [ ] ouvert | basse | banc | « Perte de données : nan % » quand il n'y a aucune mesure |
| [21](#21) | [ ] ouvert | haute | interface | Des bandes latérales très étroites font planter l'affichage |
| [22](#22) | [ ] ouvert | moyenne | tracker | Le thread du tracker meurt sans mettre `alive` à False |
| [23](#23) | [ ] ouvert | moyenne | tracker | Une calibration sans aucune observation bloque l'écran de calibration |
| [24](#24) | [ ] ouvert | moyenne | main | Verrou des yeux : un seul clin d'œil volontaire suffit à le lever |
| [25](#25) | [ ] ouvert | basse | main | La tolérance de sortie retarde le clic suivant |
| [26](#26) | [ ] ouvert | à discuter | main | Le rechargement à chaud modifie le tracker depuis la boucle principale |
| [27](#27) | [ ] ouvert | basse | fixation | Deux pics opposés font repartir la fixation |

Les issues 1 à 16 et 21 à 27 ont un test `xfail` ; les issues 17 à 20 sont des observations sans test.
Les issues 21 à 27 viennent de la vérification des invariants (`docs/INVARIANTS.md` sur master) ;
elles touchent toutes les branches v2.

---

## <a id="1"></a>#1 — Une calibration sauvegardée incomplète fait planter l'application au lancement

**État** : fermé · **Priorité** : haute · **Étiquettes** : `plantage`
**Où** : [utils.py:381](../src/eyetracker/utils.py#L381) (`GazeModel.depuis_parametres`),
[utils_v2.py:884](../src/eyetracker/utils_v2.py#L884), rattrapage dans
[main.py:239](../src/eyetracker/main.py#L239)

Au lancement, `main.charger_calibration` relit `calibration/*.npz` et n'attrape que `ValueError`
(dont `ErreurCalibration` hérite). Si le fichier a un en-tête valide mais qu'il lui manque un des
tableaux du modèle (`mu`, `sd`, `ym`, `w` en v1 ; `pts`, `eyes`, `params`, `f_ratio` en v2),
`d["sd"]` lève `KeyError`, qui n'est pas rattrapée.

**Reproduire** : sauvegarder une calibration, la réécrire avec `np.savez` sans le tableau `sd`
(ou `pts` en v2), relancer `eyetracker`.

**Attendu** : la calibration est ignorée avec un message, comme pour un fichier d'une autre
version. **Obtenu** : l'application plante avant d'afficher quoi que ce soit.

**Piste** : vérifier la présence des clés avant de lire leur forme, et lever `ErreurCalibration`.

**Tests** : `tests/test_calibration_sauvegarde.py::test_v1_fichier_sans_tableau_du_modele`,
`::test_v2_fichier_sans_tableau_du_modele`

---

## <a id="2"></a>#2 — Fermer l'éditeur dès son ouverture le fait planter

**État** : fermé · **Priorité** : haute · **Étiquettes** : `plantage`
**Où** : [editeur.py:687](../src/eyetracker/editeur.py#L687) (`si_modifie`), attribut créé à
[editeur.py:723](../src/eyetracker/editeur.py#L723)

`si_modifie` lit `self.modifie`, qui n'est créé qu'après le traitement des évènements de la
première image de la boucle `executer`. Un évènement de fermeture traité pendant cette première
image tombe sur un attribut qui n'existe pas encore.

**Reproduire** : lancer `eyetracker-editeur` et fermer la fenêtre (ou Ctrl+Q / Ctrl+O / Ctrl+N)
tout de suite.

**Attendu** : l'éditeur se ferme. **Obtenu** : `AttributeError: ... 'modifie'`.

**Piste** : initialiser `self.modifie = False` dans `__init__`.

**Test** : `tests/test_editeur_app.py::test_fermer_la_fenetre_des_la_premiere_image`

---

## <a id="3"></a>#3 — L'analyse du banc plante avec une seule fixation exploitable

**État** : fermé · **Priorité** : haute · **Étiquettes** : `plantage`
**Où** : [banc/analyse.py:376](../src/eyetracker/banc/analyse.py#L376)

Pour la décomposition de l'erreur (validation croisée « un essai laissé de côté »), les indices
des autres essais sont construits par `np.array([j for j in range(n) if j != i])`. Avec `n = 1`,
la liste est vide et `np.array([])` est un tableau de **flottants**, qui ne peut pas servir
d'index : `IndexError`.

**Reproduire** : analyser une passation interrompue après la première cible de fixation
(`eyetracker-banc --analyser <dossier>`).

**Attendu** : analyse et rapport produits, la décomposition marquée « non mesurée ».
**Obtenu** : l'analyse plante, donc pas de rapport.

**Piste** : `np.array([...], dtype=int)`, ou sauter la décomposition quand `n < 2`.

**Test** : `tests/test_banc_analyse.py::test_une_seule_fixation_exploitable`

---

## <a id="4"></a>#4 — Un nom de menu numérique fait planter la validation de la config

**État** : fermé · **Priorité** : haute · **Étiquettes** : `plantage`, `validation`
**Où** : [config.py:218](../src/eyetracker/config.py#L218), utilisé par `_verifier_ouvrir`
([actions.py:181](../src/eyetracker/actions.py#L181))

Les noms de menus sont gardés tels que YAML les donne. Une clé `2:` est un entier ; quand une
action `ouvrir` cherche un menu proche avec `difflib.get_close_matches`, la comparaison
d'un `int` avec une chaîne lève `TypeError`.

**Reproduire** :

```yaml
menus:
  principal:
    - texte: Page 2
      action: ouvrir "page"
  2:
    - texte: A
      action: touches a
```

**Attendu** : soit le nom est converti en texte (`"2"`), soit une `ErreurConfig` lisible.
**Obtenu** : `TypeError` au chargement.

**Piste** : `str(nom)` pour chaque clé de `menus` dans `_verifier_menus`.

**Test** : `tests/test_config_validation.py::test_nom_de_menu_numerique`

---

## <a id="5"></a>#5 — `parler` plante si `voix.piper` est vide

**État** : fermé · **Priorité** : haute · **Étiquettes** : `plantage`, `validation`, `message`
**Où** : [actions.py:681](../src/eyetracker/actions.py#L681)

La config accepte `voix.piper: ""`. Au premier `parler`, `shlex.split("")[0]` lève `IndexError`.
L'exécuteur l'attrape, mais l'utilisateur ne voit que « Erreur : parler », sans savoir pourquoi.

**Reproduire** : `voix: {piper: ""}` dans la config, cliquer sur un bouton `parler "Bonjour"`.

**Attendu** : la config refuse la valeur vide, ou `parler` affiche « commande piper vide ».

**Test** : `tests/test_actions_services.py::test_parler_commande_piper_vide`

---

## <a id="6"></a>#6 — Un petit nombre décimal enregistré par l'éditeur rend le fichier invalide

**État** : fermé · **Priorité** : moyenne · **Étiquettes** : `résultat faux`
**Où** : [editeur_modele.py:359](../src/eyetracker/editeur_modele.py#L359) (`yaml_valeur`)

Les flottants sont écrits avec `repr()`. `0.00001` devient `1e-05`, que PyYAML (YAML 1.1) relit
comme une **chaîne** : l'application refuse alors le fichier (« attendu un nombre »), alors que
l'éditeur l'avait affiché valide. TOML et JSON ne sont pas touchés.

**Reproduire** : dans l'éditeur, mettre un réglage décimal à `0.00001`, enregistrer en YAML,
lancer `eyetracker`.

**Piste** : écrire les flottants sans exposant (`format(v, "f")` épuré des zéros), ou toujours
avec un point dans la mantisse (`1.0e-05`, que PyYAML relit comme un nombre).

**Test** : `tests/test_editeur_modele.py::test_petit_flottant_relu_comme_un_nombre`

---

## <a id="7"></a>#7 — Le port d'une adresse HTTP n'est pas vérifié

**État** : fermé · **Priorité** : moyenne · **Étiquettes** : `validation`
**Où** : [actions.py:381](../src/eyetracker/actions.py#L381) (`_verifier_http`)

La vérification au chargement regarde le nom d'hôte mais jamais `urlsplit(...).port`.
`http_get 192.168.1.20:abc/on` ou `http_get 192.168.1.20:99999/on` sont acceptés, puis
échouent à chaque clic.

**Attendu** : erreur de config au chargement, comme pour une adresse invalide.

**Piste** : lire `parts.port` dans un `try` (il lève `ValueError` si le port est invalide).

**Test** : `tests/test_actions.py::test_analyser_http_port_invalide`

---

## <a id="8"></a>#8 — Banc : une perte du regard en fin de phase compte la pause qui suit

**État** : fermé · **Priorité** : moyenne · **Étiquettes** : `résultat faux`
**Où** : [banc/analyse.py:865](../src/eyetracker/banc/analyse.py#L865) (`analyser_signal`)

Le calcul des « trous » ne regarde pas la phase. Un trou commencé à la fin d'une phase ne se
termine qu'à la première image valide de la phase suivante : il englobe la pause entre les deux,
qui n'est pas enregistrée et dure aussi longtemps que l'utilisateur le veut. « Plus longue
interruption » (`trou_max`) peut alors valoir plusieurs dizaines de secondes.
`detecter_clignements` fait déjà la vérification de phase.

**Piste** : couper le trou en cours à chaque changement de phase.

**Test** : `tests/test_banc_analyse.py::test_signal_trou_ne_traverse_pas_les_pauses`

---

## <a id="9"></a>#9 — Banc : le rapport affiche « IC95 nan–nan » avec moins de 3 fixations

**État** : fermé · **Priorité** : moyenne · **Étiquettes** : `message`
**Où** : [banc/analyse.py:955](../src/eyetracker/banc/analyse.py#L955),
[banc/rapport.py:383](../src/eyetracker/banc/rapport.py#L383)

Avec moins de 3 fixations exploitables, l'intervalle bootstrap vaut `(nan, nan)` et il est
formaté tel quel. `tests/test_banc.py` interdit pourtant « nan » dans le rapport pour les autres
valeurs.

**Piste** : n'afficher l'IC95 que si ses bornes sont finies.

**Test** : `tests/test_banc_rapport.py::test_rapport_deux_fixations_sans_nan`

---

## <a id="10"></a>#10 — `can_envoyer 123 1 2` envoie un seul octet 0x12

**État** : fermé · **Priorité** : moyenne · **Étiquettes** : `résultat faux`, `à discuter`
**Où** : [actions.py:531](../src/eyetracker/actions.py#L531) (`_can_donnees`)

Les arguments sont collés avant d'être découpés en octets : `["1", "2"]` devient `"12"`, donc
l'octet `0x12` au lieu de `01 02`. Si la syntaxe voulue est « toujours 2 chiffres par octet »,
il faudrait au moins refuser un argument d'un seul chiffre au lieu de le recoller au suivant.

**Test** : `tests/test_actions.py::test_can_donnees_octets_d_un_chiffre`

---

## <a id="11"></a>#11 — Les réglages entiers acceptent un nombre décimal

**État** : fermé · **Priorité** : moyenne · **Étiquettes** : `validation`
**Où** : [config.py:177](../src/eyetracker/config.py#L177)

La validation accepte tout `int` ou `float` quand la valeur par défaut est un nombre.
`avance.camera: 1.5` est donc accepté, alors que l'éditeur le déclare entier (`ENTIERS` dans
`editeur_modele.py`) et que `main.py` le passe tel quel à la caméra.

**Piste** : refuser un décimal non entier quand la valeur par défaut est un `int`.

**Test** : `tests/test_config_validation.py::test_camera_doit_etre_un_entier`

---

## <a id="12"></a>#12 — `http_post` refuse un corps vide

**État** : ouvert · **Priorité** : basse · **Étiquettes** : `validation`
**Où** : [actions.py:365](../src/eyetracker/actions.py#L365) (`_corps`)

`args[0].lstrip()[:1] in "{["` est vrai pour une chaîne vide (la chaîne vide est « dans » toute
chaîne). `http_post url ""` est donc pris pour du JSON et rejeté (« contenu JSON invalide »).

**Piste** : `args[0].lstrip()[:1] in ("{", "[")`.

**Test** : `tests/test_actions.py::test_corps_texte_vide_n_est_pas_du_json`

---

## <a id="13"></a>#13 — Message d'erreur GPIO vide quand l'exception n'a pas de message

**État** : ouvert · **Priorité** : basse · **Étiquettes** : `message`
**Où** : [actions.py:280](../src/eyetracker/actions.py#L280)

`e or type(e).__name__` : une exception est toujours « vraie », donc le nom de la classe n'est
jamais utilisé. On affiche « GPIO17 indisponible () ».

**Piste** : `str(e) or type(e).__name__`.

**Test** : `tests/test_actions_peripheriques.py::test_gpio_erreur_sans_message_affiche_le_type`

---

## <a id="14"></a>#14 — Une faute de frappe sur `menus:` ne suggère pas « menus »

**État** : ouvert · **Priorité** : basse · **Étiquettes** : `message`
**Où** : [config.py:367](../src/eyetracker/config.py#L367)

La section `menus` est retirée avant la vérification des clés inconnues, donc elle ne fait pas
partie des suggestions : `menu:` donne « réglage inconnu » sans proposer « menus ».

**Test** : `tests/test_config_validation.py::test_faute_de_frappe_sur_menus_suggere_menus`

---

## <a id="15"></a>#15 — En TOML, l'ordre des menus change à la relecture

**État** : ouvert · **Priorité** : basse · **Étiquettes** : `résultat faux`
**Où** : [editeur_modele.py:472](../src/eyetracker/editeur_modele.py#L472) (`vers_toml`)

Les menus vides sont écrits d'abord (`X = []` sous `[menus]`), avant les tables des autres
menus. À la relecture, l'ordre des menus a changé (« principal » peut ne plus être en tête).

**Test** : `tests/test_editeur_modele.py::test_ordre_des_menus_conserve_en_toml`

---

## <a id="16"></a>#16 — Après une exception inattendue, l'exécuteur continue la séquence

**État** : ouvert · **Priorité** : à discuter · **Étiquettes** : `à discuter`
**Où** : [actions.py:100](../src/eyetracker/actions.py#L100) (`Executeur._boucle`)

Une `ErreurAction` interrompt la séquence (« on n'enchaîne pas la suite de la séquence après un
échec »), mais une autre exception est seulement affichée, puis la suite de la séquence est
exécutée. À trancher : ajouter `break` pour les deux cas, ou documenter la différence.

**Test** : `tests/test_actions_execution.py::test_executeur_exception_inattendue_interrompt_la_sequence`

---

## <a id="17"></a>#17 — Les valeurs d'une calibration relue ne sont pas vérifiées

**État** : ouvert · **Priorité** : à discuter · **Étiquettes** : `à discuter`
**Où** : [utils.py:381](../src/eyetracker/utils.py#L381), [utils_v2.py:884](../src/eyetracker/utils_v2.py#L884)

Au chargement, seules les formes des tableaux sont contrôlées. Un fichier corrompu avec des
valeurs non finies, ou `sd = 0`, donnerait un regard infini ou NaN. À traiter avec #1 :
`np.isfinite(...).all()` et `sd > 0`. Pas de test.

---

## <a id="18"></a>#18 — Après rejet des aberrants, les cibles ne comptent plus toutes autant

**État** : ouvert · **Priorité** : à discuter · **Étiquettes** : `à discuter`
**Où** : [utils.py:526](../src/eyetracker/utils.py#L526)

Après le rejet des aberrants sur les résidus, les poids `wts[keep]` ne sont pas recalculés : une
cible qui a perdu des échantillons pèse moins que les autres, ce qui contredit « chaque cible
compte autant ». Effet faible. Pas de test.

---

## <a id="19"></a>#19 — Banc : la fréquence des clignements est sous-estimée

**État** : ouvert · **Priorité** : à discuter · **Étiquettes** : `résultat faux`
**Où** : [banc/analyse.py:878](../src/eyetracker/banc/analyse.py#L878)

`par_minute` divise par la durée **maximale** prévue des essais de sélection, et non par leur
durée réelle. Pas de test.

---

## <a id="20"></a>#20 — Banc : « Perte de données : nan % » quand il n'y a aucune mesure

**État** : ouvert · **Priorité** : basse · **Étiquettes** : `message`
**Où** : [banc/analyse.py:998](../src/eyetracker/banc/analyse.py#L998)

Sans aucune mesure, le critère est bien classé « non mesuré », mais sa valeur s'affiche « nan % ».
Même correction que #9. Pas de test.

---

## <a id="21"></a>#21 — Des bandes latérales très étroites font planter l'affichage

**État** : ouvert · **Priorité** : haute · **Étiquettes** : `plantage`, `validation`
**Où** : [interface.py:73](../src/eyetracker/interface.py#L73) (`Disposition.__init__`),
[interface.py:200](../src/eyetracker/interface.py#L200) (`Rendu._sprite_bande`),
[config.py:98](../src/eyetracker/config.py#L98) (bornes)

La validation accepte `ecran.largeur_bandes` de 0 à 30 %. Mais la bande dessinée fait
`bande - marge - marge // 2` pixels : avec 1 %, cette largeur est négative dès que la marge
(1,2 % du petit côté) dépasse la bande, par exemple en 1280×1024 ou en 800×600.
`pygame.Surface` lève alors « Invalid resolution for Surface » et l'application plante à
l'affichage. La branche loupe-regard force la largeur à 1 px : elle ne plante plus, mais la bande
chevauche alors la carte voisine.

**Reproduire** : `ecran: {largeur_bandes: 1}` dans la config, fenêtre de 1280×1024, lancer
`eyetracker --souris`.

**Attendu** : la configuration est refusée avec un message, ou la bande est simplement absente.
**Obtenu** : `pygame.error` au premier affichage.

**Piste** : refuser à la validation une bande plus étroite que deux marges, ou ne pas créer de bande
(pas de défilement) quand elle n'a pas la place.

**Test** : `tests/test_bugs_invariants.py::test_bandes_tres_etroites_ne_plantent_pas`

---

## <a id="22"></a>#22 — Le thread du tracker meurt sans mettre `alive` à False

**État** : ouvert · **Priorité** : moyenne · **Étiquettes** : `plantage`
**Où** : [utils_v2.py:849](../src/eyetracker/utils_v2.py#L849) (`GazeTracker._run`)

`_run` ne passe `alive` à False que si `step()` renvoie False (caméra perdue). Une exception
imprévue dans `step()` (MediaPipe, OpenCV, ajustement, voir #23) termine le thread, mais `alive`
reste vrai. `main.py` boucle sur `while tracker.alive` : l'application continue, sans regard, sans
message, et l'écran reste figé sur son dernier état.

**Reproduire** : remplacer `step` par une fonction qui lève une exception, lancer `_run`.

**Attendu** : `alive` passe à False et la boucle principale s'arrête avec un message.
**Obtenu** : `alive` reste vrai.

**Piste** : `try/finally` dans `_run` qui met `alive` à False et affiche l'exception.

**Test** : `tests/test_bugs_invariants.py::test_thread_mort_met_alive_a_false`

---

## <a id="23"></a>#23 — Une calibration sans aucune observation bloque l'écran de calibration

**État** : ouvert · **Priorité** : moyenne · **Étiquettes** : `plantage`
**Où** : [utils_v2.py:637](../src/eyetracker/utils_v2.py#L637) (`Calibration3D.fit`),
[utils_v2.py:1030](../src/eyetracker/utils_v2.py#L1030) (`GazeTracker._finish_calibration`)

`_finish_calibration` n'attrape que `np.linalg.LinAlgError` et `ValueError`. Si `HeadModel.observe`
renvoie None pour toutes les images de la calibration, les observations sont vides et `fit` lève
`IndexError` dans `GeoGazeModel.predict_with`. Le thread du tracker meurt (voir #22) avec
`tracker.cal` encore rempli : `calibrating` reste vrai et l'écran de calibration ne se ferme plus.
Le cas est rare, mais le même chemin existe sur master.

**Reproduire** : remplacer `HeadModel.build` par un modèle dont `observe` renvoie toujours None, puis
appeler `fit` sur une calibration de 12 cibles.

**Attendu** : « Calibration échouée », comme quand il manque des cibles. **Obtenu** : `IndexError`.

**Piste** : dans `fit`, renvoyer None quand il reste moins de `CAL_MIN_POINTS` cibles fixes après
`observe` et le rejet des aberrants.

**Test** : `tests/test_bugs_invariants.py::test_fit_sans_observation_echoue_proprement`

---

## <a id="24"></a>#24 — Verrou des yeux : un seul clin d'œil volontaire suffit à le lever

**État** : ouvert · **Priorité** : moyenne · **Étiquettes** : `résultat faux`
**Où** : [main.py:243](../src/eyetracker/main.py#L243) (`VerrouYeux.update`)

La docstring demande deux clins d'œil du même œil, l'autre restant ouvert tout du long ; si l'autre
se ferme aussi, ce n'est pas un clin. Deux cas le contredisent :

- en sortant du repos, les yeux se rouvrent rarement en même temps. Si le gauche se rouvre 0,1 s
  avant le droit, le droit est vu comme « fermé, l'autre ouvert, puis rouvert » : c'est déjà un
  clin. Un seul clin volontaire du droit lève ensuite le verrou ;
- quand les deux yeux sont fermés, le début du clin est oublié ; mais si l'autre œil se rouvre avant
  le premier, le clin repart de cet instant et compte, alors que l'autre œil s'est fermé pendant ce
  temps.

**Reproduire** : yeux fermés 4 s, rouvrir le gauche puis le droit, puis un clin de l'œil droit.

**Attendu** : verrou toujours actif. **Obtenu** : verrou levé.

**Piste** : après l'activation, ne compter un clin qu'une fois les deux yeux vus ouverts ensemble ;
garder pour chaque clin un drapeau « l'autre œil s'est fermé » qui l'annule.

**Tests** : `tests/test_bugs_invariants.py::test_verrou_reouverture_decalee_ne_compte_pas_comme_clin`,
`::test_verrou_clin_ne_compte_pas_si_l_autre_oeil_se_ferme`

---

## <a id="25"></a>#25 — La tolérance de sortie retarde le clic suivant

**État** : ouvert · **Priorité** : basse · **Étiquettes** : `à discuter`
**Où** : [main.py:88](../src/eyetracker/main.py#L88) (`Selecteur`),
[config.py:105](../src/eyetracker/config.py#L105) (bornes)

La docstring du `Selecteur` promet que la période de grâce ne retarde pas le clic suivant. C'est vrai
tant que `reglages.tolerance_sortie` est plus petite que `reglages.duree_clic`. Or les bornes
permettent une tolérance de 2 s avec une durée de clic de 0,2 s : la nouvelle case n'est adoptée
qu'à la fin de la grâce, et le clic arrive au bout de max(durée, grâce).

**Reproduire** : `Selecteur(grace=1.0)`, fixer la case 0 pendant 2 s, puis la case 1 avec une durée
de clic de 0,3 s.

**Attendu** : clic sur la case 1 au bout de 0,3 s. **Obtenu** : au bout d'environ 1 s.

**Piste** : refuser `tolerance_sortie >= duree_clic` à la validation, ou corriger la docstring.

**Test** : `tests/test_bugs_invariants.py::test_grace_ne_retarde_pas_le_clic_suivant`

---

## <a id="26"></a>#26 — Le rechargement à chaud modifie le tracker depuis la boucle principale

**État** : ouvert · **Priorité** : à discuter · **Étiquettes** : `à discuter`
**Où** : [main.py:404](../src/eyetracker/main.py#L404) (`appliquer_au_tracker`)

Quand `avance.recalibration_points_max` change, la boucle principale recopie `tracker.recal_points`
dans une nouvelle `deque` et l'affecte au tracker. C'est contraire à la règle des threads (seul le
thread du tracker modifie son état). Un point de recalibration ajouté par le thread du tracker entre
la copie et l'affectation est perdu. La fenêtre est très courte et le cas rare (changer ce réglage
pendant un clic), mais la règle est violée. Les autres réglages écrits au même endroit sont des
valeurs simples, sans risque. La branche v2.g a déjà fait passer le réglage des filtres par
`tracker._cmds`.

**Reproduire** : appeler `appliquer_au_tracker` avec un `recalibration_points_max` différent, et
comparer l'objet `recal_points` avant et après.

**Attendu** : le changement passe par une commande de `tracker._cmds`. **Obtenu** : `recal_points`
est remplacé tout de suite par la boucle principale.

**Piste** : mettre ce remplacement dans une commande, comme v2.g pour les filtres.

**Test** : `tests/test_bugs_invariants.py::test_rechargement_ne_remplace_pas_recal_points_hors_du_thread`

---

## <a id="27"></a>#27 — Deux pics opposés font repartir la fixation

**État** : ouvert · **Priorité** : basse · **Étiquettes** : `résultat faux`
**Où** : [fixation.py:87](../src/eyetracker/fixation.py#L87) (`Fixation._mouvement`),
[fixation.py:96](../src/eyetracker/fixation.py#L96) (`Fixation.update`)

Le module promet qu'un échantillon isolé en mouvement est ignoré : une saccade n'est confirmée
qu'après deux échantillons consécutifs en mouvement. Mais le deuxième est comparé à la fixation, pas
au premier. Deux pics en sens opposés (paupière qui descend puis remonte, regard brut qui saute vers
le bas puis vers le haut) « confirment » une saccade : la fixation repart de zéro sur le second pic,
une position fausse, et la case visée peut changer.

**Reproduire** : fixation établie en (0,5 ; 0,5), puis deux échantillons en (0,5 ; 0,7) et
(0,5 ; 0,3).

**Attendu** : fixation gardée en (0,5 ; 0,5). **Obtenu** : nouvelle fixation sur (0,5 ; 0,3), pas
encore établie.

**Piste** : ne confirmer la saccade que si les échantillons en attente sont proches entre eux
(dispersion de la fixation), sinon les jeter comme aberrants.

**Test** : `tests/test_bugs_invariants.py::test_deux_pics_opposes_ne_cassent_pas_la_fixation`
