# Branche `v2.c-cnn` : d'autres sources de signal vertical

Branche partie de `v2.b` le 17/12/2026. Ce fichier dit **ce qu'on cherche à savoir**, pas comment
le faire : la méthode est libre.

## Le problème

Sur toutes les passations v2 au banc, l'erreur verticale est 2 à 3 fois plus grande que l'erreur
horizontale (16/12 : y 242 à 458 px contre x 104 à 208 px). La v2 déduit l'angle vertical φ de la
position du centre de l'iris dans un modèle 3D. Or l'iris bouge peu verticalement, et les paupières
en cachent le haut et le bas. Les mesures utilisées aujourd'hui (centre d'iris, `fl`, `bv`, `ap`)
partagent toutes ce défaut. Voir
[ameliorations_v2_2026-12-16.md](ameliorations_v2_2026-12-16.md).

## Le but

Savoir si une **autre source d'information** donne un regard vertical plus juste et plus stable que
celle de la v2, et laquelle. Un petit réseau de neurones convolutif (CNN) sur l'image de l'œil est
l'hypothèse principale : il pourrait exploiter la forme des paupières, les reflets ou la sclère, que
les mesures faites à la main ignorent. Il peut aussi être comparé à d'autres pistes. Quelques
exemples, sans ordre de préférence : les blendshapes MediaPipe, les landmarks des paupières, les
profils d'intensité de l'œil, un modèle d'apparence plus simple, ou une combinaison de ces sources.

La question à trancher est d'abord **« est-ce pertinent ? »**. Une réponse négative bien mesurée est
un résultat aussi valable qu'une intégration au tracker.

## Contraintes

- Fonctionner avec ce dont dispose une seule personne : une calibration courte (quelques centaines
  d'images au plus), sans grand jeu de données annoté. Un modèle préentraîné publié est acceptable
  si sa licence le permet.
- Rester compatible avec un usage temps réel : environ 30 images/s sur un PC portable, et le
  Raspberry Pi 5 comme cible à terme. Mesurer le coût par image.
- Ne pas perdre ce que la v2 fait bien : la compensation des mouvements de tête et l'horizontale.
- Pouvoir comparer **hors ligne**, sur des données enregistrées, avant toute passation en direct.
  Le banc enregistre déjà `calibration.npz` et `echantillons_calibration.npz`, mais pas les images :
  il faudra peut-être enregistrer des vignettes des yeux.
- Nouvelles dépendances lourdes (PyTorch, ONNX…) : dans un extra optionnel de `pyproject.toml`, sans
  rendre l'application inutilisable quand elles sont absentes.
- Les conventions du projet s'appliquent : français, tests sans matériel, `FONCTIONNEMENT.md` à jour.

## Critères de réussite

Mesurés sur au moins deux passations, ou sur les mêmes données rejouées, face à la v2 de `v2.b` :

| Critère | v2.b (16/12) | Objectif |
| --- | --- | --- |
| Exactitude verticale | 242 à 458 px | réduite d'au moins 30 % |
| Rapport d'erreur y / x | 1,7 à 2,5 | < 1,5 |
| Écart-type vertical en fixation | 88 px (10h42) | réduit |
| Coût par image | — | mesuré, compatible avec 30 images/s |

## À livrer

- Une conclusion écrite, chiffrée, sur chaque source essayée (y compris celles écartées), dans
  `docs/`.
- Si une source est retenue : son intégration au tracker derrière un réglage, avec ses tests.

## État d'avancement (17/12/2026)

Compte rendu chiffré : [compte_rendu_v2c_vertical.md](compte_rendu_v2c_vertical.md).

- Fait : analyse hors ligne des signaux déjà enregistrés (`banc/vertical.py`). Aucun ne bat le φ de
  la v2 pour le vertical, et même recalibré sur la passation, le vertical plafonne à 183 px.
- Fait : sources de φ' interchangeables dans le modèle 3D de la v2 (`GeoGazeModel.viser`), qui
  gardent la tête et l'horizontale.
- Fait : enregistrement des vignettes des yeux au banc (`--enregistrer-yeux`), régresseurs
  d'apparence et petit CNN en numpy (`apparence.py`), évaluation hors ligne (`banc/yeux.py`),
  validée sur des yeux synthétiques. Coût mesuré : 0,2 à 0,7 ms par image.
- Reste : deux passations réelles avec `--enregistrer-yeux` pour trancher (protocole au § 5 du
  compte rendu), puis l'intégration si le gain atteint 30 %.
