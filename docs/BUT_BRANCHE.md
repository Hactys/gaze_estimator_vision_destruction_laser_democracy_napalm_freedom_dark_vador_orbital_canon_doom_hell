# Branche `retour-confiance` : montrer la confiance du suivi et aider à la rétablir

Branche partie de `v2.b` le 18/12/2026. Ce fichier dit **ce qu'on cherche à obtenir**, pas comment :
la méthode est libre.

## Le problème

L'utilisateur ne sait pas si le curseur est fiable. Quand le regard dérive ou que la lumière est
mauvaise, il ne voit qu'une chose : ses clics n'aboutissent pas (jusqu'à 8 omissions sur 20 au banc
le 16/12). Il ne sait ni pourquoi, ni quoi faire. Un indicateur de qualité existe déjà
(`tracker.qualite`, texte court dans l'en-tête), mais il est discret, binaire, et ne dit rien de la
dérive ni de l'écart entre le curseur et le regard réel.

Le projet vise des personnes qui ne peuvent pas utiliser leurs mains : elles ne peuvent pas « juste
appuyer sur C » pour réparer.

## Le but

1. **Estimer en direct l'incertitude du curseur** (en pixels et en degrés), à partir de ce que le
   tracker sait déjà : dispersion du regard brut, erreur de calibration, écarts observés à la
   recalibration au clic, pose de la tête, lumière, perte du visage.
2. **La montrer** : un halo autour du curseur dont la taille suit l'incertitude, et des messages
   simples et précis (« Trop sombre », « Tête trop tournée », « Le regard s'est décalé »).
3. **Aider à la corriger** : quand la confiance baisse durablement, proposer un recentrage court, qui
   se commande **au regard**, sans jamais déclencher d'action involontaire.

## Contraintes

- Tout doit pouvoir se faire au regard. Les messages restent courts et sans jargon.
- Aider sans distraire : le retour se désactive par un réglage, et ne s'affiche pas quand tout va bien.
- Aucune action sur un bouton ne doit être déclenchée ou empêchée à cause du retour. La proposition de
  recentrage n'agit qu'après une fixation volontaire, et seulement à l'endroit où elle s'affiche.
- Respecter les trois threads : seul le thread tracker modifie l'état du tracker ; l'estimation vit
  côté interface et ne lit que des valeurs simples.
- Pas de coût mesurable par image ; `--souris` continue de fonctionner (`TrackerSouris` a la même
  interface).
- Conventions du projet : français, tests sans matériel, nouveaux réglages déclarés partout où le
  projet l'exige, `FONCTIONNEMENT.md` à jour.

## Critères de réussite

- L'incertitude estimée suit l'erreur mesurée sur les passations réelles de `resultats_banc/`
  (corrélation positive et significative, chiffres dans le compte rendu).
- Sur signaux synthétiques : l'incertitude monte avec la dispersion, la pose, l'obscurité et les écarts
  au clic, et revient à sa valeur de base quand les causes disparaissent.
- Le halo et les messages s'affichent sous `SDL_VIDEODRIVER=dummy` et se coupent par réglage.
- La proposition de recentrage n'apparaît qu'après une baisse durable, et jamais pendant une sélection
  en cours.

## À livrer

- Le module d'estimation, l'affichage, les réglages et leurs tests.
- Un compte rendu dans `docs/` : ce qui est affiché et quand, qualité de l'estimation sur données
  réelles, réglages, ce qu'il faut essayer avec une vraie caméra.
