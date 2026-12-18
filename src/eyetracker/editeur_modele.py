"""Modèle de l'éditeur de configuration : conversion fichier <-> données éditables, et écriture
du fichier (YAML commenté, JSON ou TOML). Ne dépend pas de pygame (testable seul).

Les données éditables (Document) reprennent la structure de config.DEFAUTS ; les menus sont une
liste ordonnée (pour pouvoir les renommer) et les actions de chaque bouton une liste de textes.
La validation, elle, est celle de l'application : config.valider() sur le dict produit par
Document.vers_brut().
"""
import copy
import json
import os
import re
import shlex

import yaml

from . import actions, config

# --- Description des réglages (libellé, aide) ------------------------------------------------
TITRES_SECTIONS = {
    "ecran": "Écran",
    "reglages": "Comportement",
    "avance": "Avancé",
    "voix": "Synthèse vocale",
    "telegram": "Telegram",
}
TITRES_SOUS_SECTIONS = {"ecran.zone_morte": "Zone morte (centre où le regard ne déclenche rien)"}

REGLAGES = {
    "ecran.plein_ecran": ("Plein écran", ""),
    "ecran.taille_fenetre": ("Taille de la fenêtre", "largeur, hauteur en pixels (si pas en plein écran)"),
    "ecran.grille": ("Grille de boutons", "lignes x colonnes de boutons centraux"),
    "ecran.largeur_bandes": ("Largeur des bandes", "largeur de chaque bande latérale, en % de la largeur de l'écran"),
    "ecran.zone_morte.largeur": ("Largeur", "en % de la largeur de l'écran"),
    "ecran.zone_morte.hauteur": ("Hauteur", "en % de la hauteur de l'écran"),
    "ecran.zone_morte.aplatissement_haut": ("Aplatissement du haut", "0 = ovale, 1 = dessus plat"),
    "ecran.theme": ("Thème", "sombre ou clair"),
    "ecran.couleur_accent": ("Couleur d'accent", 'nom (bleu, vert, rouge...) ou "#RRGGBB"'),
    "ecran.taille_texte": ("Taille du texte", "en % de la taille normale"),
    "ecran.police": ("Police", "chemin d'un fichier .ttf, vide = police du système"),
    "ecran.animations": ("Animations", "glissement lors du changement de page"),
    "reglages.duree_clic": ("Durée du clic", "secondes à fixer un bouton pour le déclencher"),
    "reglages.retour_apres_action": ("Retour après action",
                                     "revenir au menu principal après une action faite dans un sous-menu"),
    "reglages.texte_retour": ("Texte du bouton retour", "ajouté automatiquement à chaque sous-menu"),
    "reglages.duree_message": ("Durée des messages", "secondes d'affichage du message après une action"),
    "reglages.tolerance_sortie": ("Tolérance de sortie",
                                  "secondes : une sortie du bouton plus brève (clignement) ne remet pas "
                                  "la fixation à zéro ; 0 = aucune tolérance"),
    "avance.camera": ("Caméra", "numéro de la webcam (pris en compte au redémarrage)"),
    "avance.resolution_camera": ("Résolution caméra",
                                 "1280x720 par défaut ; 640x480 plus rapide, 1920x1080 plus précis ; si la caméra refuse, la résolution obtenue est journalisée (pris en compte au redémarrage)"),
    "avance.exposition_camera": ("Exposition caméra",
                                 "0 = automatique ; sinon exposition fixe, unité du pilote (Linux : 1/10 000 s, "
                                 "ex : 150) (pris en compte au redémarrage)"),
    "avance.cadence_fixe": ("Cadence fixe",
                            "en exposition automatique, empêche la webcam de baisser les images/s quand la "
                            "lumière baisse (Linux) ; si l'image devient sombre, augmenter le gain (au redémarrage)"),
    "avance.gain_camera": ("Gain caméra",
                           "0 = celui du pilote ; sinon gain fixé, unité du pilote (ex : 0 à 128), pour éclaircir "
                           "l'image (au redémarrage)"),
    "avance.afficher_camera": ("Afficher la caméra", "vignette caméra en bas à gauche (touche D)"),
    "avance.images_par_seconde": ("Images par seconde", "fréquence de rafraîchissement de l'interface"),
    "avance.seuil_clignement": ("Seuil de clignement", "0 à 1 : au-dessus, on considère que l'œil est fermé"),
    "avance.filtre_stabilite": ("Filtre : stabilité", "plus bas = curseur plus stable mais plus lent"),
    "avance.filtre_stabilite_vertical": ("Filtre : stabilité verticale",
                                         "coupure du filtre pour l'axe vertical seul ; 0 = comme la stabilité"),
    "avance.filtre_reactivite": ("Filtre : réactivité", "plus haut = curseur plus réactif lors des grands mouvements"),
    "avance.delai_perte_regard": ("Délai de perte du regard",
                                  "secondes sans visage détecté avant d'annuler la sélection en cours"),
    "avance.mode_safe": ("Mode safe", "aucune sélection tant que le regard est hors de l'écran"),
    "avance.zone_safe": ("Mode safe : zone",
                         "taille de la zone autorisée, en % de l'écran (110 = 5 % de marge de chaque côté)"),
    "avance.delai_safe": ("Mode safe : délai",
                          "secondes de regard hors de la zone avant d'afficher le mode safe"),
    "avance.safe_yeux_fermes": ("Mode safe : yeux fermés",
                                "fermer les deux yeux active le mode safe ; deux clins d'œil du même œil en sortent"),
    "avance.delai_yeux_fermes": ("Mode safe : yeux fermés pendant",
                                 "secondes les deux yeux fermés avant d'activer le mode safe"),
    "avance.fenetre_clins": ("Mode safe : délai des clins d'œil",
                             "les deux clins d'œil qui font sortir du mode safe doivent tenir dans ces secondes"),
    "avance.recalibration_clic": ("Recalibration au clic",
                                  "chaque clic sur une case devient un point de calibration"),
    "avance.recalibration_part_centre": ("Recalibration : part du centre",
                                         "0 à 1 : 1 = centre de la case, 0 = position du regard au clic"),
    "avance.recalibration_poids": ("Recalibration : poids",
                                   "poids du dernier clic, comparé à un point de la calibration (C)"),
    "avance.recalibration_oubli": ("Recalibration : oubli",
                                   "0 à 1 : à chaque clic, le poids des clics précédents est multiplié par ce facteur"),
    "avance.recalibration_points_max": ("Recalibration : clics gardés", "nombre de clics gardés (fenêtre glissante)"),
    "avance.recalibration_fenetre": ("Recalibration : fenêtre",
                                     "secondes de regard avant le clic utilisées pour le point"),
    "avance.fixation_mediane": ("Fixation : position médiane",
                                "le survol d'un bouton utilise la médiane du regard pendant la fixation "
                                "(le curseur affiché reste lissé)"),
    "avance.fixation_methode": ("Fixation : détecteur",
                                "idt = dispersion de la position (robuste au bruit), ivt = seuil de vitesse"),
    "avance.fixation_vitesse": ("Fixation : seuil de vitesse",
                                "largeurs d'écran par seconde au-delà desquelles c'est une saccade (ivt)"),
    "avance.fixation_dispersion": ("Fixation : dispersion",
                                   "en largeur d'écran : diamètre maximal d'une fixation (idt)"),
    "avance.fixation_duree_min": ("Fixation : durée minimale",
                                  "secondes de regard stable avant d'utiliser la médiane"),
    "avance.calibration_plisser": ("Calibration : cibles à plisser",
                                   "tracker v2 : nombre de cibles où l'on plisse légèrement les yeux (0 = aucune)"),
    "avance.recalibration_mise_en_place": ("Recalibration : mise en place",
                                           "secondes après la calibration où les clics pèsent plus (0 = désactivé)"),
    "avance.recalibration_mise_en_place_facteur": ("Recalibration : poids de mise en place",
                                                   "facteur de poids des clics pendant la mise en place (1 = aucun effet)"),
    "avance.controle_calibration": ("Contrôle de dérive",
                                    "tracker 3D : à la fin de la calibration, vérifie que le regard ne dérive pas"),
    "avance.afficher_centres": ("Afficher les centres",
                                "petite croix au centre des cases (point visé par la recalibration)"),
    "avance.sauvegarder_calibration": ("Sauvegarder la calibration",
                                       "rechargée au lancement ; la touche R l'oublie et efface le fichier"),
    "avance.iris_ellipse": ("Centre d'iris par ellipse",
                            "affine le centre de l'iris au sous-pixel sur les bords latéraux du limbe (les "
                            "paupières ne comptent plus) ; relancer puis recalibrer après un changement"),
    "avance.confiance_halo": ("Halo de confiance",
                              "cercle autour du curseur (taille = incertitude du regard) et messages sur la cause "
                              "(« Le regard s'est décalé »…)"),
    "avance.confiance_recentrage": ("Proposer le recentrage",
                                    "quand la confiance baisse longtemps, propose au centre de l'écran de recentrer "
                                    "en le fixant"),
    "avance.confiance_delai_recentrage": ("Délai avant la proposition (s)",
                                          "durée de confiance basse avant de proposer le recentrage"),
    "voix.piper": ("Commande Piper", 'commande qui lance Piper (ex : "python -m piper" ou /opt/piper/piper)'),
    "voix.modele": ("Modèle de voix", "fichier .onnx de la voix (chemin relatif au fichier de configuration)"),
    "voix.vitesse": ("Vitesse", "0.25 à 4 : plus haut = parle plus vite"),
    "voix.lecteur": ("Lecteur audio", "programme qui joue le son ; vide = pw-play, paplay ou aplay"),
    "telegram.jeton": ("Jeton du bot",
                       "vide = variable d'environnement TELEGRAM_BOT_TOKEN (évite d'écrire le secret dans le fichier)"),
}
# réglages qui doivent être des entiers (les autres nombres acceptent les décimales)
ENTIERS = {"ecran.taille_fenetre", "avance.camera", "avance.resolution_camera", "avance.exposition_camera",
           "avance.gain_camera",
           "avance.images_par_seconde",
           "avance.recalibration_points_max", "avance.calibration_plisser", "ecran.taille_texte", "avance.zone_safe"}

ENTETES_FICHIER = {
    "ecran": "Écran",
    "reglages": "Comportement",
    "avance": "Réglages avancés (à ne modifier que si nécessaire)",
    "voix": "Synthèse vocale (Piper, action « parler »)",
    "telegram": "Telegram (action « telegram »)",
    "menus": "Menus",
}
NOTES_FICHIER = {
    "voix": ["Installation : pip install piper-tts   puis   python -m piper.download_voices fr_FR-siwis-medium",
             "(sans piper installé, « parler » s'affiche seulement dans la console)"],
    "telegram": ["1. Crée un bot avec @BotFather sur Telegram : il donne le jeton.",
                 "2. Chaque destinataire écrit d'abord un message au bot, puis son identifiant se lit sur",
                 "   https://api.telegram.org/bot<JETON>/getUpdates (« chat\": {\"id\": ...). Groupe : identifiant négatif."],
    "menus": ["Chaque menu est une liste de boutons ; « principal » est affiché au démarrage.",
              "Chaque sous-menu reçoit automatiquement un bouton Retour.",
              "Un bouton : texte, action (une action ou une liste), et en option icone, couleur, duree_clic.",
              "Actions disponibles :"],
}


def chemins_reglages(section):
    """Chemins « section.cle » (et « section.sous.cle ») dans l'ordre de DEFAUTS."""
    def parcourir(d, prefixe):
        for cle, v in d.items():
            if isinstance(v, dict):
                yield from parcourir(v, f"{prefixe}.{cle}")
            else:
                yield f"{prefixe}.{cle}"
    return list(parcourir(config.DEFAUTS[section], section))


def defaut(chemin):
    v = config.DEFAUTS
    for p in chemin.split("."):
        v = v[p]
    return v


def exemple_action(nom):
    """« touches CTRL+C   (plusieurs ...) » -> « touches CTRL+C »."""
    aide = actions.ACTIONS[nom].aide or nom
    return re.split(r"\s{3,}", aide)[0].strip()


# --- Document éditable -----------------------------------------------------------------------
def nouveau_bouton(texte="Nouveau bouton", action="afficher \"Bonjour\""):
    return {"texte": texte, "actions": [action] if action else [], "couleur": "", "icone": "", "duree_clic": None}


class Document:
    def __init__(self):
        self.valeurs = copy.deepcopy(config.DEFAUTS)
        self.destinataires = []                       # [[nom, identifiant (texte)]]
        self.menus = [{"nom": "principal", "boutons": []}]

    @classmethod
    def exemple(cls):
        d = cls()
        d.menus = [
            {"nom": "principal", "boutons": [
                nouveau_bouton("Oui", 'ecrire "Oui"') | {"couleur": "vert"},
                nouveau_bouton("Non", 'ecrire "Non"') | {"couleur": "rouge"},
                nouveau_bouton("Copier", "touches CTRL+C"),
                nouveau_bouton("Coller", "touches CTRL+V"),
                nouveau_bouton("Raccourcis", "ouvrir Raccourcis") | {"couleur": "violet"},
            ]},
            {"nom": "Raccourcis", "boutons": [
                nouveau_bouton("Annuler", "touches CTRL+Z"),
                nouveau_bouton("Recalibrer", "calibrer") | {"couleur": "orange", "duree_clic": 3},
            ]},
        ]
        return d

    # --- accès par chemin « section.cle » ---
    def lire(self, chemin):
        v = self.valeurs
        for p in chemin.split("."):
            v = v[p]
        return v

    def ecrire(self, chemin, valeur):
        *parents, cle = chemin.split(".")
        d = self.valeurs
        for p in parents:
            d = d[p]
        d[cle] = valeur

    # --- menus ---
    def noms_menus(self):
        return [m["nom"] for m in self.menus]

    def menu(self, nom):
        return next((m for m in self.menus if m["nom"] == nom), None)

    def nom_libre(self, base="Nouveau menu"):
        noms, nom, i = set(self.noms_menus()), base, 2
        while nom in noms:
            nom, i = f"{base} {i}", i + 1
        return nom

    def renommer_menu(self, ancien, nouveau):
        """Renomme le menu et met à jour les actions « ouvrir ancien » de tous les boutons."""
        m = self.menu(ancien)
        if m is None or ancien == "principal" or not nouveau or self.menu(nouveau) is not None:
            return False
        m["nom"] = nouveau
        for menu in self.menus:
            for b in menu["boutons"]:
                b["actions"] = [_renommer_ouvrir(a, ancien, nouveau) for a in b["actions"]]
        return True

    # --- conversion depuis / vers le contenu du fichier ---
    @classmethod
    def depuis_brut(cls, brut):
        """dict lu dans le fichier -> (Document, avertissements). Ce qui est illisible est remplacé
        par la valeur par défaut et signalé."""
        doc, avert = cls(), []
        if not isinstance(brut, dict):
            return doc, ["le fichier ne contient pas de réglages « clé: valeur » : réglages par défaut"]
        for cle in brut:
            if cle != "menus" and cle not in config.DEFAUTS:
                avert.append(f"{cle} : réglage inconnu, ignoré")
        for section in config.DEFAUTS:
            donne = brut.get(section)
            if section == "telegram" and isinstance(donne, dict):
                dest = donne.get("destinataires")
                if isinstance(dest, dict):
                    doc.destinataires = [[str(n), str(i)] for n, i in dest.items()]
                elif dest is not None:
                    avert.append("telegram.destinataires : illisible, ignoré")
            _charger_section(doc, section, donne, section, avert)

        menus = brut.get("menus")
        if isinstance(menus, dict):
            doc.menus = []
            for nom, boutons in menus.items():
                liste = []
                for b in boutons if isinstance(boutons, list) else []:
                    if not isinstance(b, dict):
                        avert.append(f"menus.{nom} : bouton illisible ignoré")
                        continue
                    a = b.get("action")
                    a = [] if a is None else a if isinstance(a, list) else [a]
                    duree = b.get("duree_clic")
                    liste.append({
                        "texte": "" if b.get("texte") is None else str(b["texte"]),
                        "actions": [str(x) for x in a],
                        "couleur": "" if b.get("couleur") is None else str(b["couleur"]),
                        "icone": "" if b.get("icone") is None else str(b["icone"]),
                        "duree_clic": duree if isinstance(duree, (int, float)) and not isinstance(duree, bool) else None,
                    })
                doc.menus.append({"nom": str(nom), "boutons": liste})
            if doc.menu("principal") is None:
                doc.menus.insert(0, {"nom": "principal", "boutons": []})
                avert.append("menus : pas de menu « principal », il a été ajouté")
        elif menus is not None:
            avert.append("menus : illisibles, ignorés")
        return doc, avert

    def vers_brut(self):
        brut = copy.deepcopy(self.valeurs)
        dest = {}
        for nom, ident in self.destinataires:
            ident = ident.strip()
            dest[nom] = int(ident) if re.fullmatch(r"-?\d+", ident) else ident
        brut["telegram"]["destinataires"] = dest
        brut["menus"] = {}
        for m in self.menus:
            boutons = []
            for b in m["boutons"]:
                sortie = {"texte": b["texte"]}
                a = [x for x in b["actions"] if x.strip()]
                sortie["action"] = a[0] if len(a) == 1 else a
                if b["icone"]:
                    sortie["icone"] = b["icone"]
                if b["couleur"]:
                    sortie["couleur"] = b["couleur"]
                if b["duree_clic"] is not None:
                    sortie["duree_clic"] = b["duree_clic"]
                boutons.append(sortie)
            brut["menus"][m["nom"]] = boutons
        return brut


def _charger_section(doc, defauts_chemin, donne, chemin, avert):
    dv = defaut(defauts_chemin)
    if donne is None:
        return
    if not isinstance(donne, dict):
        avert.append(f"{chemin} : attendu des réglages « clé: valeur », ignoré")
        return
    for cle, v in donne.items():
        c = f"{chemin}.{cle}"
        if cle not in dv:
            if c != "telegram.destinataires":
                avert.append(f"{c} : réglage inconnu, ignoré")
            continue
        d = dv[cle]
        if isinstance(d, dict):
            _charger_section(doc, c, v, c, avert)
            continue
        try:
            doc.ecrire(c, _convertir(d, v))
        except ValueError:
            avert.append(f"{c} : valeur « {v} » illisible, remplacée par {d}")


def _convertir(d, v):
    if isinstance(d, bool):
        return config._oui_non(v)
    if isinstance(d, (int, float)):
        if isinstance(v, bool):
            raise ValueError
        if isinstance(v, (int, float)):
            return v
        return float(str(v).replace(",", "."))
    if isinstance(d, list):
        if (isinstance(v, list) and len(v) == len(d)
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)):
            return list(v)
        raise ValueError
    return "" if v is None else str(v)


def _renommer_ouvrir(action, ancien, nouveau):
    try:
        morceaux = shlex.split(action)
    except ValueError:
        return action
    if len(morceaux) == 2 and morceaux[0] == "ouvrir" and morceaux[1] == ancien:
        return f"ouvrir {shlex.quote(nouveau)}"
    return action


# --- Écriture des fichiers -------------------------------------------------------------------
def _sur_en_yaml(s, gabarit):
    try:
        return yaml.safe_load(gabarit.format(s)) == {"k": s}
    except yaml.YAMLError:
        return False


def yaml_texte(s):
    """Texte YAML : tel quel s'il se relit à l'identique, sinon entre guillemets doubles."""
    s = str(s)
    if s and s == s.strip() and "\n" not in s and _sur_en_yaml(s, "k: {}  # c"):
        return s
    return json.dumps(s, ensure_ascii=False)


def yaml_cle(s):
    s = str(s)
    try:
        if s and s == s.strip() and yaml.safe_load(f"{s}: 1") == {s: 1}:
            return s
    except yaml.YAMLError:
        pass
    return json.dumps(s, ensure_ascii=False)


def yaml_valeur(v):
    if isinstance(v, bool):
        return "oui" if v else "non"
    if isinstance(v, (int, float)):
        r = repr(v)
        if "e" in r and "." not in r.split("e")[0]:   # « 1e-05 » est relu comme du texte par PyYAML
            r = r.replace("e", ".0e")
        return r
    if isinstance(v, list):
        return "[" + ", ".join(yaml_valeur(x) for x in v) + "]"
    return yaml_texte(v)


def _ligne(indent, texte, commentaire, colonne=33):
    ligne = "  " * indent + texte
    if commentaire:
        ligne = ligne.ljust(max(colonne, len(ligne) + 1)) + "# " + commentaire
    return ligne


def _bandeau(titre):
    return f"# ---- {titre} ".ljust(96, "-")


def vers_yaml(brut):
    lignes = [
        "# " + "=" * 93,
        "#  Configuration de l'interface eye tracker (générée par l'éditeur : eyetracker-editeur)",
        "# " + "=" * 93,
        "#  Tous les réglages sont optionnels : une ligne supprimée reprend sa valeur par défaut.",
        "#  Indentation avec des ESPACES. Oui / non s'écrivent : oui, non. Après un # : commentaire.",
        "#  Le fichier est relu dès qu'il est enregistré (sauf camera et resolution_camera).",
        "# " + "=" * 93,
    ]

    def section(d, chemin, indent):
        for cle, v in d.items():
            c = f"{chemin}.{cle}"
            if isinstance(v, dict) and c != "telegram.destinataires":
                lignes.append(_ligne(indent, f"{cle}:", TITRES_SOUS_SECTIONS.get(c, "")))
                section(v, c, indent + 1)
            elif c == "telegram.destinataires":
                lignes.append(_ligne(indent, "destinataires:" + ("" if v else " {}"),
                                     "Nom: identifiant ; le premier est le destinataire par défaut"))
                for nom, ident in v.items():
                    lignes.append("  " * (indent + 1) + f"{yaml_cle(nom)}: {yaml_valeur(ident)}")
            else:
                aide = REGLAGES.get(c, ("", ""))[1]
                lignes.append(_ligne(indent, f"{cle}: {yaml_valeur(v)}", aide))

    for nom_section in config.DEFAUTS:
        if nom_section not in brut:
            continue
        lignes += ["", _bandeau(ENTETES_FICHIER[nom_section])]
        lignes += [f"#  {n}" for n in NOTES_FICHIER.get(nom_section, [])]
        lignes.append(f"{nom_section}:")
        section(brut[nom_section], nom_section, 1)

    lignes += ["", _bandeau(ENTETES_FICHIER["menus"])]
    lignes += [f"#  {n}" for n in NOTES_FICHIER["menus"]]
    lignes += [f"#    {(exemple_action(n) + '  ').ljust(30)}{_aide_courte(n)}".rstrip() for n in actions.ACTIONS]
    menus = brut.get("menus", {})
    lignes.append("menus:" + ("" if menus else " {}"))
    for nom, boutons in menus.items():
        lignes.append(f"  {yaml_cle(nom)}:" + ("" if boutons else " []"))
        for b in boutons:
            premier = True
            for cle, v in b.items():
                debut = "    - " if premier else "      "
                premier = False
                if cle == "action" and isinstance(v, list):
                    lignes.append(f"{debut}action:" + ("" if v else " []"))
                    lignes += [f"        - {yaml_texte(a)}" for a in v]
                elif cle == "duree_clic":
                    lignes.append(f"{debut}{cle}: {yaml_valeur(v)}")
                else:
                    lignes.append(f"{debut}{cle}: {yaml_texte(v)}")
        lignes.append("")
    return "\n".join(lignes).rstrip() + "\n"


def _aide_courte(nom):
    morceaux = re.split(r"\s{3,}", actions.ACTIONS[nom].aide or "", maxsplit=1)
    return morceaux[1] if len(morceaux) > 1 else ""


def _toml_cle(k):
    return k if re.fullmatch(r"[A-Za-z0-9_-]+", k) else json.dumps(k, ensure_ascii=False)


def _toml_valeur(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_valeur(x) for x in v) + "]"
    s = str(v)
    if '"' in s and "'" not in s and "\n" not in s:
        return f"'{s}'"   # chaîne littérale : plus lisible pour 'ecrire "Bonjour"'
    return json.dumps(s, ensure_ascii=False)


def vers_toml(brut):
    lignes = ["# Configuration de l'interface eye tracker (générée par l'éditeur : eyetracker-editeur)"]

    def table(d, chemin):
        simples = {k: v for k, v in d.items() if not isinstance(v, dict)}
        tables = {k: v for k, v in d.items() if isinstance(v, dict)}
        lignes.extend(["", f"[{chemin}]"])
        for k, v in simples.items():
            lignes.append(f"{_toml_cle(k)} = {_toml_valeur(v)}")
        for k, v in tables.items():
            table(v, f"{chemin}.{_toml_cle(k)}")

    for section in config.DEFAUTS:
        if section in brut:
            table(brut[section], section)
    menus = brut.get("menus", {})
    vides = [n for n, b in menus.items() if not b]
    lignes.extend(["", "[menus]"] + [f"{_toml_cle(n)} = []" for n in vides])
    for nom, boutons in menus.items():
        for b in boutons:
            lignes.extend(["", f"[[menus.{_toml_cle(nom)}]]"])
            lignes += [f"{_toml_cle(k)} = {_toml_valeur(v)}" for k, v in b.items()]
    return "\n".join(lignes) + "\n"


def serialiser(brut, chemin):
    fmt = config.FORMATS.get(os.path.splitext(chemin)[1].lower())
    if fmt == "json":
        return json.dumps(brut, ensure_ascii=False, indent=2) + "\n"
    if fmt == "toml":
        return vers_toml(brut)
    if fmt == "yaml":
        return vers_yaml(brut)
    raise ValueError(f"extension non reconnue (formats acceptés : {', '.join(config.FORMATS)})")


def enregistrer(brut, chemin):
    """Écrit le fichier ; l'ancien contenu, s'il diffère, est gardé dans <fichier>.bak.
    Retourne True si une sauvegarde .bak a été faite."""
    texte = serialiser(brut, chemin)
    sauvegarde = False
    if os.path.exists(chemin):
        with open(chemin, encoding="utf-8", errors="replace") as f:
            ancien = f.read()
        if ancien != texte:
            with open(chemin + ".bak", "w", encoding="utf-8") as f:
                f.write(ancien)
            sauvegarde = True
    temporaire = chemin + ".tmp"
    with open(temporaire, "w", encoding="utf-8") as f:
        f.write(texte)
    os.replace(temporaire, chemin)   # remplacement atomique : l'application ne lit jamais un fichier à moitié écrit
    return sauvegarde


def ouvrir(chemin):
    """Lit un fichier -> (Document, avertissements). Lève config.ErreurConfig si illisible."""
    return Document.depuis_brut(config._lire_fichier(chemin))
