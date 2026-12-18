"""eyetracker-regard : outils des modèles de regard préentraînés.

    eyetracker-regard liste                         # modèles connus, poids présents, licences
    eyetracker-regard preparer NOM [NOM...] | tous  # téléchargement + conversion ONNX (torch requis)
    eyetracker-regard extraire-mpii DOSSIER         # sous-ensemble de MPIIFaceGaze (≈ 1 800 images)
    eyetracker-regard arbitrer DOSSIER [--modeles NOM,...] [--sortie DOSSIER]
                                                    # banc d'arbitrage : mesures puis compte rendu
    eyetracker-regard arbitrer --video FICHIER --cibles CSV ...   # même banc sur une vidéo enregistrée
    eyetracker-regard fusion DOSSIER [--modele NOM]  # banc de la fusion v2 + modèle (après arbitrer)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

from .estimateurs import MODELES

# Le modèle MPIIFaceGaze de ptgaze a été entraîné sur MPIIFaceGaze, la personne p00 mise à part :
# seules les images de p00 servent à l'évaluer.
VUS_A_L_ENTRAINEMENT = {"mpiifacegaze-r14": {f"p{i:02d}" for i in range(1, 15)}}


def _liste():
    for nom, s in MODELES.items():
        etat = "prêt" if s.fichier.exists() else "à préparer"
        print(f"{nom:22s} {etat:11s} {s.titre}\n{'':34s}poids : {s.licence_poids} ; données : {s.donnees}")


def _cibles_csv(chemin):
    """CSV « t,x,y[,groupe] » (instant en s depuis le début de la vidéo, cible en px)."""
    with open(chemin, newline="") as f:
        return [(float(r["t"]), float(r["x"]), float(r["y"]), r.get("groupe", "video"))
                for r in csv.DictReader(f)]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="eyetracker-regard", description="Modèles de regard préentraînés.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("liste")
    p = sub.add_parser("preparer")
    p.add_argument("noms", nargs="+")
    p = sub.add_parser("extraire-mpii")
    p.add_argument("dossier")
    p.add_argument("--par-jour", type=int, default=30)
    p.add_argument("--jours", type=int, default=4)
    p = sub.add_parser("arbitrer")
    p.add_argument("dossier", nargs="?", help="sous-ensemble de MPIIFaceGaze (extraire-mpii)")
    p.add_argument("--video", help="vidéo enregistrée (à la place de MPIIFaceGaze)")
    p.add_argument("--cibles", help="avec --video : CSV t,x,y[,groupe]")
    p.add_argument("--modeles", default=",".join(MODELES), help="modèles à comparer (défaut : tous)")
    p.add_argument("--sortie", default="resultats_banc/arbitrage_regard")
    p.add_argument("--fils", type=int, default=2, help="fils de calcul d'onnxruntime (défaut : 2)")
    p = sub.add_parser("fusion", help="banc de la fusion v2 + modèle (mesures d'arbitrer réutilisées)")
    p.add_argument("dossier", help="dossier de sortie d'arbitrer (mesures_v2.npz, regard_NOM.npz)")
    p.add_argument("--modele", default="eth-xgaze-r18")
    p.add_argument("--repetitions", type=int, default=1, help="séquences tirées par session")
    a = ap.parse_args(argv)

    if a.cmd == "liste":
        _liste()
    elif a.cmd == "preparer":
        from .preparer import preparer
        for nom in (list(MODELES) if a.noms == ["tous"] else a.noms):
            preparer(nom)
    elif a.cmd == "extraire-mpii":
        from .donnees import extraire_mpiifacegaze
        extraire_mpiifacegaze(a.dossier, par_jour=a.par_jour, jours_max=a.jours)
    elif a.cmd == "arbitrer":
        from . import arbitrage
        from .donnees import SourceMpiiFaceGaze, SourceVideo
        if a.video:
            if not a.cibles:
                ap.error("--video demande --cibles")
            fabrique = lambda: SourceVideo(a.video, _cibles_csv(a.cibles))  # noqa: E731
        elif a.dossier:
            fabrique = lambda: SourceMpiiFaceGaze(a.dossier)  # noqa: E731
        else:
            ap.error("donner un DOSSIER ou --video")
        noms = [n for n in a.modeles.split(",") if n]
        inconnus = [n for n in noms if n not in MODELES]
        if inconnus:
            ap.error(f"modèles inconnus : {', '.join(inconnus)}")
        sortie = Path(a.sortie)
        arbitrage.mesurer_v2(fabrique(), sortie / "mesures_v2.npz")
        prets = [n for n in noms if MODELES[n].fichier.exists()]
        for n in sorted(set(noms) - set(prets)):
            print(f"{n} : poids absents, ignoré (eyetracker-regard preparer {n})")
        temps = {}
        for n in prets:   # un seul modèle chargé à la fois
            arbitrage.mesurer_modele(fabrique(), sortie / "mesures_v2.npz", n, sortie / f"regard_{n}.npz", a.fils)
            temps[n] = arbitrage.mesurer_temps(n)
        res = arbitrage.analyser(sortie, prets, VUS_A_L_ENTRAINEMENT)
        res["temps_ms"] = temps
        (sortie / "resultats.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
        md = arbitrage.rapport_markdown(res, temps, prets)
        (sortie / "synthese.md").write_text(md + "\n")
        print(md)
    elif a.cmd == "fusion":
        _fusion(a)
    return 0


def _fusion(a):
    from . import arbitrage, banc_fusion
    dossier = Path(a.dossier)
    sessions = banc_fusion.preparer(dossier, a.modele)
    print(f"{len(sessions)} sessions")
    statique = banc_fusion.evaluer_statique(sessions)
    sequences = banc_fusion.evaluer_sequences(sessions, repetitions=a.repetitions)
    hybride = banc_fusion.evaluer_hybride_sequences(sessions, repetitions=a.repetitions)
    temps = arbitrage.mesurer_temps(a.modele, (2,)).get(2, float("nan")) if MODELES[a.modele].fichier.exists() else float("nan")
    md = banc_fusion.rapport(statique, sequences, hybride, temps, banc_fusion.cout_fusion())
    res = {"modele": a.modele, "statique": statique, "temps_reseau_ms": temps,
           "sequences": [{"derive_deg_min": d, "methode": m, "une_image_sur": n, **r}
                         for (d, m, n), r in sequences.items()] +
                        [{"derive_deg_min": d, "methode": m, "une_image_sur": n, **r} for (d, m, n), r in hybride.items()]}
    (dossier / f"fusion_{a.modele}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    (dossier / f"fusion_{a.modele}.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    sys.exit(main())
