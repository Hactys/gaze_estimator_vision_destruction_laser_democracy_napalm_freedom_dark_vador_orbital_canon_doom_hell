"""Banc d'arbitrage des modèles de regard : mêmes images, même calibration courte, mêmes métriques.

Deux étapes, reprises là où elles s'étaient arrêtées (un fichier .npz par étape et par modèle) :

1. `mesurer` : pour chaque image d'une source (`donnees.SourceMpiiFaceGaze`, `donnees.SourceVideo`…),
   MediaPipe (mode image), modèle de tête de la v2 construit sur la session, observation géométrique
   de la v2 (θ, φ œil/tête, `bv`, `ap`), puis, modèle par modèle (un seul chargé à la fois), le regard
   de chaque estimateur. Une partie des images est aussi rejouée avec de petites perturbations (bruit
   du capteur, décalage d'un demi-pixel, luminosité) : c'est la mesure de stabilité, faute de vidéo.
2. `analyser` : par session, calibration courte sur K images bien réparties sur l'écran
   (`GeoGazeModel` de la v2, exactement le même ajustement pour toutes les méthodes), test sur les
   autres images de la session. Métriques : erreurs angulaires horizontale et verticale (et sans
   calibration pour les modèles), erreur en px, stabilité, temps de calcul, taille des poids.

Méthodes comparées : « v2 » (angles de l'iris), chaque modèle seul (« NOM » : ses angles remplacent
ceux de la v2 dans le même modèle géométrique) et chaque modèle en hybride (« NOM+v2 » : θ de la v2,
φ du modèle, pour ne prendre au modèle que la verticale).
"""
import json
import math
import time
from pathlib import Path

import numpy as np

from . import geometrie as geo

# Configurations de calibration : (nom, nombre de points, type). « court » : 10 paramètres
# (calibration.ajuster_court) ; « complet » : les 25 paramètres de la v2 (GeoGazeModel.fit).
CONFIGS = (("k9_court", 9, "court"), ("k16_court", 16, "court"), ("k9", 9, "complet"), ("k16", 16, "complet"))
N_PERTURBATIONS = 4
PERTURBER_UNE_SUR = 6          # une image sur 6 sert à la mesure de stabilité
MIN_SESSION = 20               # sessions plus courtes ignorées
PI5_GFLOPS_S = (20.0, 45.0)    # débit effectif estimé du Raspberry Pi 5 (4 cœurs A76, fp32, onnxruntime)


# --- Étape 1 : mesures ----------------------------------------------------------------------------
def creer_detecteur_image():
    """FaceLandmarker MediaPipe en mode image (pas de lissage temporel entre images sans rapport)."""
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

    from ..utils import MODEL_PATH, ensure_model
    ensure_model()
    return FaceLandmarker.create_from_options(FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH), running_mode=RunningMode.IMAGE, num_faces=1,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True))


def perturber(image, k, graine):
    """Variante k d'une image : bruit gaussien (σ = 3 niveaux), décalage sous-pixel, luminosité ± 5 %."""
    import cv2
    rng = np.random.default_rng(graine * 100 + k)
    dx, dy = rng.uniform(-0.5, 0.5, 2)
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    im = cv2.warpAffine(image, m, (image.shape[1], image.shape[0]), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    im = im * rng.uniform(0.95, 1.05) + rng.normal(0, 3.0, im.shape)
    return np.clip(im, 0, 255).astype(np.uint8)


def _landmarks(detecteur, image):
    import cv2
    import mediapipe as mp

    from ..utils import extract_features
    from ..utils_v2 import landmarks_array
    h, w = image.shape[:2]
    res = detecteur.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
    if not res.face_landmarks:
        return None, None
    out = extract_features(res, w, h)
    if out is None:
        return None, None
    return landmarks_array(res.face_landmarks[0], w, h).astype(np.float32), out[0]


def _camera(ech):
    from ..utils_v2 import Camera
    h, w = ech.image.shape[:2]
    if ech.camera is None:
        return Camera(w, h)
    k = np.asarray(ech.camera, float)
    cam = Camera(w, h, float(k[0, 0]))
    cam.c = np.array([k[0, 2], k[1, 2]])
    return cam


def mesurer_v2(source, sortie, max_par_session=None):
    """Étape 1a : landmarks, observations v2 et vérité, pour toutes les images (et leurs variantes)."""
    from ..utils_v2 import HeadModel
    sortie = Path(sortie)
    if sortie.exists():
        print(f"{sortie} existe déjà : mesures v2 reprises telles quelles")
        return sortie
    det = creer_detecteur_image()
    lignes, variantes = [], []
    session, tampon = None, []

    def vider():
        if not tampon:
            return
        cam = _camera(tampon[0][0])
        head = HeadModel.build([t[1].astype(float) for t in tampon[:150]], cam)
        for ech, lmk, feats, var in tampon:
            o = head.observe(lmk.astype(float))
            r, centre, s = head.pose(lmk.astype(float))
            l = {"groupe": ech.groupe, "nom": ech.nom, "cible_px": ech.cible_px, "lmk": lmk,
                 "ok": o is not None, "R": r, "centre": centre, "s": s, "f": cam.f, "c": cam.c,
                 "taille": ech.image.shape[:2], "bv": feats[3], "ap": feats[4],
                 "O": o["O"] if o else np.full(3, np.nan), "ang": o["ang"] if o else np.full(2, np.nan),
                 "ecran": ech.ecran, "regard_3d": ech.regard_3d}
            lignes.append(l)
            for k, (lv, fv) in enumerate(var):
                ov = head.observe(lv.astype(float)) if lv is not None else None
                variantes.append({"i": len(lignes) - 1, "k": k, "lmk": lv,
                                  "ang": ov["ang"] if ov else np.full(2, np.nan),
                                  "O": ov["O"] if ov else np.full(3, np.nan), "R": ov["R"] if ov else np.eye(3),
                                  "bv": fv[3] if fv is not None else np.nan, "ap": fv[4] if fv is not None else np.nan})
        tampon.clear()

    n = 0
    for ech in source:
        if ech.groupe != session:
            vider()
            session, n_session = ech.groupe, 0
        if max_par_session and n_session >= max_par_session:
            continue
        n_session += 1
        lmk, feats = _landmarks(det, ech.image)
        if lmk is None:
            continue
        var = []
        if n % PERTURBER_UNE_SUR == 0:
            var = [_landmarks(det, perturber(ech.image, k, n)) for k in range(N_PERTURBATIONS)]
        n += 1
        tampon.append((_Leger(ech), lmk, feats, var))   # l'image n'est pas gardée
        if n % 100 == 0:
            print(f"  {n} images")
    vider()
    det.close()
    _sauver(sortie, lignes, variantes)
    print(f"{sortie} : {len(lignes)} images, {len(variantes)} variantes")
    return sortie


class _Leger:
    """Échantillon sans son image (seule la taille est gardée) : la mémoire reste bornée."""

    def __init__(self, ech):
        self.groupe, self.nom, self.cible_px = ech.groupe, ech.nom, ech.cible_px
        self.camera, self.ecran, self.regard_3d, self.meta = ech.camera, ech.ecran, ech.regard_3d, ech.meta
        self.image = np.empty(ech.image.shape[:2] + (0,), np.uint8)


def _sauver(chemin, lignes, variantes):
    chemin.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(chemin, lignes=np.array(lignes, dtype=object), variantes=np.array(variantes, dtype=object))


def _charger(chemin):
    d = np.load(chemin, allow_pickle=True)   # fichier produit par ce module (pas un téléchargement)
    return list(d["lignes"]), list(d["variantes"])


def mesurer_modele(source, mesures_v2, nom, sortie, fils=2):
    """Étape 1b : regard (repère caméra) donné par le modèle `nom` pour chaque image et variante."""
    from ..utils_v2 import Camera
    from .estimateurs import Visage, creer_estimateur
    sortie = Path(sortie)
    if sortie.exists():
        print(f"{sortie} existe déjà : repris tel quel")
        return sortie
    lignes, variantes = _charger(mesures_v2)
    par_nom = {l["nom"]: i for i, l in enumerate(lignes)}
    var_par_i = {}
    for v in variantes:
        var_par_i.setdefault(v["i"], []).append(v)
    est = creer_estimateur(nom, fils=fils)
    g = np.full((len(lignes), 3), np.nan)
    gv = np.full((len(variantes), 3), np.nan)
    temps = []
    idx_var = {id(v): j for j, v in enumerate(variantes)}
    n = 0
    for ech in source:
        i = par_nom.get(ech.nom)
        if i is None:
            continue
        l = lignes[i]
        cam = Camera(l["taille"][1], l["taille"][0], l["f"])
        cam.c = np.asarray(l["c"])
        t0 = time.perf_counter()
        r = est.estimer(Visage(ech.image, l["lmk"].astype(float), cam, (l["R"], l["centre"], l["s"])))
        temps.append(time.perf_counter() - t0)
        if r is not None:
            g[i] = r
        for v in var_par_i.get(i, []):
            if v["lmk"] is None:
                continue
            im = perturber(ech.image, v["k"], i)   # même graine que mesurer_v2 : rang de l'image
            r = est.estimer(Visage(im, v["lmk"].astype(float), cam, (l["R"], l["centre"], l["s"])))
            if r is not None:
                gv[idx_var[id(v)]] = r
        n += 1
        if n % 200 == 0:
            print(f"  {nom} : {n} images")
    est.fermer()
    np.savez_compressed(sortie, g=g, gv=gv, temps=np.array(temps))
    print(f"{sortie} : {np.isfinite(g[:, 0]).sum()} regards sur {len(lignes)}")
    return sortie


def mesurer_temps(nom, fils=(1, 2, 4), repetitions=30):
    """Temps d'inférence seul (ms, médiane) pour chaque nombre de fils, sur une entrée aléatoire."""
    from .estimateurs import MODELES, creer_estimateur
    spec = MODELES[nom]
    x = np.random.default_rng(0).normal(size=(1, 3, spec.taille, spec.taille)).astype(np.float32)
    out = {}
    for n in fils:
        est = creer_estimateur(nom, fils=n)
        for _ in range(3):
            est.inferer(x)
        t = []
        for _ in range(repetitions):
            t0 = time.perf_counter()
            est.inferer(x)
            t.append(time.perf_counter() - t0)
        out[n] = 1000 * float(np.median(t))
        del est
    return out


# --- Étape 2 : analyse ----------------------------------------------------------------------------
def choisir_calibration(cibles, k):
    """Indices de k cibles bien réparties (point le plus éloigné des précédents, départ au centre)."""
    c = np.asarray(cibles, float)
    choix = [int(np.argmin(np.linalg.norm(c - c.mean(axis=0), axis=1)))]
    while len(choix) < min(k, len(c)):
        d = np.min(np.linalg.norm(c[:, None] - c[choix][None], axis=2), axis=1)
        choix.append(int(np.argmax(d)))
    return np.array(choix)


def _obs(lignes, idx, ang, pur=False):
    o = {"O": np.array([lignes[i]["O"] for i in idx]), "R": np.array([lignes[i]["R"] for i in idx]),
         "ang": np.asarray(ang, float)[idx], "bv": np.array([lignes[i]["bv"] for i in idx], float),
         "ap": np.array([lignes[i]["ap"] for i in idx], float)}
    if pur:   # modèle seul : ni blendshapes ni ouverture des yeux (signaux de la v2)
        o["bv"] = np.zeros(len(idx))
        o["ap"] = np.zeros(len(idx))
    return o


def angles_methode(lignes, g, methode):
    """Angles œil/tête (N, 2) d'une méthode : v2, modèle seul, ou hybride (θ v2, φ modèle)."""
    v2 = np.array([l["ang"] for l in lignes], float)
    if g is None:
        return v2
    m = np.full_like(v2, np.nan)
    for i, l in enumerate(lignes):
        if np.isfinite(g[i, 0]):
            m[i] = geo.angles_tete(g[i], l["R"])
    if methode == "hybride":
        return np.column_stack([v2[:, 0], m[:, 1]])
    return m


def _px_vers_deg(l, pred_px):
    """Écarts (horizontal, vertical) en degrés entre le point prédit et la cible, vus du visage."""
    from .donnees import ecran_vers_camera
    fc, cible3d = l["regard_3d"]
    p3 = ecran_vers_camera(l["ecran"], pred_px)[0]
    return geo.ecarts_h_v(p3 - fc, np.asarray(cible3d) - fc)


def evaluer(lignes, ang, k, pur=False, calib="court"):
    """Calibration par session (k points, `calib` : court ou complet) puis test : dict de tableaux
    d'erreurs (deg et px) et modèles ajustés par session."""
    from ..utils_v2 import GeoGazeModel
    from .calibration import ajuster_court
    groupes = {}
    for i, l in enumerate(lignes):
        if l["ok"] and np.all(np.isfinite(ang[i])):
            groupes.setdefault(l["groupe"], []).append(i)
    res = {"dx_deg": [], "dy_deg": [], "dx_px": [], "dy_px": [], "sessions": 0, "modeles": {}}
    for g, idx in groupes.items():
        if len(idx) < max(MIN_SESSION, k + 5):
            continue
        idx = np.array(idx)
        taille = np.asarray(lignes[idx[0]]["ecran"]["taille_px"], float) if lignes[idx[0]]["ecran"] else None
        cibles = np.array([lignes[i]["cible_px"] for i in idx])
        norm = taille if taille is not None else np.array([1920.0, 1080.0])
        cal = choisir_calibration(cibles, k)
        test = np.setdiff1d(np.arange(len(idx)), cal)
        oc = _obs(lignes, idx[cal], ang, pur)
        try:
            if calib == "court":
                m = ajuster_court(oc, cibles[cal] / norm)
            else:
                m = GeoGazeModel().fit(oc, cibles[cal] / norm, np.ones(len(cal)))
        except (np.linalg.LinAlgError, ValueError):
            continue
        res["modeles"][g] = m
        pred = m.predict(_obs(lignes, idx[test], ang, pur)) * norm
        err = pred - cibles[test]
        res["dx_px"] += list(err[:, 0])
        res["dy_px"] += list(err[:, 1])
        if lignes[idx[0]]["regard_3d"] is not None:
            for j, t in enumerate(test):
                dh, dv = _px_vers_deg(lignes[idx[t]], pred[j:j + 1])
                res["dx_deg"].append(float(np.ravel(dh)[0]))
                res["dy_deg"].append(float(np.ravel(dv)[0]))
        res["sessions"] += 1
    for c in ("dx_deg", "dy_deg", "dx_px", "dy_px"):
        res[c] = np.array(res[c])
    return res


def stabilite(lignes, variantes, ang_var, modeles, pur=False):
    """Dispersion (écart-type, px, moyenne sur les images) du point prédit sur les variantes perturbées
    d'une même image, avec le modèle calibré de sa session."""
    par_i = {}
    for j, v in enumerate(variantes):
        if np.all(np.isfinite(ang_var[j])):
            par_i.setdefault(v["i"], []).append(j)
    sx, sy = [], []
    for i, js in par_i.items():
        m = modeles.get(lignes[i]["groupe"])
        if m is None or len(js) < 3:
            continue
        o = {"O": np.array([variantes[j]["O"] for j in js]), "R": np.array([variantes[j]["R"] for j in js]),
             "ang": np.array([ang_var[j] for j in js]),
             "bv": np.zeros(len(js)) if pur else np.array([variantes[j]["bv"] for j in js], float),
             "ap": np.zeros(len(js)) if pur else np.array([variantes[j]["ap"] for j in js], float)}
        e = lignes[i]["ecran"]
        norm = np.asarray(e["taille_px"], float) if e else np.array([1920.0, 1080.0])
        p = m.predict(o) * norm
        sx.append(p[:, 0].std())
        sy.append(p[:, 1].std())
    return (float(np.mean(sx)) if sx else float("nan"), float(np.mean(sy)) if sy else float("nan"))


def sans_calibration(lignes, g):
    """Erreurs angulaires (horizontale, verticale, totale, en degrés) du modèle brut contre la vérité 3D."""
    dh, dv, tot = [], [], []
    for i, l in enumerate(lignes):
        if l["regard_3d"] is None or not np.isfinite(g[i, 0]):
            continue
        fc, cible = l["regard_3d"]
        vrai = np.asarray(cible) - np.asarray(fc)
        a, b = geo.ecarts_h_v(g[i], vrai)
        dh.append(float(a))
        dv.append(float(b))
        tot.append(float(geo.ecart_angulaire(g[i], vrai)))
    return np.array(dh), np.array(dv), np.array(tot)


def _resume(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.mean(np.abs(x))) if len(x) else float("nan")


def analyser(dossier, noms, personnes_exclues=None):
    """Toutes les métriques, pour la v2 et chaque modèle mesuré. Retourne un dict JSON."""
    dossier = Path(dossier)
    lignes, variantes = _charger(dossier / "mesures_v2.npz")
    personnes_exclues = personnes_exclues or {}
    resultats = {"images": len(lignes), "sessions": len({l["groupe"] for l in lignes}), "methodes": {}}
    v2_ang = np.array([l["ang"] for l in lignes], float)
    v2_var = np.array([v["ang"] for v in variantes], float).reshape(-1, 2)
    methodes = [("v2", None, None, "v2", False)]
    donnees = {}
    for nom in noms:
        f = dossier / f"regard_{nom}.npz"
        if not f.exists():
            continue
        d = np.load(f)
        donnees[nom] = d
        methodes += [(nom, nom, "modele", "modele", True), (f"{nom}+v2", nom, "hybride", "hybride", False)]
    for cle, nom, mode, _, pur in methodes:
        g = None if nom is None else donnees[nom]["g"]
        exclus = personnes_exclues.get(nom, set()) if nom else set()
        garde = [l for l in lignes]
        if exclus:   # images de personnes vues à l'entraînement : marquées non exploitables
            garde = [dict(l, ok=l["ok"] and l["groupe"].split("/")[0] not in exclus) for l in lignes]
        ang = angles_methode(lignes, g, mode)
        r = {"famille": "v2" if nom is None else mode, "modele": nom}
        if nom is None:
            av = v2_var
        else:
            gv = donnees[nom]["gv"]
            mv = np.full((len(variantes), 2), np.nan)
            for j, v in enumerate(variantes):
                if np.isfinite(gv[j, 0]):
                    mv[j] = geo.angles_tete(gv[j], v["R"])
            av = np.column_stack([v2_var[:, 0], mv[:, 1]]) if mode == "hybride" else mv
        for cfg, k, calib in CONFIGS:
            ev = evaluer(garde, ang, k, pur, calib)
            sx, sy = stabilite(garde, variantes, av, ev["modeles"], pur)
            r[cfg] = {"sessions": ev["sessions"], "images_test": int(len(ev["dx_px"])),
                      "h_deg": _resume(ev["dx_deg"]), "v_deg": _resume(ev["dy_deg"]),
                      "tot_deg": _resume(np.hypot(ev["dx_deg"], ev["dy_deg"])) if len(ev["dx_deg"]) else float("nan"),
                      "x_px": _resume(ev["dx_px"]), "y_px": _resume(ev["dy_px"]),
                      "tot_px": _resume(np.hypot(ev["dx_px"], ev["dy_px"])),
                      "stabilite_px": {"x": sx, "y": sy}}
        if nom is not None and mode == "modele":
            a, b, t = sans_calibration(garde, g)
            r["sans_calibration"] = {"h_deg": _resume(a), "v_deg": _resume(b), "tot_deg": _resume(t),
                                     "biais_h_deg": float(np.nanmean(a)) if len(a) else float("nan"),
                                     "biais_v_deg": float(np.nanmean(b)) if len(b) else float("nan")}
            r["couverture"] = float(np.isfinite(g[:, 0]).mean())
            r["ms_par_image_pipeline"] = 1000 * float(np.median(donnees[nom]["temps"]))
        resultats["methodes"][cle] = r
    return resultats


def infos_modele(nom):
    """Taille, opérations et estimation du temps sur Raspberry Pi 5."""
    from .estimateurs import MODELES
    spec = MODELES[nom]
    j = spec.fichier.with_suffix(".json")
    infos = json.loads(j.read_text()) if j.exists() else {}
    gfl = infos.get("gflops", spec.gflops)
    return {"titre": spec.titre, "mo": infos.get("octets_onnx", 0) / 1e6, "gflops": gfl,
            "pi5_ms": (1000 * gfl / PI5_GFLOPS_S[1], 1000 * gfl / PI5_GFLOPS_S[0]),
            "licence_code": spec.licence_code, "licence_poids": spec.licence_poids, "donnees": spec.donnees,
            "source": spec.source}


def _f(x, n=1):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{n}f}"


def rapport_markdown(res, temps, noms):
    """Tableaux de synthèse (markdown) des résultats d'`analyser` et des temps de `mesurer_temps`."""
    lignes = [f"Images : {res['images']} ; sessions : {res['sessions']}."]
    for cfg, k, calib in CONFIGS:
        lignes += ["", f"**Calibration {calib}, {k} points** (erreurs moyennes absolues sur les images de test)", "",
                   "| Méthode | Sessions | H ° | V ° | V/H | total ° | px | stabilité x / y px |",
                   "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for cle, r in res["methodes"].items():
            a = r[cfg]
            st = a["stabilite_px"]
            vh = a["v_deg"] / a["h_deg"] if a["h_deg"] else float("nan")
            lignes.append(f"| {cle} | {a['sessions']} | {_f(a['h_deg'], 2)} | {_f(a['v_deg'], 2)} | {_f(vh, 2)} | "
                          f"{_f(a['tot_deg'], 2)} | {_f(a['tot_px'], 0)} | {_f(st['x'])} / {_f(st['y'])} |")
    lignes += ["", "| Modèle | Sans calibration H ° | V ° | total ° | biais V ° | Mo | GFLOP | "
               "ms (1 / 2 / 4 fils) | Pi 5 estimé ms | Licence des poids | Données |",
               "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for nom in noms:
        r = res["methodes"].get(nom)
        if r is None:
            continue
        s, inf, t = r.get("sans_calibration", {}), infos_modele(nom), temps.get(nom, {})
        tt = " / ".join(_f(t.get(n), 0) for n in (1, 2, 4))
        lignes.append(f"| {nom} | {_f(s.get('h_deg'))} | {_f(s.get('v_deg'))} | {_f(s.get('tot_deg'))} | "
                      f"{_f(s.get('biais_v_deg'))} | {_f(inf['mo'], 0)} | {_f(inf['gflops'])} | {tt} | "
                      f"{inf['pi5_ms'][0]:.0f}–{inf['pi5_ms'][1]:.0f} | {inf['licence_poids']} | {inf['donnees']} |")
    return "\n".join(lignes)
