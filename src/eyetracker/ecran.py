"""Écran physique : largeur lue dans l'EDID (Linux) et description de l'écran utilisé, archivée avec
chaque calibration (utils.archiver_calibration_du_tracker) pour eyetracker-qualif."""
from pathlib import Path


def largeur_ecran_edid(w_px, h_px):
    """Largeur en cm de l'unique écran branché, lue dans son EDID (Linux). None si ambigu ou incohérent."""
    trouves = []
    for c in sorted(Path("/sys/class/drm").glob("card*-*")):
        try:
            if (c / "status").read_text().strip() != "connected":
                continue
            edid = (c / "edid").read_bytes()
        except OSError:
            continue
        if len(edid) < 128:
            continue
        # taille en mm du premier descripteur de timing détaillé, sinon taille en cm de l'en-tête
        wmm, hmm = edid[66] | ((edid[68] & 0xF0) << 4), edid[67] | ((edid[68] & 0x0F) << 8)
        if not (wmm and hmm):
            wmm, hmm = edid[21] * 10, edid[22] * 10
        if wmm and hmm:
            trouves.append((c.name.split("-", 1)[1], wmm / 10, hmm / 10))
    if len(trouves) != 1:
        return None
    nom, wcm, hcm = trouves[0]
    if abs((wcm / hcm) / (w_px / h_px) - 1) > 0.08:  # proportions différentes de l'écran affiché : méfiance
        return None
    return wcm, f"EDID de l'écran {nom}"


def contexte_ecran(bureau_px, plein_ecran, largeur_cm=None, source_largeur=None):
    """Description de l'écran pour tracker.contexte["ecran"]. bureau_px : taille du bureau (px) ;
    sans largeur donnée, elle est lue dans l'EDID quand c'est possible. La largeur physique concerne
    tout l'écran (la fenêtre, elle, est archivée à part : tracker.taille_ecran)."""
    if largeur_cm is None:
        edid = largeur_ecran_edid(*bureau_px)
        if edid:
            largeur_cm, source_largeur = edid
    return {"bureau_px": [int(v) for v in bureau_px], "plein_ecran": bool(plein_ecran),
            "largeur_ecran_cm": largeur_cm, "source_largeur": source_largeur}
