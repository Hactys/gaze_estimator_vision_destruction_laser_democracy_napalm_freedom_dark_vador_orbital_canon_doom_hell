"""Écran physique : largeur en cm lue dans l'EDID (Linux)."""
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
