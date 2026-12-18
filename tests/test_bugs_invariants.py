"""Bugs trouvés par la vérification des invariants (voir docs/INVARIANTS.md sur master)."""
import numpy as np
import pytest

from eyetracker import utils_v2 as V

@pytest.mark.xfail(strict=True, reason="bug #28: avec une reprise par cible, la calibration riche "
                                        "dure environ 77 s au lieu de moins de 60 s")
def test_calibration_riche_moins_de_60_s_meme_avec_reprises():
    """Chaque cible échoue au premier essai (visage perdu) et réussit à la reprise : la durée doit
    rester sous 60 s, comme annoncé."""
    cal = V.CalibrationRiche()
    lmk = np.zeros((478, 3))
    t = 0.0
    while not cal.done and t < 600:
        echantillon = (lmk, 0.0, 0.3) if cal.retries == 1 else None
        cal.update(t, echantillon)
        t += 1 / 30
    assert cal.done
    assert t < 60.0
