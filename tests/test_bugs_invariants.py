"""Bugs trouvés par la vérification des invariants (voir docs/INVARIANTS.md sur master)."""
import numpy as np
import pytest

from eyetracker.regard import fusion as fu
from eyetracker.regard import tracker as T

SYS = {"v2": np.array([0.03, 0.03]), "modele": np.array([0.03, 0.03])}
BRUIT = {"v2": np.array([0.01, 0.01]), "modele": np.array([0.01, 0.01])}


class ModeleDerive(T.ModeleFusion):
    """Sources fixes : la v2 voit 0,1 plus bas que le modèle (dérive verticale)."""

    def sources(self, obs):
        return np.array([[0.5, 0.6]]), np.array([[0.5, 0.5]])


@pytest.mark.xfail(strict=True, reason="bug #29: chaque recalibration au clic installe un nouveau "
                                       "ModeleFusion, et predire recrée le filtre : le biais lent est perdu")
def test_recalibration_au_clic_garde_le_biais_lent():
    """Le biais lent appris en 20 s d'usage doit survivre à un clic."""
    tr = T.GazeTrackerModele.__new__(T.GazeTrackerModele)
    tr.model = tr.base_model = ModeleDerive(None, None, SYS, BRUIT)
    tr._filtre = tr._filtre_de = None
    obs = {"O": np.zeros((1, 3)), "R": np.eye(3)[None], "ang": np.zeros((1, 4)), "ap": np.zeros(1)}
    t = 0.0
    for _ in range(600):
        t += 1 / 30
        tr.predire(dict(obs), 0.0, t)
    biais = tr._filtre.biais.copy()
    assert biais[1] > 0.05
    tr.model = ModeleDerive(None, None, SYS, BRUIT)     # ce que fait _ajuster_recal après un clic
    tr.predire(dict(obs), 0.0, t + 1 / 30)
    assert tr._filtre.biais[1] > 0.05


@pytest.mark.xfail(strict=True, reason="bug #30: np.maximum propage NaN, ecarts_types peut rendre NaN "
                                       "malgré le plancher SYS_MIN")
def test_ecarts_types_respectent_le_plancher():
    """Sans résidu fini, l'écart-type doit rester fini et au moins SYS_MIN."""
    sys_, bruit = fu.ecarts_types(np.full((3, 2), np.nan), [0.01, 0.01])
    assert np.all(np.isfinite(sys_))
    assert np.all(sys_ >= fu.SYS_MIN)
