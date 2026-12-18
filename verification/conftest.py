"""Vérification des invariants : le code vérifié est celui de `src/` du dépôt courant, ou celui du
dossier donné par la variable d'environnement EYETRACKER_SRC (une autre branche, extraite avec
`git worktree` ou `git archive`). Voir docs/INVARIANTS.md."""
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
SRC = Path(os.environ.get("EYETRACKER_SRC", Path(__file__).resolve().parent.parent / "src")).resolve()
sys.path.insert(0, str(SRC))
for nom in [m for m in sys.modules if m == "eyetracker" or m.startswith("eyetracker.")]:
    del sys.modules[nom]
