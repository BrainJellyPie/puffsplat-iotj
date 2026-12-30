"""Folders of the project, relative to the root of the repository. Each folder can be changed by an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("PUFFSPLAT_DATA", ROOT / "data"))            # public field data, see README.md
CACHE = Path(os.environ.get("PUFFSPLAT_CACHE", ROOT / "cache"))         # virtual records and trained weights
RESULTS = Path(os.environ.get("PUFFSPLAT_RESULTS", ROOT / "results"))   # estimates, tables and plotted values
FIGURES = Path(os.environ.get("PUFFSPLAT_FIGURES", ROOT / "results" / "figures"))

for folder in (CACHE, RESULTS, FIGURES):
    folder.mkdir(parents=True, exist_ok=True)
