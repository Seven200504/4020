"""All paths are relative to this project, not the working directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "CUHKSZ_Course_Data"
SCORES = ROOT.parent / "Return_modeling_ver7" / "prediction_scores.csv"
OUT = ROOT / "outputs"
SEED = 4020
METHODS = ("SCM", "LW", "FACTOR", "OAS", "QIS")
K_GRID = (1, 3, 5)
ALPHA_GRID = (0., .25, .5, .75, 1.)
PERIODS = {"val": ("2015-01", "2020-11"), "test": ("2021-01", "2025-12")}
