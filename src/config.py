"""Single source of truth for seeds, paths, split ratios and dataset sources."""
from pathlib import Path

SEED = 463  # every random_state in the project derives from this

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
SPLITS_DIR = ROOT / "data" / "splits"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"

# train / validation / test fractions (test is locked until Q5e)
SPLIT_FRACTIONS = (0.60, 0.20, 0.20)
CV_FOLDS = 5
N_JOBS = -1

# Each dataset lives in its own directory under data/raw/<name>/.
# sha256 is pinned after the first download so later runs detect any change in the source.
DATASETS = {
    "support2": {
        "url": "https://archive.ics.uci.edu/static/public/880/data.csv",
        "filename": "data.csv",
        "sha256": "9da794bbd5c3a6a816e677cc17535e58c122d9ef4cbefd404489330a9f9cd2de",
        "citation": "Knaus et al. (1995); UCI ML Repository, SUPPORT2 (id 880)",
    },
    "superconductivity": {
        "url": "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip",
        "filename": "superconductivty+data.zip",
        "sha256": "87f4490d73390ff94ee01dbf0d7d32abc80b22f2c803d471765cfc46a9f6371e",
        "citation": "Hamidieh (2018); UCI ML Repository, Superconductivty Data (id 464)",
    },
}
