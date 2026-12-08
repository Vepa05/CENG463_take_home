"""SUPPORT2 classification task: column roles, stateless cleaning, and the fixed split.

Every exclusion below is backed by evidence produced in q1_data_leakage.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import SEED, SPLIT_FRACTIONS, SPLITS_DIR
from src.data import load_support2

TARGET = "hospdead"
ID = "id"

# Columns that describe what happened after the day-3 baseline, or encode the outcome itself.
POST_OUTCOME = {
    "death": "death at any time during follow-up; hospdead=1 implies death=1",
    "d.time": "days of follow-up; equals slos for every in-hospital death",
    "slos": "length of stay, known only at discharge or death",
    "sfdm2": "functional outcome at 2 months ('<2 mo. follow-up' = 72% in-hospital deaths)",
    "charges": "hospital charges accrued over the whole stay",
    "totcst": "total cost of the stay",
    "totmcst": "total micro-cost of the stay",
    "avtisst": "average treatment intensity (TISS) over days 3-25",
    "dnrday": "day of DNR order; for patients without DNR it is a copy of slos",
    "dnr": "raw DNR status includes orders placed after study entry (replaced by dnr_at_entry)",
}
# Prognostic scores produced by a model that was fit on this same cohort's outcomes.
MODEL_DERIVED = {
    "surv2m": "SUPPORT model 2-month survival estimate (fit on SUPPORT outcomes)",
    "surv6m": "SUPPORT model 6-month survival estimate (fit on SUPPORT outcomes)",
    "sps": "SUPPORT physiology score (weights fit on SUPPORT outcomes)",
}
REDUNDANT = {
    "dzclass": "deterministic coarsening of dzgroup",
    "adlsc": "ADL score pre-imputed by the data provider using the whole cohort",
}
# Sensitive attributes: not model inputs (adding them back changes validation AUC by about 0.001, see
# q1_sensitive_ablation), but kept alongside the data so results can be reported per group.
SENSITIVE = {
    "race": "sensitive attribute; kept only for per-group evaluation",
    "income": "sensitive attribute (33% missing); kept only for per-group evaluation",
}
GROUP_COLS = ["race", "income"]

CATEGORICAL = ["sex", "dzgroup", "ca"]
BINARY = ["diabetes", "dementia", "dnr_at_entry"]
NUMERIC = ["age", "num.co", "edu", "scoma", "hday", "prg2m", "prg6m", "aps",
           "meanbp", "wblc", "hrt", "resp", "temp", "pafi", "alb", "bili", "crea",
           "sod", "ph", "glucose", "bun", "urine", "adlp", "adls"]
LABS_AND_VITALS = ["meanbp", "wblc", "hrt", "resp", "temp", "pafi", "alb", "bili",
                   "crea", "sod", "ph", "glucose", "bun", "urine"]
FEATURES = NUMERIC + BINARY + CATEGORICAL

# Published "normal value" fill-ins for labs (UCI SUPPORT2 documentation). Constants, so no leakage.
NORMAL_FILL = {"alb": 3.5, "pafi": 333.3, "bili": 1.01, "crea": 1.01, "bun": 6.51,
               "wblc": 9.0, "urine": 2502.0}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise, statistics-free cleaning; safe to apply before splitting.

    * meanbp/hrt/resp == 0 and glucose == 0 are impossible as measurements: set to NaN, so the
      missing indicator keeps the signal (these rows have 63% in-hospital mortality).
    * alb > 10 g/dL is a unit/entry error (values 29.0 and 10.9): set to NaN.
    * dnr_at_entry: DNR order already in place at study entry (baseline-safe part of `dnr`).
    """
    out = df.copy()
    for col in ["meanbp", "hrt", "resp", "glucose"]:
        out.loc[out[col] == 0, col] = np.nan
    out.loc[out["alb"] > 10, "alb"] = np.nan
    dnr_map = {"dnr before sadm": 1.0, "no dnr": 0.0, "dnr after sadm": 0.0}
    out["dnr_at_entry"] = out["dnr"].map(dnr_map)
    for c in CATEGORICAL + GROUP_COLS:
        out[c] = out[c].astype(object)
    return out


def load_clean() -> pd.DataFrame:
    return clean(load_support2())


SPLIT_FILE = SPLITS_DIR / "support2_split.csv"


def make_split(df: pd.DataFrame, seed: int = SEED, stratify: bool = True) -> pd.Series:
    """Return a Series id -> {'train','val','test'} (60/20/20)."""
    _, f_val, f_test = SPLIT_FRACTIONS
    y = df[TARGET] if stratify else None
    idx_rest, idx_test = train_test_split(df.index, test_size=f_test, random_state=seed, stratify=y)
    y_rest = df.loc[idx_rest, TARGET] if stratify else None
    idx_train, idx_val = train_test_split(idx_rest, test_size=f_val / (1 - f_test),
                                          random_state=seed, stratify=y_rest)
    part = pd.Series("train", index=df.index, name="part")
    part.loc[idx_val] = "val"
    part.loc[idx_test] = "test"
    return part


def save_split(df: pd.DataFrame) -> pd.DataFrame:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    part = make_split(df)
    out = pd.DataFrame({ID: df[ID].values, "part": part.values})
    out.to_csv(SPLIT_FILE, index=False)
    return out


def _parts() -> pd.Series:
    s = pd.read_csv(SPLIT_FILE)
    return s.set_index(ID)["part"]


def get_dev() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """X_train, y_train, X_val, y_val. The test partition is never returned here."""
    df = load_clean().set_index(ID)
    part = _parts().reindex(df.index)
    tr, va = df[part == "train"], df[part == "val"]
    return tr[FEATURES], tr[TARGET], va[FEATURES], va[TARGET]


def get_groups(part: str, *, i_am_final_test: bool = False) -> pd.DataFrame:
    """Race and income for one partition (same row order as get_dev / get_test), for per-group metrics."""
    if part == "test" and not i_am_final_test:
        raise PermissionError("test partition is locked until the final evaluation (Q5e)")
    df = load_clean().set_index(ID)
    p = _parts().reindex(df.index)
    out = df.loc[p == part, GROUP_COLS].copy()
    out["race"] = out["race"].fillna("missing")
    out["income"] = out["income"].fillna("missing")
    return out


def get_test(*, i_am_final_test: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """Only final_test.py may call this (Q5e)."""
    if not i_am_final_test:
        raise PermissionError("test partition is locked until the final evaluation (Q5e)")
    df = load_clean().set_index(ID)
    part = _parts().reindex(df.index)
    te = df[part == "test"]
    return te[FEATURES], te[TARGET]
