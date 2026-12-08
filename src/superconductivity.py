"""Superconductivity (UCI id 464) for Q3: loading, composition groups, material families and the split.

Each row is one measurement of a material's critical temperature (K). The 81 features are computed from
the chemical formula alone, so repeated measurements of one composition share an identical feature vector
while their Tc differs. A *composition group* is one distinct feature vector: it merges repeated
measurements and also formula strings that describe the same proportions (e.g. Ba2Cu1O4 and Ba4Cu2O8).
Every split keeps a whole group in one partition, so no input vector is seen in training and then
scored again. The TEST partition is returned only to q3_final_test.py.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.config import SEED, SPLIT_FRACTIONS, SPLITS_DIR
from src.data import load_superconductivity

TARGET = "critical_temp"
META = ["row", "material", "group", "family", "n_elements", TARGET]
SPLIT_FILE = SPLITS_DIR / "superconductivity_split.csv"
FAMILY_ORDER = ["cuprate (Cu-O)", "iron-based", "Mg-B", "other oxide", "elemental", "other"]


def composition_groups(X: pd.DataFrame) -> np.ndarray:
    """Integer group id per row: rows with identical feature vectors share an id (ids in order of first
    appearance). Rounding to 8 decimals absorbs float noise in the published features."""
    key = pd.util.hash_pandas_object(X.round(8), index=False).to_numpy()
    return pd.factorize(key)[0]


def families(elements: pd.DataFrame) -> np.ndarray:
    """Coarse material family from the element counts in unique_m.csv (a descriptive label for error
    analysis, never a model input). Order of the rules matters: the first match wins; a single element
    (including O2) is elemental before the oxide rule is tried."""
    E = elements > 0
    has = lambda *els: np.logical_and.reduce([E[e].to_numpy() for e in els])  # noqa: E731
    anyof = lambda *els: np.logical_or.reduce([E[e].to_numpy() for e in els])  # noqa: E731
    cuprate = has("Cu", "O")
    iron = has("Fe") & anyof("As", "Se", "P", "Te", "S")
    mgb = has("Mg", "B")
    oxide = has("O")
    elemental = E.sum(axis=1).to_numpy() == 1
    return np.select([cuprate, iron, mgb, elemental, oxide],
                     [FAMILY_ORDER[0], FAMILY_ORDER[1], FAMILY_ORDER[2], FAMILY_ORDER[4], FAMILY_ORDER[3]],
                     default="other")


@lru_cache(maxsize=1)
def _load() -> pd.DataFrame:
    train, um = load_superconductivity()
    if not np.allclose(train[TARGET].to_numpy(), um[TARGET].to_numpy()):
        raise ValueError("train.csv and unique_m.csv are no longer row-aligned")
    feats = train.drop(columns=TARGET)
    elements = um.drop(columns=[TARGET, "material"])
    df = feats.copy()
    df.insert(0, "row", np.arange(len(df)))
    df["material"] = um["material"].to_numpy()
    df["group"] = composition_groups(feats)
    df["family"] = families(elements)
    df["n_elements"] = (elements > 0).sum(axis=1).to_numpy()
    df[TARGET] = train[TARGET].to_numpy()
    return df


def load_clean() -> pd.DataFrame:
    """All rows: 81 features, target, row number, formula, composition group, family. A copy."""
    return _load().copy()


def feature_names(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META]


def make_split(df: pd.DataFrame, seed: int = SEED) -> pd.Series:
    """60/20/20 of the composition groups (GroupShuffleSplit twice). Row shares follow approximately;
    exact sizes are reported."""
    _, f_val, f_test = SPLIT_FRACTIONS
    rest, test = next(GroupShuffleSplit(n_splits=1, test_size=f_test, random_state=seed)
                      .split(df, groups=df["group"]))
    sub = df.iloc[rest]
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=f_val / (1 - f_test), random_state=seed)
                  .split(sub, groups=sub["group"]))
    part = pd.Series("train", index=df.index, name="part")
    part.iloc[rest[va]] = "val"
    part.iloc[test] = "test"
    return part


def save_split(df: pd.DataFrame | None = None) -> pd.DataFrame:
    df = load_clean() if df is None else df
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({"row": df["row"].to_numpy(), "material": df["material"].to_numpy(),
                        "group": df["group"].to_numpy(), "part": make_split(df).to_numpy()})
    out.to_csv(SPLIT_FILE, index=False)
    return out


def _parts() -> pd.Series:
    if not SPLIT_FILE.exists():
        save_split()
    s = pd.read_csv(SPLIT_FILE)
    df = _load()
    if not (np.array_equal(s["row"], df["row"]) and np.array_equal(s["group"], df["group"])):
        raise ValueError("split file does not match the data (row order or composition groups changed)")
    return s["part"]


def get_dev() -> tuple[pd.DataFrame, pd.DataFrame]:
    """TRAIN and VAL rows (features plus target and metadata). The test partition is never returned here."""
    df, part = load_clean(), _parts().to_numpy()
    return df[part == "train"].reset_index(drop=True), df[part == "val"].reset_index(drop=True)


def get_test(*, i_am_final_test: bool = False) -> pd.DataFrame:
    """Only q3_final_test.py may call this."""
    if not i_am_final_test:
        raise PermissionError("Q3 test partition is locked until the final evaluation")
    df, part = load_clean(), _parts().to_numpy()
    return df[part == "test"].reset_index(drop=True)


def xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[feature_names(df)], df[TARGET]
