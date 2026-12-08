"""Leakage-safe preprocessing for SUPPORT2, one builder per model family.

Every statistic (medians, scaling moments, category lists, bin edges) is learned in `fit`, so when
the preprocessor sits inside a Pipeline it is re-learned on each CV training fold and never sees
validation or test rows.

| family          | numeric                                     | categorical                              |
|-----------------|---------------------------------------------|------------------------------------------|
| linear / knn    | impute (median or clinical normal) + missing | 'missing' level + one-hot, unknown ->    |
|                 | indicators + standardize                     | infrequent bucket                        |
| gaussian_nb     | same as linear (reference only)              | same as linear                           |
| categorical_nb  | bins learned on train, NaN -> own code 0     | train levels -> 1..K, NaN/unknown -> 0   |
| tree            | impute + missing indicators, no scaling      | 'missing' level + ordinal codes          |
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.support2 import BINARY, CATEGORICAL, NORMAL_FILL, NUMERIC

FAMILIES = ("linear", "knn", "gaussian_nb", "categorical_nb", "tree")


class ClinicalImputer(TransformerMixin, BaseEstimator):
    """Median imputation, optionally replacing listed labs with published normal values.

    Appends a 0/1 missing indicator for every column that had missing values during fit.
    """

    def __init__(self, strategy: str = "median", add_indicator: bool = True):
        self.strategy = strategy
        self.add_indicator = add_indicator

    def fit(self, X, y=None):
        X = pd.DataFrame(X).astype(float)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.fill_ = X.median()
        if self.strategy == "normal":
            for c, v in NORMAL_FILL.items():
                if c in self.fill_.index:
                    self.fill_[c] = v
        elif self.strategy != "median":
            raise ValueError(self.strategy)
        self.indicator_cols_ = [c for c in X.columns if X[c].isna().any()] if self.add_indicator else []
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.feature_names_in_).astype(float)
        out = X.fillna(self.fill_)
        if self.indicator_cols_:
            ind = X[self.indicator_cols_].isna().astype(float)
            ind.columns = [f"missing_{c}" for c in self.indicator_cols_]
            out = pd.concat([out, ind], axis=1)
        return out.to_numpy()

    def get_feature_names_out(self, input_features=None):
        return np.asarray(list(self.feature_names_in_) + [f"missing_{c}" for c in self.indicator_cols_],
                          dtype=object)


class NBDiscretizer(TransformerMixin, BaseEstimator):
    """Turn every column into small non-negative integer codes for CategoricalNB.

    Numeric: bin edges from training quantiles (or a uniform grid); codes 1..B.
    Categorical: training levels -> 1..K. Code 0 is reserved for missing *and* unseen levels, so the
    classifier never meets a code it has no slot for (alpha smoothing covers unseen code 0).
    """

    def __init__(self, numeric=None, categorical=None, n_bins: int = 5, strategy: str = "quantile"):
        self.numeric = numeric
        self.categorical = categorical
        self.n_bins = n_bins
        self.strategy = strategy

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.edges_ = {}
        for c in self.numeric:
            v = X[c].dropna().to_numpy(float)
            if self.strategy == "quantile":
                e = np.quantile(v, np.linspace(0, 1, self.n_bins + 1)[1:-1])
            elif self.strategy == "uniform":
                e = np.linspace(v.min(), v.max(), self.n_bins + 1)[1:-1]
            else:
                raise ValueError(self.strategy)
            self.edges_[c] = np.unique(e)
        self.levels_ = {c: {lv: i + 1 for i, lv in enumerate(sorted(X[c].dropna().astype(str).unique()))}
                        for c in self.categorical}
        self.feature_names_in_ = np.asarray(list(self.numeric) + list(self.categorical), dtype=object)
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        cols = []
        for c in self.numeric:
            v = X[c].to_numpy(float)
            code = 1 + np.searchsorted(self.edges_[c], v, side="right")
            cols.append(np.where(np.isnan(v), 0, code))
        for c in self.categorical:
            s = X[c]
            cols.append(s.map(lambda x, m=self.levels_[c]: 0 if pd.isna(x) else m.get(str(x), 0)).to_numpy())
        return np.column_stack(cols).astype(int)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def build_preprocessor(family: str, *, impute: str = "median", add_indicator: bool = True,
                       n_bins: int = 5, bin_strategy: str = "quantile",
                       numeric=None, binary=None, categorical=None):
    """Return an unfitted transformer for the given model family (see module docstring)."""
    numeric = list(NUMERIC if numeric is None else numeric)
    binary = list(BINARY if binary is None else binary)
    categorical = list(CATEGORICAL if categorical is None else categorical)
    num_all = numeric + binary

    if family in ("linear", "knn", "gaussian_nb"):
        num = Pipeline([("impute", ClinicalImputer(impute, add_indicator)), ("scale", StandardScaler())])
        cat = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                                                 sparse_output=False))])
        return ColumnTransformer([("num", num, num_all), ("cat", cat, categorical)],
                                 verbose_feature_names_out=False)
    if family == "categorical_nb":
        return NBDiscretizer(numeric=numeric, categorical=binary + categorical,
                             n_bins=n_bins, strategy=bin_strategy)
    if family == "tree":
        num = ClinicalImputer(impute, add_indicator)
        cat = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                        ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))])
        return ColumnTransformer([("num", num, num_all), ("cat", cat, categorical)],
                                 verbose_feature_names_out=False)
    raise ValueError(f"unknown family {family!r}; expected one of {FAMILIES}")


# Which transformation matters for which model family (Q1c table).
RELEVANCE = pd.DataFrame(
    [
        ["Imputation of numeric NaN", "required", "required", "not needed (NaN = own bin)",
         "used (AdaBoost/GB reject NaN)"],
        ["Missing-value indicators", "useful (MNAR signal)", "useful", "implicit (code 0)", "useful"],
        ["Standardization", "required (penalty scale)", "required (distances)", "not applicable", "irrelevant (split invariant)"],
        ["One-hot encoding", "required", "required", "not applicable", "optional (ordinal suffices)"],
        ["Discretization", "optional", "optional", "required for CategoricalNB", "irrelevant"],
        ["Unknown-category handling", "infrequent bucket", "infrequent bucket", "code 0", "code -1"],
    ],
    columns=["Transformation", "Logistic regression", "k-NN", "Categorical NB", "Trees / ensembles"],
)
