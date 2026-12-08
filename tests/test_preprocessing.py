"""Leakage-safety and robustness checks for the SUPPORT2 preprocessing (Q1c)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src import support2
from src.preprocessing import FAMILIES, NBDiscretizer, build_preprocessor


@pytest.fixture(scope="module")
def dev():
    if not support2.SPLIT_FILE.exists():
        support2.save_split(support2.load_clean())
    return support2.get_dev()


def test_statistics_come_from_training_rows_only(dev):
    X_tr, _, X_va, _ = dev
    pre = build_preprocessor("linear").fit(X_tr)
    num = pre.named_transformers_["num"]
    assert num.named_steps["impute"].fill_["alb"] == pytest.approx(X_tr["alb"].median())
    assert num.named_steps["scale"].mean_[0] == pytest.approx(X_tr["age"].mean())
    # and they differ from what the full development set would give
    assert X_tr["alb"].median() != pd.concat([X_tr, X_va])["alb"].median() or \
        X_tr["age"].mean() != pd.concat([X_tr, X_va])["age"].mean()


@pytest.mark.parametrize("family", FAMILIES)
def test_unseen_categories_and_all_missing_rows_transform(dev, family):
    X_tr, _, X_va, _ = dev
    pre = build_preprocessor(family).fit(X_tr)
    odd = X_va.head(5).copy()
    odd["dzgroup"] = "Unseen disease"
    odd["ca"] = "unrecorded"
    odd.loc[odd.index[:2], support2.NUMERIC + support2.BINARY] = np.nan
    out = np.asarray(pre.transform(odd), dtype=float)
    assert out.shape == (5, np.asarray(pre.transform(X_va.head(1))).shape[1])
    assert not np.isnan(out).any()


def test_nb_codes_reserve_zero_for_missing_and_unknown(dev):
    X_tr, _, X_va, _ = dev
    d = NBDiscretizer(numeric=["age", "alb"], categorical=["dzgroup"], n_bins=4).fit(X_tr)
    probe = pd.DataFrame({"age": [np.nan, 50.0], "alb": [3.0, np.nan], "dzgroup": ["Unseen", "CHF"]})
    codes = d.transform(probe)
    assert codes[0, 0] == 0 and codes[1, 1] == 0 and codes[0, 2] == 0
    assert codes[1, 2] > 0
    assert d.transform(X_va).max(axis=0)[:2].max() <= 4


def test_preprocessing_is_refit_inside_each_cv_fold(dev):
    X_tr, y_tr, _, _ = dev
    pipe = Pipeline([("pre", build_preprocessor("linear")), ("clf", LogisticRegression(max_iter=2000))])
    res = cross_validate(pipe, X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                         return_estimator=True)
    fills = {round(e.named_steps["pre"].named_transformers_["num"].named_steps["scale"].mean_[0], 6)
             for e in res["estimator"]}
    assert len(fills) == 5  # five different training folds -> five different scaling means


def test_sensitive_attributes_are_not_model_inputs(dev):
    X_tr, _, X_va, _ = dev
    for col in support2.GROUP_COLS:
        assert col not in X_tr.columns and col not in X_va.columns
    groups = support2.get_groups("val")
    assert list(groups.index) == list(X_va.index)
    with pytest.raises(PermissionError):
        support2.get_groups("test")


def test_test_partition_is_locked_and_disjoint(dev):
    with pytest.raises(PermissionError):
        support2.get_test()
    X_tr, _, X_va, _ = dev
    X_te, _ = support2.get_test(i_am_final_test=True)
    assert not (set(X_tr.index) | set(X_va.index)) & set(X_te.index)
    assert len(X_tr) + len(X_va) + len(X_te) == 9105
