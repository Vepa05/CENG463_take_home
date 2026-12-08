"""Checks for the shared evaluation code and the Q2 model variants."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_validate

from src import support2
from src.evaluation import (CV, OOFThresholdClassifier, best_threshold, bootstrap_ci, macro_f1_counts,
                            threshold_curve, wilson)
from src.models import build, make_variant


@pytest.fixture(scope="module")
def dev():
    if not support2.SPLIT_FILE.exists():
        support2.save_split(support2.load_clean())
    return support2.get_dev()


def test_vectorised_macro_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    prob = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    curve = threshold_curve(y, prob, thresholds=np.array([0.2, 0.5, 0.8]))
    for t, mf1 in zip(curve["threshold"], curve["Macro-F1"]):
        assert mf1 == pytest.approx(f1_score(y, prob >= t, average="macro"))
    assert macro_f1_counts(0, 0, 0, 10) == pytest.approx(0.5)  # no positives at all: F1(pos)=0


def test_oof_threshold_is_learned_from_training_rows_only(dev):
    X_tr, y_tr, X_va, _ = dev
    base = build("LR", {"clf__C": 0.01})
    est = OOFThresholdClassifier(base).fit(X_tr, y_tr)
    assert len(est.oof_prob_) == len(X_tr)
    assert est.threshold_ == best_threshold(y_tr, est.oof_prob_)
    pred = est.predict(X_va)
    assert np.array_equal(pred, (est.predict_proba(X_va)[:, 1] >= est.threshold_).astype(int))
    # works as a normal estimator inside an outer CV (nested estimate)
    res = cross_validate(OOFThresholdClassifier(base), X_tr, y_tr, cv=CV, scoring="f1_macro")
    assert len(res["test_score"]) == 5


def test_variants_switch_on_exactly_one_intervention(dev):
    tuned = {"clf__C": 0.01, "clf__class_weight": "balanced"}
    none = make_variant("LR", tuned, "none")
    assert none.get_params()["clf__class_weight"] is None
    assert make_variant("LR", tuned, "class weights").get_params()["clf__class_weight"] == "balanced"
    over = make_variant("LR", tuned, "oversample")
    assert over.get_params()["clf__class_weight"] is None
    assert make_variant("CategoricalNB", {}, "class weights").get_params()["clf__fit_prior"] is False
    with pytest.raises(ValueError):
        make_variant("kNN", {}, "class weights")
    # resampling happens in fit only: predictions cover every validation row exactly once
    X_tr, y_tr, X_va, _ = dev
    under = make_variant("kNN", {"clf__n_neighbors": 9}, "undersample").fit(X_tr, y_tr)
    assert under.predict(X_va).shape == (len(X_va),)


@pytest.mark.parametrize("strategy,n_bins", [("uniform", 20), ("quantile", 2)])
def test_categorical_nb_handles_unseen_and_missing(dev, strategy, n_bins):
    X_tr, y_tr, X_va, _ = dev
    m = build("CategoricalNB", {"pre__strategy": strategy, "pre__n_bins": n_bins}).fit(X_tr, y_tr)
    odd = X_va.head(4).copy()
    odd["dzgroup"] = "Unseen disease"
    odd.loc[odd.index[:2], support2.NUMERIC + support2.BINARY] = np.nan
    odd.loc[odd.index[2], "age"] = 1e6  # far outside the training range
    p = m.predict_proba(odd)
    assert p.shape == (4, 2) and np.isfinite(p).all()


def test_bootstrap_and_wilson_intervals_cover_the_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    prob = np.clip(0.35 * y + 0.65 * rng.random(400), 0, 1)
    pred = (prob >= 0.5).astype(int)
    ci = bootstrap_ci(y, pred, prob, B=300)
    point = f1_score(y, pred, average="macro")
    assert ci["Macro-F1 CI"][0] <= point <= ci["Macro-F1 CI"][1]
    lo, hi = wilson(30, 100)
    assert lo < 0.30 < hi and 0 <= lo and hi <= 1


def test_development_scripts_never_unlock_the_test_set():
    src = Path(__file__).resolve().parents[1] / "src"
    for script in ["q1_data_leakage.py", "q2_classifiers.py", "q4_trees_ensembles.py", "q5_selection.py",
                   "q3_regression.py"]:
        text = (src / script).read_text(encoding="utf-8")
        assert "i_am_final_test" not in text and "get_test(" not in text, script
    assert isinstance(pd.read_csv(support2.SPLIT_FILE), pd.DataFrame)
