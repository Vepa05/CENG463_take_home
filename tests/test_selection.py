"""Checks for the Q5 statistics helpers, the candidate builder, the MCDA scoring and the test-set guards."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src import final_test as ft
from src import q5_selection as q5
from src.evaluation import (OOFThresholdClassifier, bootstrap_metrics, bootstrap_weights, corrected_ttest,
                            weighted_auc, weighted_macro_f1)
from src.models import candidate_fingerprint, make_candidate


@pytest.fixture
def scores():
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, 300)
    prob = np.round(np.clip(0.3 * y + 0.7 * rng.random(300), 0, 1), 1)  # coarse -> many ties
    return y, prob, (prob >= 0.5).astype(int)


def test_weighted_metrics_match_sklearn_sample_weights(scores):
    y, prob, pred = scores
    W = next(bootstrap_weights(len(y), 25, seed=3))
    assert np.allclose(weighted_auc(W, y, prob), [roc_auc_score(y, prob, sample_weight=w) for w in W])
    assert np.allclose(weighted_macro_f1(W, y, pred),
                       [f1_score(y, pred, average="macro", sample_weight=w) for w in W])
    assert weighted_auc(np.ones((1, len(y))), y, prob)[0] == pytest.approx(roc_auc_score(y, prob))


def test_bootstrap_weights_are_resamples_and_reproducible():
    chunks = list(bootstrap_weights(50, 1200, seed=1))
    W = np.vstack(chunks)
    assert W.shape == (1200, 50) and np.all(W.sum(1) == 50) and np.all(W >= 0)
    assert np.array_equal(W, np.vstack(list(bootstrap_weights(50, 1200, seed=1))))


def test_paired_bootstrap_of_a_model_with_itself_is_exactly_zero(scores):
    y, prob, pred = scores
    bs = bootstrap_metrics(y, {"a": (pred, prob), "b": (pred.copy(), prob.copy())}, B=400)
    assert np.all(bs["a"]["Macro-F1"] - bs["b"]["Macro-F1"] == 0)
    assert np.all(bs["a"]["ROC-AUC"] - bs["b"]["ROC-AUC"] == 0)
    lo, hi = np.percentile(bs["a"]["Macro-F1"], [2.5, 97.5])
    assert lo <= f1_score(y, pred, average="macro") <= hi


def test_corrected_ttest_is_more_conservative_than_naive():
    d = np.random.default_rng(0).normal(0.005, 0.01, 25)
    res = corrected_ttest(d, n_train=4000, n_test=1000)
    assert res["p corrected"] > res["p naive"]
    assert res["t naive"] / res["t corrected"] == pytest.approx(np.sqrt((1 / 25 + 0.25) / (1 / 25)))


def test_make_candidate_applies_the_frozen_rule():
    lr = make_candidate({"model": "LR", "params": {"clf__C": 0.01, "clf__class_weight": "balanced"},
                         "rule": "oof threshold"})
    assert isinstance(lr, OOFThresholdClassifier)
    assert lr.estimator.get_params()["clf__class_weight"] is None  # threshold moving is the only intervention
    knn = make_candidate({"model": "kNN", "params": {"clf__n_neighbors": 9}, "rule": "undersample"})
    assert [n for n, _ in knn.steps] == ["pre", "sample", "clf"]
    rf = make_candidate({"model": "RF", "params": {"clf__max_depth": 12}, "rule": "grid best"})
    assert isinstance(rf, Pipeline) and rf.get_params()["clf__max_depth"] == 12
    with pytest.raises(ValueError):
        make_candidate({"model": "RF", "params": {}, "rule": "magic"})
    fp = candidate_fingerprint({"model": "LR", "params": {"clf__C": 0.01, "clf__class_weight": "balanced"},
                                "rule": "oof threshold"})
    assert fp["effective_params"]["clf__class_weight"] is None and fp["structure"].startswith("OOFThreshold")
    assert fp == json.loads(json.dumps(fp))  # survives the JSON round trip of the frozen file


def test_mcda_normalisation_respects_direction_and_ties():
    raw = pd.DataFrame({"performance": [0.70, 0.80, 0.75], "robustness": [0.01, 0.05, 0.03],
                        "interpretability": [5, 1, 3], "training cost": [0.0, 1.0, 0.5],
                        "inference cost": [0.0, 1.0, 1.0], "implementation complexity": [2, 4, 3]},
                       index=["a", "b", "c"])
    norm = q5.normalise(raw)
    assert norm.loc["b", "performance"] == 1 and norm.loc["a", "performance"] == 0
    assert norm.loc["a", "robustness"] == 1 and norm.loc["b", "robustness"] == 0  # smaller drop is better
    assert norm.loc["b", "inference cost"] == norm.loc["c", "inference cost"] == 0
    perf = raw["performance"]
    assert q5.winner(norm, {k: float(k == "performance") for k in raw}, perf) == "b"
    assert q5.winner(norm, {k: float(k == "interpretability") for k in raw}, perf) == "a"
    rank = q5.normalise(raw, "rank")
    assert rank["performance"].tolist() == [0.0, 1.0, 0.5]


def test_complexity_points_count_components():
    assert q5.complexity_points({"model": "LR", "rule": "oof threshold"})[0] == 2
    assert q5.complexity_points({"model": "kNN", "rule": "undersample"})[0] == 3
    assert q5.complexity_points({"model": "GB", "rule": "grid best"})[0] == 3


def _frozen_files(tmp_path):
    data, split = tmp_path / "data.csv", tmp_path / "split.csv"
    data.write_text("a,b\n1,2\n")
    split.write_text("id,part\n1,train\n")
    cands = [{"model": "LR", "params": {"clf__C": 0.01}, "rule": "oof threshold"}]
    cands = [{**c, "sha256": q5.spec_hash(c), "built": candidate_fingerprint(c)} for c in cands]
    from src.data import sha256_of
    import sklearn
    frozen = {"candidates": cands, "selected": "LR", "versions": {"scikit-learn": sklearn.__version__},
              "hashes": {"data": sha256_of(data), "split": sha256_of(split),
                         "candidates": hashlib.sha256(json.dumps(cands, sort_keys=True).encode()).hexdigest()}}
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(frozen))
    return path, data, split, frozen


def test_verify_frozen_detects_tampering(tmp_path, monkeypatch):
    path, data, split, frozen = _frozen_files(tmp_path)
    _, sha = ft.verify_frozen(path, data_file=data, split_file=split)
    assert sha == hashlib.sha256(path.read_bytes()).hexdigest()
    bad = json.loads(path.read_text())
    bad["candidates"][0]["params"]["clf__C"] = 1.0  # edited after freezing
    path.write_text(json.dumps(bad))
    with pytest.raises(RuntimeError, match="edited"):
        ft.verify_frozen(path, data_file=data, split_file=split)
    path.write_text(json.dumps(frozen))
    with monkeypatch.context() as m:  # the code that builds a candidate changed after freezing
        m.setattr(ft, "candidate_fingerprint", lambda c: {"structure": "changed"})
        with pytest.raises(RuntimeError, match="builds"):
            ft.verify_frozen(path, data_file=data, split_file=split)
    split.write_text("id,part\n1,test\n")  # split changed
    with pytest.raises(RuntimeError, match="split"):
        ft.verify_frozen(path, data_file=data, split_file=split)


def test_test_lock_allows_only_identical_reruns(tmp_path):
    lock = tmp_path / "lock.json"
    first = ft.take_lock("abc", lock)
    assert first["reruns"] == [] and lock.exists()
    assert len(ft.take_lock("abc", lock)["reruns"]) == 1
    with pytest.raises(PermissionError):
        ft.take_lock("different", lock)


@pytest.mark.skipif(not ft.FROZEN.exists(), reason="run python -m src.q5_selection first")
def test_saved_frozen_selection_still_verifies_and_matches_the_lock():
    _, sha = ft.verify_frozen()
    if ft.LOCK.exists():  # TEST was evaluated for exactly this frozen file
        assert json.loads(ft.LOCK.read_text())["frozen_sha256"] == sha
