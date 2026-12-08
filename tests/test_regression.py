"""Checks for the Q3 Superconductivity split, the composition groups and families, the cluster bootstrap and
the guards around the frozen Q3 candidates."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import q3_final_test as q3f
from src import q3_regression as q3
from src import superconductivity as sc
from src.data import sha256_of
from src.evaluation import bootstrap_regression, bootstrap_weights
from src.models import pipeline_fingerprint


def test_split_keeps_every_composition_in_one_partition_and_locks_test():
    split = pd.read_csv(sc.SPLIT_FILE)
    assert set(split["part"]) == {"train", "val", "test"}
    assert (split.groupby("group")["part"].nunique() == 1).all()  # no composition straddles two partitions
    tr, va = sc.get_dev()
    assert len(tr) + len(va) == int((split["part"] != "test").sum())
    assert not set(tr["group"]) & set(va["group"])
    with pytest.raises(PermissionError):
        sc.get_test()
    assert sc.feature_names(tr) == [c for c in tr.columns if c not in sc.META] and len(sc.feature_names(tr)) == 81


def test_composition_groups_merge_identical_feature_vectors_only():
    X = pd.DataFrame({"a": [1.0, 1.0, 1.0 + 1e-12, 2.0], "b": [0.5, 0.5, 0.5, 0.5]})
    g = sc.composition_groups(X)
    assert g[0] == g[1] == g[2] and g[3] != g[0]  # float noise below 8 decimals is absorbed


def test_family_rules_apply_in_order():
    E = pd.DataFrame(0, index=range(8), columns=["Cu", "O", "Fe", "As", "Se", "P", "Te", "S", "Mg", "B", "Nb"])
    E.loc[0, ["Cu", "O", "Fe", "As"]] = 1  # Cu and O win over Fe-As
    E.loc[1, ["Fe", "As"]] = 1
    E.loc[2, ["Mg", "B"]] = 1
    E.loc[3, ["Nb", "O"]] = 1
    E.loc[4, ["Nb"]] = 1
    E.loc[5, ["Nb", "B"]] = 1
    E.loc[6, ["Cu"]] = 1  # Cu without O is not a cuprate
    E.loc[7, ["O"]] = 1  # O2 is elemental, not an oxide
    assert list(sc.families(E)) == ["cuprate (Cu-O)", "iron-based", "Mg-B", "other oxide", "elemental", "other",
                                    "elemental", "elemental"]


def test_pooled_within_composition_sd():
    df = pd.DataFrame({"group": ["a", "a", "b", "c", "c", "c"], sc.TARGET: [1.0, 3.0, 10.0, 4.0, 6.0, 8.0]})
    assert q3.pooled_within_sd(df) == pytest.approx(np.sqrt((2 + 8) / 3))  # dof: (2-1) + (3-1)


def test_cluster_bootstrap_matches_weighted_sklearn_metrics():
    rng = np.random.default_rng(5)
    groups = np.repeat(np.arange(40), rng.integers(1, 5, 40))
    y = rng.normal(30, 10, len(groups))
    pred = y + rng.normal(0, 4, len(groups))
    bs = bootstrap_regression(y, {"m": pred, "same": pred.copy()}, groups, B=30, seed=11)
    Wg = next(bootstrap_weights(40, 30, seed=11))
    for b in range(5):
        w = Wg[b, groups]
        assert bs["m"]["MAE"][b] == pytest.approx(mean_absolute_error(y, pred, sample_weight=w))
        assert bs["m"]["RMSE"][b] == pytest.approx(np.sqrt(mean_squared_error(y, pred, sample_weight=w)))
        assert bs["m"]["R2"][b] == pytest.approx(r2_score(y, pred, sample_weight=w))
    assert np.all(bs["m"]["RMSE"] - bs["same"]["RMSE"] == 0)


def test_one_se_alpha_picks_the_largest_alpha_within_one_standard_error():
    alphas = [0.01, 0.1, 1.0, 10.0]
    gs = SimpleNamespace(cv_results_={"params": [{"reg__alpha": a} for a in alphas],
                                      "mean_test_rmse": -np.array([10.0, 9.9, 10.1, 12.0]),
                                      "std_test_rmse": np.array([0.5, 0.5, 0.5, 0.5])})
    assert q3.one_se_alpha(gs) == 1.0  # 10.1 <= 9.9 + 0.5 / sqrt(5); 12.0 is not


def _frozen_files(tmp_path):
    data, split = tmp_path / "data.zip", tmp_path / "split.csv"
    data.write_bytes(b"data")
    split.write_text("row,part\n0,train\n")
    cands = []
    for m, params in [("Ridge", {"reg__alpha": 1.0}), ("RF", {"reg__max_features": 0.33, "reg__min_samples_leaf": 3})]:
        c = {"model": m, "params": params}
        c["sha256"] = q3f.spec_hash(c)
        c["built"] = pipeline_fingerprint(q3.build(m, params), params.keys())
        cands.append(c)
    frozen = {"candidates": cands, "selected": "RF", "versions": {"scikit-learn": sklearn.__version__},
              "hashes": {"data": sha256_of(data), "split": sha256_of(split),
                         "candidates": hashlib.sha256(json.dumps(cands, sort_keys=True).encode()).hexdigest()}}
    path = tmp_path / "q3_frozen.json"
    path.write_text(json.dumps(frozen))
    return path, data, split, frozen


def test_q3_verify_frozen_detects_tampering(tmp_path, monkeypatch):
    path, data, split, frozen = _frozen_files(tmp_path)
    loaded, sha = q3f.verify_frozen(path, data_file=data, split_file=split)
    assert sha == hashlib.sha256(path.read_bytes()).hexdigest() and loaded["selected"] == "RF"
    bad = json.loads(path.read_text())
    bad["candidates"][0]["params"]["reg__alpha"] = 2.0
    path.write_text(json.dumps(bad))
    with pytest.raises(RuntimeError, match="edited"):
        q3f.verify_frozen(path, data_file=data, split_file=split)
    path.write_text(json.dumps(frozen))
    with monkeypatch.context() as m:  # the code that builds a candidate changed after freezing
        m.setattr(q3f, "pipeline_fingerprint", lambda pipe, keys: {"structure": "changed"})
        with pytest.raises(RuntimeError, match="builds"):
            q3f.verify_frozen(path, data_file=data, split_file=split)
    split.write_text("row,part\n0,test\n")
    with pytest.raises(RuntimeError, match="split"):
        q3f.verify_frozen(path, data_file=data, split_file=split)


@pytest.mark.skipif(not q3f.FROZEN.exists(), reason="run python -m src.q3_regression first")
def test_saved_q3_frozen_file_still_verifies_against_the_current_code():
    frozen, _ = q3f.verify_frozen()
    assert [c["model"] for c in frozen["candidates"]] == q3.MODELS
