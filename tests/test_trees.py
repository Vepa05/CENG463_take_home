"""Checks for the Q4 tree/ensemble pipelines and the analysis helpers in q4_trees_ensembles."""
import numpy as np
import pytest

from src import support2
from src.models import build
from src.q4_trees_ensembles import (_staged_proba, describe_path, grouped_impurity, grouped_permutation,
                                    tree_paths)

SMALL = {"DT": {"clf__max_depth": 4}, "RF": {"clf__n_estimators": 10},
         "AdaBoost": {"clf__n_estimators": 10}, "GB": {"clf__n_estimators": 10}}


@pytest.fixture(scope="module")
def dev():
    if not support2.SPLIT_FILE.exists():
        support2.save_split(support2.load_clean())
    return support2.get_dev()


@pytest.mark.parametrize("name", list(SMALL))
def test_tree_pipelines_handle_missing_unseen_and_extreme_values(dev, name):
    X_tr, y_tr, X_va, _ = dev
    m = build(name, SMALL[name]).fit(X_tr, y_tr)
    odd = X_va.head(4).copy()
    odd["dzgroup"] = "Unseen disease"
    odd.loc[odd.index[:2], support2.NUMERIC + support2.BINARY] = np.nan
    odd.loc[odd.index[2], "age"] = 1e6
    p = m.predict_proba(odd)
    assert p.shape == (4, 2) and np.isfinite(p).all()


def test_log_loss_criterion_grows_the_same_tree_as_entropy(dev):
    X_tr, y_tr, _, _ = dev
    trees = [build("DT", {"clf__criterion": c, "clf__max_depth": 6}).fit(X_tr, y_tr).named_steps["clf"].tree_
             for c in ("entropy", "log_loss")]
    assert np.array_equal(trees[0].feature, trees[1].feature)
    assert np.array_equal(trees[0].threshold, trees[1].threshold)


def test_describe_path_merges_conditions_into_readable_rules():
    cats = {"dzgroup": np.array(["ARF/MOSF w/Sepsis", "CHF", "COPD", "Coma"], dtype=object)}
    conds = [("aps", "<=", 60.0), ("missing_pafi", "<=", 0.5), ("aps", ">", 40.0),
             ("dzgroup", "<=", 1.5), ("dnr_at_entry", ">", 0.5)]
    assert describe_path(conds, cats) == ("40 < aps <= 60 AND pafi measured AND "
                                          "dzgroup in {ARF/MOSF w/Sepsis, CHF} AND dnr_at_entry = 1")
    # complement wording when fewer levels are excluded than kept; repeated splits intersect
    conds = [("dzgroup", ">", 0.5), ("dzgroup", "<=", 2.5), ("missing_pafi", ">", 0.5)]
    assert describe_path(conds, cats) == "dzgroup in {CHF, COPD} AND pafi missing"
    assert describe_path([("dzgroup", ">", 0.5)], cats) == "dzgroup not in {ARF/MOSF w/Sepsis}"


def test_tree_paths_partition_the_training_rows(dev):
    X_tr, y_tr, X_va, y_va = dev
    pipe = build("DT", {"clf__max_depth": 3, "clf__min_samples_leaf": 25}).fit(X_tr, y_tr)
    nodes, _ = tree_paths(pipe, X_tr, y_tr, X_va, y_va)
    leaves = nodes[nodes["leaf"] != ""]
    assert leaves["n train"].sum() == len(X_tr) and leaves["n val"].sum() == len(X_va)
    t = pipe.named_steps["clf"].tree_
    for node in np.where(t.children_left != -1)[0]:
        kids = nodes.loc[[t.children_left[node], t.children_right[node]], "n train"].sum()
        assert nodes.at[node, "n train"] == kids
    # the leaf a patient lands in must satisfy every clause of that leaf's rule (spot check: root split)
    assert nodes.at[0, "rule"] == "(all patients)" and nodes.at[0, "n train"] == len(X_tr)


def test_staged_forest_average_matches_predict_proba(dev):
    X_tr, y_tr, X_va, _ = dev
    pipe = build("RF", {"clf__n_estimators": 15}).fit(X_tr, y_tr)
    Z = pipe.named_steps["pre"].transform(X_va)
    k, last = list(_staged_proba(pipe.named_steps["clf"], Z))[-1]
    assert k == 15
    assert np.allclose(last, pipe.predict_proba(X_va)[:, 1])


def test_grouped_permutation_and_impurity(dev):
    X_tr, y_tr, X_va, y_va = dev
    stump = build("DT", {"clf__max_depth": 1}).fit(X_tr, y_tr)
    used = stump.named_steps["pre"].get_feature_names_out()[stump.named_steps["clf"].tree_.feature[0]]
    unused = next(f for f in support2.NUMERIC if f != used and f"missing_{f}" != used)
    assert grouped_permutation(stump, X_va, y_va, [unused], n_repeats=3) == (0.0, 0.0)
    feat = used.removeprefix("missing_")
    assert grouped_permutation(stump, X_va, y_va, [feat], n_repeats=3)[0] > 0
    imp = grouped_impurity(build("RF", {"clf__n_estimators": 10}).fit(X_tr, y_tr), support2.FEATURES)
    assert imp.sum() == pytest.approx(1.0) and (imp >= 0).all()
