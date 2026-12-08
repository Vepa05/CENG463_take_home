"""Question 4: decision trees, bagging and boosting on SUPPORT2.

Same TRAIN/VAL split, the same 5 CV folds, the same selection metric (Macro-F1) and the same
leakage-safe preprocessing contract as Q2. The strongest non-tree model from Q2
(results/q2_finalized.json) is rebuilt here as the reference. The test partition is never touched.

Run: python -m src.q4_trees_ensembles
Outputs: results/tables/q4_*, results/figures/q4_*, results/q4_best_params.json,
         results/q4_finalized.json, results/q4_summary.json
"""
from __future__ import annotations

import json
import re
import textwrap
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgb
from matplotlib.lines import Line2D
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import plot_tree

from src import support2 as s2
from src.config import N_JOBS, RESULTS, SEED, TABLES
from src.evaluation import (CV, GRID_SCORING, SELECTION_METRIC, OOFThresholdClassifier, bootstrap_ci,
                            classification_metrics, macro_f1_counts)
from src.models import FIXED_SETTINGS, SEARCH_SPACES, build, grid_size, make_variant
from src.preprocessing import build_preprocessor
from src.reporting import AXIS, C, DIVERGING, INK, INK2, MODEL_COLORS, SEQ_BLUE, save_fig, save_table

TREES = ["DT", "RF", "AdaBoost", "GB"]
LABELS = {"DT": "Decision tree", "RF": "Random forest", "AdaBoost": "AdaBoost", "GB": "Gradient boosting",
          "LR": "Logistic regression (Q2 ref.)", "DT3": "Decision tree, depth 3"}
SEQ = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
N_MAX = 1000                                                   # longest ensemble in the staged curves
# checkpoints 1..1000 (log-spaced), plus every ensemble size used in the grids
STAGES = np.unique(np.r_[np.round(np.logspace(0, 3, 40)).astype(int), [50, 100, 200, 300, 400, 800]])
LR_CURVES = {"AdaBoost": [0.05, 0.1, 0.3, 0.5, 1.0], "GB": [0.01, 0.05, 0.1, 0.3, 1.0]}
RF_MAX_FEATURES = [1, 0.1, "sqrt", 0.25, 0.5, 0.75, 1.0]
PERM_REPEATS = 20
summary: dict = {}
_T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - _T0:6.0f}s] {msg}", flush=True)


# --------------------------------------------------------------------------------------------- helpers
def _fmt_params(params: dict) -> str:
    out = []
    for k, v in params.items():
        k = k.replace("clf__estimator__", "base.").replace("clf__", "")
        out.append(f"{k}={v}")
    return ", ".join(out)


def _lab(v):
    """Grid value as a label that survives a DataFrame (pandas turns None into NaN)."""
    return "None" if v is None else v


def _grid_frame(gs) -> pd.DataFrame:
    cvr = gs.cv_results_
    P = pd.DataFrame([{k: _lab(v) for k, v in p.items()} for p in cvr["params"]])
    P["cv"], P["cv_sd"] = cvr["mean_test_f1_macro"], cvr["std_test_f1_macro"]
    P["train"], P["auc"] = cvr["mean_train_f1_macro"], cvr["mean_test_roc_auc"]
    return P


def _mf1(y, pred) -> float:
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    return float(macro_f1_counts((pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum(), (~pred & ~y).sum()))


def _ci(v, lo, hi) -> str:
    return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def _base(est):
    """The fitted pipeline inside a (possibly threshold-wrapped) estimator."""
    return est.estimator_ if isinstance(est, OOFThresholdClassifier) else est


def _clf(est):
    return _base(est).steps[-1][1]


def _n_features_per_split(mf, p: int) -> int:
    """Number of candidate features per split, as scikit-learn resolves max_features."""
    if mf == "sqrt":
        return max(1, int(np.sqrt(p)))
    if isinstance(mf, float):
        return max(1, int(mf * p))
    return int(mf)


def grouped_impurity(pipe, features) -> pd.Series:
    """Impurity importance per original feature: a column's share plus its missing indicator's."""
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    imp = pd.Series(clf.feature_importances_, index=pre.get_feature_names_out())
    return pd.Series({f: imp.get(f, 0.0) + imp.get(f"missing_{f}", 0.0) for f in features})


def grouped_permutation(est, X, y, cols, *, n_repeats: int = PERM_REPEATS, seed: int = SEED):
    """Drop in ROC-AUC when the columns in `cols` are shuffled together (one shared row permutation),
    which keeps their mutual correlation but breaks their link to the outcome."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    base = roc_auc_score(y, est.predict_proba(X)[:, 1])
    drops = []
    for _ in range(n_repeats):
        idx = rng.permutation(len(X))
        Xp = X.copy()
        for c in cols:
            Xp[c] = X[c].to_numpy()[idx]
        drops.append(base - roc_auc_score(y, est.predict_proba(Xp)[:, 1]))
    return float(np.mean(drops)), float(np.std(drops))


# --------------------------------------------------------------------------------------------- a: tuning
def tune(X_tr, y_tr) -> dict:
    searches, rows, space_rows = {}, [], []
    for name in TREES:
        gs = GridSearchCV(build(name), SEARCH_SPACES[name], scoring=GRID_SCORING, refit=SELECTION_METRIC,
                          cv=CV, n_jobs=N_JOBS, return_train_score=True)
        t0 = time.time()
        gs.fit(X_tr, y_tr)
        wall = time.time() - t0
        log(f"grid {name}: {grid_size(name)} configs in {wall:.0f}s, best CV Macro-F1 {gs.best_score_:.4f}")
        cvr = pd.DataFrame(gs.cv_results_)
        keep = ["params"] + [c for c in cvr.columns if c.startswith(("mean_", "std_", "rank_"))]
        raw = cvr[keep].copy()
        raw["params"] = raw["params"].map(_fmt_params)
        raw.to_csv(TABLES / f"q4_cv_results_{name}.csv", index=False)
        searches[name] = gs
        b = gs.best_index_
        rows.append({
            "model": LABELS[name], "configs": grid_size(name), "best configuration": _fmt_params(gs.best_params_),
            "CV Macro-F1": cvr.loc[b, "mean_test_f1_macro"], "sd": cvr.loc[b, "std_test_f1_macro"],
            "train Macro-F1": cvr.loc[b, "mean_train_f1_macro"], "CV ROC-AUC": cvr.loc[b, "mean_test_roc_auc"],
            "CV PR-AUC": cvr.loc[b, "mean_test_average_precision"], "search time (s)": wall})
        for k, v in SEARCH_SPACES[name].items():
            space_rows.append({"model": LABELS[name], "hyperparameter": _fmt_params({k: ""}).rstrip("="),
                               "values": ", ".join(map(str, v))})
        space_rows.append({"model": LABELS[name], "hyperparameter": "(fixed)", "values": FIXED_SETTINGS[name]})
    save_table(pd.DataFrame(space_rows), "q4_search_spaces")
    best = pd.DataFrame(rows)
    save_table(best, "q4_best_params", precision=3)
    summary["tuning"] = best.round(4).to_dict(orient="records")
    (RESULTS / "q4_best_params.json").write_text(json.dumps({n: searches[n].best_params_ for n in TREES}, indent=2))
    return searches


# --------------------------------------------------------------------------------------------- b: single tree
def _depth_lab(d) -> str:
    return "full" if d in (None, "None") else str(d)


def dt_analysis(gs, X_tr, y_tr) -> None:
    P = _grid_frame(gs)
    best = gs.best_params_
    depths = SEARCH_SPACES["DT"]["clf__max_depth"]
    alphas = SEARCH_SPACES["DT"]["clf__ccp_alpha"]
    msls = SEARCH_SPACES["DT"]["clf__min_samples_leaf"]

    # criterion comparison: best configuration per criterion (gini, entropy from the grid)
    rows = []
    for crit in ["gini", "entropy"]:
        sub = P[P["clf__criterion"] == crit]
        i = sub["cv"].idxmax()
        params = gs.cv_results_["params"][i]
        tree = build("DT", params).fit(X_tr, y_tr).named_steps["clf"]
        rows.append({"criterion": crit,
                     "best configuration": _fmt_params({k: v for k, v in params.items() if k != "clf__criterion"}),
                     "CV Macro-F1": sub.at[i, "cv"], "sd": sub.at[i, "cv_sd"], "train Macro-F1": sub.at[i, "train"],
                     "CV ROC-AUC": sub.at[i, "auc"], "leaves": tree.get_n_leaves(), "depth": tree.get_depth()})
    # log_loss: rerun the best entropy configuration at every depth with criterion="log_loss"
    ll_cv, same_tree = [], []
    for d in depths:
        sub = P[(P["clf__criterion"] == "entropy") & (P["clf__max_depth"] == _lab(d))]
        p_ent = gs.cv_results_["params"][sub["cv"].idxmax()]
        p_ll = {**p_ent, "clf__criterion": "log_loss"}
        res = cross_validate(build("DT", p_ll), X_tr, y_tr, cv=CV, scoring={"f1": "f1_macro", "auc": "roc_auc"},
                             n_jobs=N_JOBS, return_train_score=True)
        ll_cv.append(res)
        t_e = build("DT", p_ent).fit(X_tr, y_tr).named_steps["clf"].tree_
        t_l = build("DT", p_ll).fit(X_tr, y_tr).named_steps["clf"].tree_
        same_tree.append(bool(np.array_equal(t_e.feature, t_l.feature) and np.array_equal(t_e.threshold, t_l.threshold)))
    ll_f1 = np.array([r["test_f1"].mean() for r in ll_cv])
    ent_f1 = np.array([P[(P["clf__criterion"] == "entropy") & (P["clf__max_depth"] == _lab(d))]["cv"].max()
                       for d in depths])
    j = int(np.argmax(ll_f1))
    sub = P[(P["clf__criterion"] == "entropy") & (P["clf__max_depth"] == _lab(depths[j]))]
    p_ll = {**gs.cv_results_["params"][sub["cv"].idxmax()], "clf__criterion": "log_loss"}
    tree = build("DT", p_ll).fit(X_tr, y_tr).named_steps["clf"]
    rows.append({"criterion": "log_loss",
                 "best configuration": _fmt_params({k: v for k, v in p_ll.items() if k != "clf__criterion"})
                 + " (entropy-best settings rerun)",
                 "CV Macro-F1": ll_f1[j], "sd": ll_cv[j]["test_f1"].std(), "train Macro-F1": ll_cv[j]["train_f1"].mean(),
                 "CV ROC-AUC": ll_cv[j]["test_auc"].mean(), "leaves": tree.get_n_leaves(), "depth": tree.get_depth()})
    crit_tab = pd.DataFrame(rows)
    save_table(crit_tab, "q4_dt_criteria", precision=3)
    key = [c for c in P.columns if c.startswith("clf__") and c != "clf__criterion"]
    by = {c: P[P["clf__criterion"] == c].set_index(key)["cv"] for c in ["gini", "entropy"]}
    gini_vs_ent = (by["gini"] - by["entropy"].reindex(by["gini"].index)).abs()
    summary["dt_criteria"] = {
        "table": crit_tab.round(4).to_dict(orient="records"),
        "log_loss_vs_entropy_max_abs_cv_diff": float(np.abs(ll_f1 - ent_f1).max()),
        "log_loss_vs_entropy_identical_trees": f"{sum(same_tree)}/{len(same_tree)}",
        "gini_vs_entropy_mean_abs_cv_diff": float(gini_vs_ent.mean()),
        "gini_vs_entropy_max_abs_cv_diff": float(gini_vs_ent.max()),
        "gini_vs_entropy_share_of_configs_differing": float((gini_vs_ent > 1e-12).mean())}

    crit_b, cw_b = best["clf__criterion"], _lab(best["clf__class_weight"])
    msl_b, ccp_b = best["clf__min_samples_leaf"], best["clf__ccp_alpha"]
    base = (P["clf__criterion"] == crit_b) & (P["clf__class_weight"] == cw_b)
    xs = np.arange(len(depths))
    xl = [_depth_lab(d) for d in depths]
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.6))

    # (a) criterion: best CV Macro-F1 at each depth (all other hyperparameters free)
    ax = axes[0, 0]
    for crit, col in [("gini", C[0]), ("entropy", C[1])]:
        y = [P[(P["clf__criterion"] == crit) & (P["clf__max_depth"] == _lab(d))]["cv"].max() for d in depths]
        ax.plot(xs, y, color=col, marker="o", ms=4, label=crit)
    ax.plot(xs, ll_f1, color=C[2], ls="none", marker="x", ms=7, mew=1.5,
            label="log_loss (entropy-best settings rerun)")
    ax.set_xticks(xs, xl)
    ax.set(xlabel="max_depth", ylabel="best CV Macro-F1", title="(a) Split criterion (best over other settings)")
    ax.legend(loc="lower right")

    # (b) depth: unregularized vs tuned leaf size / pruning, train vs held-out folds
    ax = axes[0, 1]
    for (msl, ccp), col, lab in [((1, 0.0), INK2, "min_samples_leaf=1, ccp_alpha=0"),
                                 ((msl_b, ccp_b), C[3], f"tuned: min_samples_leaf={msl_b}, ccp_alpha={ccp_b:g}")]:
        sub = P[base & (P["clf__min_samples_leaf"] == msl) & (P["clf__ccp_alpha"] == ccp)]
        sub = sub.set_index("clf__max_depth").reindex([_lab(d) for d in depths])
        ax.plot(xs, sub["train"], color=col, ls=":", marker="s", ms=3.5, label=f"{lab}: training folds")
        ax.plot(xs, sub["cv"], color=col, ls="-", marker="o", ms=4, label=f"{lab}: held-out folds")
    ax.set_xticks(xs, xl)
    ax.set_ylim(0.4, 1.02)
    ax.set(xlabel="max_depth", ylabel="Macro-F1", title=f"(b) Depth: training vs CV ({crit_b}, class_weight={cw_b})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)

    # (c) cost-complexity pruning on a fully grown tree; leaf counts from the TRAIN refit
    ax = axes[1, 0]
    sub = P[base & (P["clf__max_depth"] == "None") & (P["clf__min_samples_leaf"] == 1)]
    sub = sub.set_index("clf__ccp_alpha").reindex(alphas)
    xa = np.arange(len(alphas))
    ax.plot(xa, sub["train"], color=INK2, ls=":", marker="s", ms=3.5, label="training folds")
    ax.plot(xa, sub["cv"], color=INK2, ls="-", marker="o", ms=4, label="held-out folds")
    leaves = []
    for a in alphas:
        t = build("DT", {**best, "clf__max_depth": None, "clf__min_samples_leaf": 1, "clf__ccp_alpha": a})
        leaves.append(t.fit(X_tr, y_tr).named_steps["clf"].get_n_leaves())
    for x, (yv, nl) in enumerate(zip(sub["cv"], leaves)):
        ax.annotate(f"{nl}", (x, yv), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7,
                    color=INK2)
    ax.set_xticks(xa, [f"{a:g}" for a in alphas])
    ax.set_ylim(0.4, 1.02)
    ax.set(xlabel="ccp_alpha (numbers under points: leaves after pruning)", ylabel="Macro-F1",
           title="(c) Cost-complexity pruning of a fully grown tree")
    ax.legend(loc="lower left")
    summary["dt_pruning_leaves"] = dict(zip([f"{a:g}" for a in alphas], leaves))

    # (d) depth x min_samples_leaf, best over ccp_alpha
    ax = axes[1, 1]
    M = (P[base].groupby(["clf__max_depth", "clf__min_samples_leaf"], sort=False)["cv"].max().unstack()
         .reindex(index=[_lab(d) for d in depths], columns=msls))
    vmax = M.to_numpy().max()
    vmin = vmax - 0.06
    im = ax.imshow(np.clip(M.to_numpy(), vmin, vmax), cmap=SEQ, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.iat[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7,
                    color="white" if (v - vmin) / (vmax - vmin) > 0.55 else INK)
            if M.index[i] == _lab(best["clf__max_depth"]) and M.columns[j] == msl_b:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.6))
    ax.set_xticks(range(M.shape[1]), M.columns)
    ax.set_yticks(range(M.shape[0]), [_depth_lab(d) for d in M.index])
    ax.grid(False)
    ax.set(xlabel="min_samples_leaf", ylabel="max_depth", title="(d) Best CV Macro-F1 over ccp_alpha")
    cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02)
    cb.set_label(f"CV Macro-F1 (< {vmin:.3f} clipped)", color=INK2)
    cb.outline.set_visible(False)
    fig.tight_layout(h_pad=2.0, w_pad=2.0)
    save_fig(fig, "q4_dt_tuning")


def _clause(name: str, op: str, thr: float, cats: dict) -> tuple:
    """One raw split condition as (feature, kind, value) in original units."""
    if name in cats:
        levels = list(cats[name])
        k = int(np.floor(thr)) + 1  # ordinal codes 0..k-1 go left (unknown = -1 also goes left)
        return name, "set", set(levels[:k]) if op == "<=" else set(levels[k:])
    if name.startswith("missing_"):
        return name[len("missing_"):], "missing", op == ">"
    if name in s2.BINARY:
        return name, "eq", 0 if op == "<=" else 1
    return name, op, float(thr)


def describe_path(conds: list, cats: dict) -> str:
    """Merge the raw split conditions along one root-to-node path into readable clauses."""
    state, order = {}, []
    for name, op, thr in conds:
        f, kind, val = _clause(name, op, thr, cats)
        key = (f, "missing" if kind == "missing" else "value")
        if key not in state:
            order.append(key)
            state[key] = {"lo": -np.inf, "hi": np.inf} if kind in ("<=", ">") else {}
        st = state[key]
        if kind == "<=":
            st["hi"] = min(st["hi"], val)
        elif kind == ">":
            st["lo"] = max(st["lo"], val)
        elif kind == "set":
            st["set"] = st.get("set", set(cats[f])) & val
        else:
            st[kind] = val
    parts = []
    for f, what in order:
        st = state[(f, what)]
        if what == "missing":
            parts.append(f"{f} missing" if st["missing"] else f"{f} measured")
        elif "set" in st:
            allowed = [lv for lv in cats[f] if lv in st["set"]]
            rest = [lv for lv in cats[f] if lv not in st["set"]]
            parts.append(f"{f} in {{{', '.join(allowed)}}}" if len(allowed) <= len(rest)
                         else f"{f} not in {{{', '.join(rest)}}}")
        elif "eq" in st:
            parts.append(f"{f} = {st['eq']}")
        else:
            lo, hi = st["lo"], st["hi"]
            if np.isfinite(lo) and np.isfinite(hi):
                parts.append(f"{lo:.4g} < {f} <= {hi:.4g}")
            elif np.isfinite(hi):
                parts.append(f"{f} <= {hi:.4g}")
            else:
                parts.append(f"{f} > {lo:.4g}")
    return " AND ".join(parts)


def tree_paths(pipe, X_tr, y_tr, X_va, y_va) -> tuple[pd.DataFrame, dict]:
    """Rule, TRAIN and VAL support/mortality for every node of a fitted tree pipeline."""
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    names = list(pre.get_feature_names_out())
    cats = dict(zip(s2.CATEGORICAL, pre.named_transformers_["cat"].named_steps["ordinal"].categories_))
    t = clf.tree_
    conds = {}

    def walk(node, path):
        conds[node] = path
        if t.children_left[node] != -1:
            f, thr = names[t.feature[node]], t.threshold[node]
            walk(t.children_left[node], path + [(f, "<=", thr)])
            walk(t.children_right[node], path + [(f, ">", thr)])

    walk(0, [])
    stats = {}
    for part, X, y in [("train", X_tr, y_tr), ("val", X_va, y_va)]:
        dp = clf.decision_path(pre.transform(X))
        y = np.asarray(y)
        stats[part] = (np.asarray(dp.sum(0)).ravel(), np.asarray(dp[y == 1].sum(0)).ravel())
    rows = []
    leaf_no = 0
    for node in range(t.node_count):
        is_leaf = t.children_left[node] == -1
        if is_leaf:
            leaf_no += 1
        n_tr, d_tr = stats["train"][0][node], stats["train"][1][node]
        n_va, d_va = stats["val"][0][node], stats["val"][1][node]
        rows.append({"node": node, "leaf": f"L{leaf_no}" if is_leaf else "", "depth": len(conds[node]),
                     "rule": describe_path(conds[node], cats) or "(all patients)",
                     "split": describe_path([(names[t.feature[node]], "<=", t.threshold[node])], cats)
                     if not is_leaf else "",
                     "n train": int(n_tr), "% died train": 100 * d_tr / n_tr if n_tr else np.nan,
                     "n val": int(n_va), "% died val": 100 * d_va / n_va if n_va else np.nan,
                     "predicts": "died" if t.value[node][0].argmax() == 1 else "survived"})
    return pd.DataFrame(rows), cats


def small_tree(gs, X_tr, y_tr, X_va, y_va) -> dict:
    """Depth-3 tree with the tuned criterion, class weighting and leaf size: plot + decision paths."""
    params = {**gs.best_params_, "clf__max_depth": 3, "clf__ccp_alpha": 0.0}
    pipe = build("DT", params).fit(X_tr, y_tr)
    nodes, _ = tree_paths(pipe, X_tr, y_tr, X_va, y_va)
    leaves = nodes[nodes["leaf"] != ""].copy()
    save_table(leaves[["leaf", "rule", "n train", "% died train", "n val", "% died val", "predicts"]],
               "q4_tree_paths", precision=1)

    prev = float(np.mean(y_tr))
    balanced = params.get("clf__class_weight") == "balanced"
    mid = prev if balanced else 0.5  # death rate at which a leaf flips its predicted class
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING)
    norm = TwoSlopeNorm(vmin=0.0, vcenter=mid, vmax=1.0)

    clf = pipe.named_steps["clf"]
    fig, ax = plt.subplots(figsize=(13.5, 6.4))
    anns = plot_tree(clf, ax=ax, node_ids=True, impurity=False, rounded=True, fontsize=7,
                     feature_names=list(pipe.named_steps["pre"].get_feature_names_out()))
    for ann in anns:
        m = re.search(r"node #(\d+)", ann.get_text())
        if m is None:
            continue
        r = nodes.loc[int(m.group(1))]
        if r["leaf"]:
            val = f"died {r['% died val']:.0f}%" if r["n val"] else "no patients"
            text = (f"{r['leaf']}: n={r['n train']}, died {r['% died train']:.0f}%\n"
                    f"predicts {r['predicts']}\nVAL: n={r['n val']}, {val}")
        else:
            text = f"{textwrap.fill(r['split'], 34)}\nn={r['n train']}, died {r['% died train']:.0f}%"
        ann.set_text(text)
        rgb = np.array(to_rgb(cmap(norm(r["% died train"] / 100))))
        box = ann.get_bbox_patch()
        box.set_facecolor(0.45 * rgb + 0.55)  # lightened so black text stays readable
        box.set_edgecolor(AXIS)
    ax.set_title(f"Depth-3 decision tree fit on TRAIN ({params['clf__criterion']}, "
                 f"class_weight={params['clf__class_weight']}, min_samples_leaf={params['clf__min_samples_leaf']})\n"
                 f"Box color = TRAIN death rate: blue low, red high, gray = {100 * mid:.0f}% (where the predicted "
                 f"class flips). Numeric splits act on median-imputed values.", fontsize=9, loc="left")
    save_fig(fig, "q4_small_tree")
    summary["small_tree"] = {"params": {k: _lab(v) for k, v in params.items()},
                             "leaves": leaves.drop(columns=["node", "split"]).round(1).to_dict(orient="records")}
    return params


# --------------------------------------------------------------------------------------------- c: random forest
def rf_analysis(gs, X_tr, y_tr, X_va, y_va) -> None:
    P = _grid_frame(gs)
    best = gs.best_params_
    pre = build_preprocessor("tree").fit(X_tr)
    Ztr, Zva = pre.transform(X_tr), pre.transform(X_va)
    ytr, yva = np.asarray(y_tr), np.asarray(y_va)
    p = Ztr.shape[1]
    proto = clone(gs.best_estimator_.named_steps["clf"])

    # number of trees: OOB (warm start reuses the same trees), training rows, VAL
    rf = clone(proto).set_params(warm_start=True, oob_score=True, n_jobs=N_JOBS)
    oob = []
    for k in [k for k in (10, 20, 50, 100, 200, 300, 500) if k < N_MAX] + [N_MAX]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # a few rows have no OOB vote at 10 trees
            rf.set_params(n_estimators=k).fit(Ztr, ytr)
        d = rf.oob_decision_function_[:, 1]
        ok = ~np.isnan(d)
        oob.append({"trees": k, "OOB Macro-F1": _mf1(ytr[ok], d[ok] >= 0.5),
                    "OOB ROC-AUC": roc_auc_score(ytr[ok], d[ok]), "rows with OOB vote %": 100 * ok.mean()})
    oob = pd.DataFrame(oob)
    Pva = np.stack([t.predict_proba(Zva)[:, 1] for t in rf.estimators_])
    Ptr = np.stack([t.predict_proba(Ztr)[:, 1] for t in rf.estimators_])
    ks = np.arange(1, len(rf.estimators_) + 1)[:, None]
    cum_va, cum_tr = np.cumsum(Pva, 0) / ks, np.cumsum(Ptr, 0) / ks
    curve = pd.DataFrame({"trees": STAGES,
                          "train Macro-F1": [_mf1(ytr, cum_tr[k - 1] >= 0.5) for k in STAGES],
                          "VAL Macro-F1": [_mf1(yva, cum_va[k - 1] >= 0.5) for k in STAGES],
                          "VAL ROC-AUC": [roc_auc_score(yva, cum_va[k - 1]) for k in STAGES]})
    n_tuned = proto.get_params()["n_estimators"]
    oob_tab = oob.merge(curve, on="trees", how="left")
    save_table(oob_tab, "q4_rf_oob", precision=3)
    summary["rf_trees"] = {"tuned_n_estimators": n_tuned,
                           "grid_cv_macro_f1": float(gs.best_score_),
                           "table": oob_tab.round(4).to_dict(orient="records")}

    # randomized feature selection: tree correlation and strength vs max_features (other settings tuned)
    corr_rows = []
    for mf in RF_MAX_FEATURES:
        f = clone(proto).set_params(max_features=mf, n_estimators=200, n_jobs=N_JOBS).fit(Ztr, ytr)
        Pt = np.stack([t.predict_proba(Zva)[:, 1] for t in f.estimators_])
        H = Pt >= 0.5
        margin = np.where(H == yva.astype(bool), 1.0, -1.0)  # Breiman's raw margin per tree and patient
        iu = np.triu_indices(len(Pt), 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            rho_p = np.nanmean(np.corrcoef(Pt)[iu])
            rho_m = np.nanmean(np.corrcoef(margin)[iu])
        single_f1 = np.array([_mf1(yva, h) for h in H])
        single_auc = np.array([roc_auc_score(yva, q) for q in Pt])
        forest = Pt.mean(0)
        forest_tr = f.predict_proba(Ztr)[:, 1]
        corr_rows.append({
            "max_features": str(mf), "features per split": _n_features_per_split(mf, p),
            "corr. of tree P(died)": rho_p, "corr. of tree margins": rho_m,
            "strength s": float(margin.mean()),
            "single tree VAL Macro-F1": single_f1.mean(), "single tree sd": single_f1.std(),
            "single tree VAL ROC-AUC": single_auc.mean(),
            "forest VAL Macro-F1": _mf1(yva, forest >= 0.5), "forest VAL ROC-AUC": roc_auc_score(yva, forest),
            "forest train Macro-F1": _mf1(ytr, forest_tr >= 0.5)})
    corr = pd.DataFrame(corr_rows).sort_values("features per split").reset_index(drop=True)
    save_table(corr, "q4_rf_correlation", precision=3)
    summary["rf_correlation"] = corr.round(4).to_dict(orient="records")

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.8))
    # (a) depth x max_features, training vs held-out folds (best leaf size and class weighting)
    ax = axes[0, 0]
    depths = SEARCH_SPACES["RF"]["clf__max_depth"]
    xs = np.arange(len(depths))
    base = ((P["clf__min_samples_leaf"] == best["clf__min_samples_leaf"])
            & (P["clf__class_weight"] == _lab(best["clf__class_weight"])))
    for mf, col in [("sqrt", C[0]), (0.5, C[1]), (1.0, C[2])]:
        sub = P[base & (P["clf__max_features"] == mf)].set_index("clf__max_depth").reindex([_lab(d) for d in depths])
        lab = "1.0 = bagging" if mf == 1.0 else str(mf)
        ax.plot(xs, sub["train"], color=col, ls=":", marker="s", ms=3.5, label=f"max_features={lab}: training folds")
        ax.plot(xs, sub["cv"], color=col, ls="-", marker="o", ms=4, label=f"max_features={lab}: held-out folds")
    ax.set_xticks(xs, [_depth_lab(d) for d in depths])
    ax.set(xlabel="max_depth", ylabel="Macro-F1",
           title=f"(a) Depth x max_features (min_samples_leaf={best['clf__min_samples_leaf']})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.5)

    # (b) number of trees
    ax = axes[0, 1]
    ax.plot(curve["trees"], curve["train Macro-F1"], color=C[0], ls=":", label="training rows (in-sample)")
    ax.plot(oob["trees"], oob["OOB Macro-F1"], color=C[1], ls="--", marker="o", ms=4, label="out-of-bag (TRAIN)")
    ax.plot(curve["trees"], curve["VAL Macro-F1"], color=C[2], ls="-", label="validation")
    ax.axvline(n_tuned, color=AXIS, lw=1, ls=":")
    ax.text(n_tuned, 0.02, f" {n_tuned} trees (used)", transform=ax.get_xaxis_transform(), fontsize=7.5, color=INK2)
    ax.set_xscale("log")
    ax.set(xlabel="number of trees (log scale)", ylabel="Macro-F1", title="(b) Number of trees (tuned forest)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.5)

    # (c) tree correlation vs features tried per split
    ax = axes[1, 0]
    xf = corr["features per split"]
    ax.plot(xf, corr["corr. of tree P(died)"], color=C[0], marker="o", ms=4, label="correlation of tree P(died)")
    ax.plot(xf, corr["corr. of tree margins"], color=C[1], marker="o", ms=4,
            label="correlation of tree margins (Breiman)")
    for x, mf in zip(xf, corr["max_features"]):
        ax.annotate(mf, (x, 0.02), xycoords=("data", "axes fraction"), ha="center", fontsize=7, color=INK2)
    ax.set_xscale("log")
    ax.set_xticks(xf, [str(v) for v in xf])
    ax.minorticks_off()
    ax.set_ylim(0, 1)
    ax.set(xlabel=f"features tried per split (of p = {p}; log scale)", ylabel="mean pairwise correlation (VAL)",
           title="(c) Randomized feature selection decorrelates trees")
    ax.legend(loc="upper left")

    # (d) single tree vs forest
    ax = axes[1, 1]
    ax.fill_between(xf, corr["single tree VAL Macro-F1"] - corr["single tree sd"],
                    corr["single tree VAL Macro-F1"] + corr["single tree sd"], color=C[3], alpha=0.18, lw=0)
    ax.plot(xf, corr["single tree VAL Macro-F1"], color=C[3], marker="o", ms=4, label="single tree (mean, +/- 1 sd)")
    ax.plot(xf, corr["forest VAL Macro-F1"], color=MODEL_COLORS["RF"], marker="o", ms=4, label="forest of 200 trees")
    ax.plot(xf, corr["forest train Macro-F1"], color=MODEL_COLORS["RF"], ls=":", marker="s", ms=3.5,
            label="forest, training rows")
    ax.set_xscale("log")
    ax.set_xticks(xf, [str(v) for v in xf])
    ax.minorticks_off()
    ax.set(xlabel=f"features tried per split (of p = {p}; log scale)", ylabel="Macro-F1",
           title="(d) Single tree vs forest (validation)")
    ax.legend(loc="lower right")
    fig.tight_layout(h_pad=2.2, w_pad=2.0)
    save_fig(fig, "q4_rf")


# --------------------------------------------------------------------------------------------- d: boosting
def _staged_proba(clf, Z):
    """(k, P(died) of the first k learners) for k = 1..n; a forest averages its first k trees."""
    if isinstance(clf, RandomForestClassifier):
        s = np.zeros(len(Z))
        for k, t in enumerate(clf.estimators_, 1):
            s += t.predict_proba(Z)[:, 1]
            yield k, s / k
    else:
        for k, pr in enumerate(clf.staged_predict_proba(Z), 1):
            yield k, pr[:, 1]


def _staged_task(name, lr, params, X, y, fold, tr_idx, te_idx) -> list:
    pipe = build(name, {**params, "clf__n_estimators": N_MAX})
    y = np.asarray(y)
    Xa, ya, Xb, yb = X.iloc[tr_idx], y[tr_idx], X.iloc[te_idx], y[te_idx]
    pipe.fit(Xa, ya)
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    keep, rows = set(STAGES.tolist()), []
    for split, Xs, ys in [("train", Xa, ya), ("held-out", Xb, yb)]:
        for k, pr in _staged_proba(clf, pre.transform(Xs)):
            if k in keep:
                rows.append({"model": name, "lr": lr, "fold": fold, "split": split, "stage": k,
                             "Macro-F1": _mf1(ys, pr >= 0.5), "ROC-AUC": roc_auc_score(ys, pr)})
    return rows


def staged_curves(searches, X_tr, y_tr) -> pd.DataFrame:
    """CV performance after every k learners (k = 1..1000), same 5 folds as the grid search."""
    folds = list(CV.split(X_tr, y_tr))
    jobs = []
    for name in ["GB", "AdaBoost"]:  # slowest first for load balance
        for lr in LR_CURVES[name]:
            jobs.append((name, lr, {**searches[name].best_params_, "clf__learning_rate": lr}))
    jobs.append(("RF", np.nan, searches["RF"].best_params_))
    rows = Parallel(n_jobs=N_JOBS)(delayed(_staged_task)(name, lr, params, X_tr, y_tr, f, tr, te)
                                   for name, lr, params in jobs for f, (tr, te) in enumerate(folds))
    df = pd.DataFrame([r for rr in rows for r in rr])
    agg = (df.groupby(["model", "lr", "split", "stage"], dropna=False)[["Macro-F1", "ROC-AUC"]]
           .agg(["mean", "std"]).reset_index())
    agg.columns = [" ".join(c).strip() for c in agg.columns]
    agg.to_csv(TABLES / "q4_staged_curves.csv", index=False)
    return agg


def boosting_figures(agg: pd.DataFrame, searches) -> None:
    held = agg[agg["split"] == "held-out"]
    lr_colors = SEQ_BLUE[2:7]
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.4), sharex=True)
    best_rows = []
    for j, name in enumerate(["AdaBoost", "GB"]):
        gs = searches[name]
        bp = gs.best_params_
        for lr, col in zip(LR_CURVES[name], lr_colors):
            sub = held[(held["model"] == name) & (held["lr"] == lr)].sort_values("stage")
            tuned = lr == bp["clf__learning_rate"]
            for i, metric in enumerate(["Macro-F1", "ROC-AUC"]):
                axes[i, j].plot(sub["stage"], sub[f"{metric} mean"], color=col, lw=2.4 if tuned else 1.6,
                                label=f"learning_rate={lr:g}" + (" (tuned)" if tuned else "")
                                + ("" if lr in SEARCH_SPACES[name]["clf__learning_rate"] else " (not in grid)"))
            k = sub.loc[sub["Macro-F1 mean"].idxmax()]
            best_rows.append({"model": LABELS[name], "learning_rate": lr, "best stage (CV Macro-F1)": int(k["stage"]),
                              "CV Macro-F1 at best stage": k["Macro-F1 mean"],
                              "CV Macro-F1 at 1000": sub["Macro-F1 mean"].iloc[-1],
                              "best stage (CV ROC-AUC)": int(sub.loc[sub["ROC-AUC mean"].idxmax(), "stage"]),
                              "CV ROC-AUC max": sub["ROC-AUC mean"].max(),
                              "CV ROC-AUC at 1000": sub["ROC-AUC mean"].iloc[-1]})
        i_b = gs.best_index_
        for i, (metric, key) in enumerate([("Macro-F1", "mean_test_f1_macro"), ("ROC-AUC", "mean_test_roc_auc")]):
            ax = axes[i, j]
            ax.scatter([bp["clf__n_estimators"]], [gs.cv_results_[key][i_b]], s=70, facecolor="none",
                       edgecolor=INK, lw=1.5, zorder=4, label="grid-search choice")
            ax.set_xscale("log")
            ax.set_ylabel(f"CV {metric} (held-out folds)")
            depth = bp.get("clf__estimator__max_depth", bp.get("clf__max_depth"))
            extra = f", subsample={bp['clf__subsample']}" if name == "GB" else ""
            ax.set_title(f"({'ab'[j] if i == 0 else 'cd'[j]}) {LABELS[name]}: depth {depth}{extra}")
        axes[1, j].set_xlabel("number of estimators (log scale)")
    for j in range(2):
        axes[1, j].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7.5)
    fig.tight_layout(h_pad=1.5, w_pad=2.0)
    save_fig(fig, "q4_boosting_curves")
    bt = pd.DataFrame(best_rows)
    save_table(bt, "q4_boosting_stages", precision=3)
    summary["boosting_stages"] = bt.round(4).to_dict(orient="records")

    # tuned ensembles side by side: training vs held-out folds as learners are added
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))
    for name in ["RF", "AdaBoost", "GB"]:
        lr = np.nan if name == "RF" else searches[name].best_params_["clf__learning_rate"]
        sel = agg[(agg["model"] == name) & ((agg["lr"] == lr) | (np.isnan(lr) & agg["lr"].isna()))]
        n_t = searches[name].best_estimator_.named_steps["clf"].n_estimators
        for ax, metric in zip(axes, ["Macro-F1", "ROC-AUC"]):
            for split, ls in [("train", ":"), ("held-out", "-")]:
                s_ = sel[sel["split"] == split].sort_values("stage")
                ax.plot(s_["stage"], s_[f"{metric} mean"], color=MODEL_COLORS[name], ls=ls,
                        label=f"{LABELS[name]}: {'training folds' if split == 'train' else 'held-out folds'}")
            s_ = sel[(sel["split"] == "held-out") & (sel["stage"] <= n_t)].sort_values("stage")
            ax.scatter([s_["stage"].iloc[-1]], [s_[f"{metric} mean"].iloc[-1]], s=36, color=MODEL_COLORS[name],
                       edgecolor="white", lw=1, zorder=4)
    for ax, metric in zip(axes, ["Macro-F1", "ROC-AUC"]):
        ax.set_xscale("log")
        ax.set(xlabel="number of estimators (log scale)", ylabel=metric)
    axes[0].set_title("(a) CV Macro-F1 at threshold 0.5 (dot = tuned size)")
    axes[1].set_title("(b) CV ROC-AUC (threshold-free)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=2.5)
    save_fig(fig, "q4_ensemble_size")


def sequential_vs_bagged(final_est, X_va, y_va) -> None:
    """VAL ROC-AUC of every individual learner by its position in the ensemble."""
    yva = np.asarray(y_va)
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6), sharey=True)
    out = {}
    for ax, name in zip(axes, ["RF", "AdaBoost", "GB"]):
        pipe = _base(final_est[name])
        clf = pipe.named_steps["clf"]
        Z = pipe.named_steps["pre"].transform(X_va)
        if name == "RF":
            learners = [t.predict_proba(Z)[:, 1] for t in clf.estimators_]
        elif name == "AdaBoost":
            learners = [t.predict_proba(Z)[:, 1] for t in clf.estimators_]
        else:
            learners = [t.predict(Z) for t in clf.estimators_[:, 0]]
        auc_i = np.array([roc_auc_score(yva, q) if np.ptp(q) > 0 else 0.5 for q in learners])
        ens = np.array([roc_auc_score(yva, pr) for _, pr in _staged_proba(clf, Z)])
        k = np.arange(1, len(auc_i) + 1)
        roll = pd.Series(auc_i).rolling(25, min_periods=5, center=True).median()
        ax.scatter(k, auc_i, s=6, color=MODEL_COLORS[name], alpha=0.45, lw=0, label="individual learner")
        ax.plot(k, roll, color=INK2, ls="--", lw=1.2, label="rolling median of individual learners")
        ax.plot(k, ens, color=INK, lw=1.6, label="ensemble of the first k learners")
        ax.axhline(0.5, color=AXIS, lw=1, ls=":")
        ax.set_title(f"({'abc'[['RF', 'AdaBoost', 'GB'].index(name)]}) {LABELS[name]} ({len(auc_i)} learners)")
        ax.set_xlabel("position of the learner in the ensemble")
        out[name] = {"first_10_mean_auc": float(auc_i[:10].mean()), "last_10_mean_auc": float(auc_i[-10:].mean()),
                     "all_mean_auc": float(auc_i.mean()), "ensemble_auc": float(ens[-1])}
        if name == "AdaBoost":
            err = clf.estimator_errors_
            out[name].update({"weighted_error_first_10": float(err[:10].mean()),
                              "weighted_error_last_10": float(err[len(auc_i) - 10:len(auc_i)].mean())})
    axes[0].set_ylabel("validation ROC-AUC")
    axes[0].set_ylim(0.3, 0.95)
    h = [Line2D([], [], ls="none", marker="o", ms=4, color=INK2, alpha=0.6),
         Line2D([], [], color=INK2, ls="--", lw=1.2), Line2D([], [], color=INK, lw=1.6)]
    lab = ["individual learner (model color)", "rolling median of individual learners (window 25)",
           "ensemble of the first k learners"]
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=3)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.5)
    save_fig(fig, "q4_sequential_vs_bagged")
    summary["individual_learners"] = out


# --------------------------------------------------------------------------------------------- e: comparison
RULE_LABEL = {"grid best": "grid best (t = 0.5)", "oof threshold": "OOF threshold"}


def _time_it(est, X_tr, y_tr, X_va, fit_repeats: int = 3) -> tuple[float, float, object]:
    fits = []
    for _ in range(fit_repeats):
        e = clone(est)
        t0 = time.perf_counter()
        e.fit(X_tr, y_tr)
        fits.append(time.perf_counter() - t0)
    preds = []
    for _ in range(7):
        t0 = time.perf_counter()
        e.predict_proba(X_va)
        preds.append(time.perf_counter() - t0)
    return float(np.median(fits)), float(np.median(preds)) / len(X_va) * 1e6, e  # s, ms per 1000 rows


def _size(est) -> int:
    clf = _clf(est)
    if hasattr(clf, "get_n_leaves"):
        return int(clf.get_n_leaves())
    if hasattr(clf, "coef_"):
        return int(np.count_nonzero(clf.coef_) + 1)
    trees = clf.estimators_.ravel() if isinstance(clf.estimators_, np.ndarray) else clf.estimators_
    return int(sum(t.get_n_leaves() for t in trees))


def compare(searches, small_params, X_tr, y_tr, X_va, y_va):
    q2 = json.loads((RESULTS / "q2_finalized.json").read_text())
    scoring = {"f1": "f1_macro", "auc": "roc_auc", "acc": "accuracy"}
    variants = []
    for name in TREES:
        gs = searches[name]
        i = gs.best_index_
        variants.append({"name": name, "rule": "grid best", "est": build(name, gs.best_params_),
                         "fitted": gs.best_estimator_, "cv_f1": gs.cv_results_["mean_test_f1_macro"][i],
                         "cv_sd": gs.cv_results_["std_test_f1_macro"][i],
                         "cv_auc": gs.cv_results_["mean_test_roc_auc"][i]})
        oof = OOFThresholdClassifier(build(name, gs.best_params_))
        cv = cross_validate(oof, X_tr, y_tr, cv=CV, scoring=scoring, n_jobs=N_JOBS)
        variants.append({"name": name, "rule": "oof threshold", "est": oof, "fitted": clone(oof).fit(X_tr, y_tr),
                         "cv_f1": cv["test_f1"].mean(), "cv_sd": cv["test_f1"].std(), "cv_auc": cv["test_auc"].mean()})
        log(f"nested OOF-threshold CV for {name}: {cv['test_f1'].mean():.4f}")
    iv = q2["intervention"]
    lr = build("LR", q2["params"]) if iv == "grid best" else make_variant("LR", q2["params"], iv)
    cv = cross_validate(lr, X_tr, y_tr, cv=CV, scoring=scoring, n_jobs=N_JOBS)
    variants.append({"name": "LR", "rule": iv, "est": lr, "fitted": clone(lr).fit(X_tr, y_tr),
                     "cv_f1": cv["test_f1"].mean(), "cv_sd": cv["test_f1"].std(), "cv_auc": cv["test_auc"].mean()})
    d3 = build("DT", small_params)
    cv = cross_validate(d3, X_tr, y_tr, cv=CV, scoring=scoring, n_jobs=N_JOBS)
    variants.append({"name": "DT3", "rule": "grid best", "est": d3, "fitted": clone(d3).fit(X_tr, y_tr),
                     "cv_f1": cv["test_f1"].mean(), "cv_sd": cv["test_f1"].std(), "cv_auc": cv["test_auc"].mean()})

    yva = np.asarray(y_va)
    all_rows = []
    for v in variants:
        m = v["fitted"]
        v["prob"], v["pred"] = m.predict_proba(X_va)[:, 1], m.predict(X_va)
        v["met"] = classification_metrics(yva, v["pred"], v["prob"])
        all_rows.append({"model": LABELS[v["name"]], "decision rule": RULE_LABEL.get(v["rule"], v["rule"]),
                         "threshold": getattr(m, "threshold_", 0.5), "CV Macro-F1": v["cv_f1"], "CV sd": v["cv_sd"],
                         "CV ROC-AUC": v["cv_auc"], "VAL Accuracy": v["met"]["Accuracy"],
                         "VAL Macro-F1": v["met"]["Macro-F1"], "VAL ROC-AUC": v["met"]["ROC-AUC"],
                         "VAL PR-AUC": v["met"]["PR-AUC"], "Recall died": v["met"]["R died"],
                         "Recall survived": v["met"]["R survived"]})
    save_table(pd.DataFrame(all_rows), "q4_val_all_variants", precision=3)

    # finalized rule per tree model: the decision rule with the higher CV Macro-F1 (TRAIN only)
    final = {}
    for name in TREES:
        final[name] = max((v for v in variants if v["name"] == name), key=lambda v: v["cv_f1"])
    final["LR"] = next(v for v in variants if v["name"] == "LR")
    show = TREES + ["LR"]
    table_rows, per_class, raw = [], [], []
    for key in show + ["DT3"]:
        v = final[key] if key in final else next(x for x in variants if x["name"] == key)
        wrapped = isinstance(v["est"], OOFThresholdClassifier)
        fit_s, inf_ms, _ = _time_it(v["est"].estimator if wrapped else v["est"], X_tr, y_tr, X_va)
        fit_all = fit_s
        if wrapped:  # threshold search = inner-fold fits + the final refit
            t0 = time.perf_counter()
            clone(v["est"]).fit(X_tr, y_tr)
            fit_all = time.perf_counter() - t0
        ci = bootstrap_ci(yva, v["pred"], v["prob"])
        met = v["met"]
        row = {"model": LABELS[key], "decision rule": RULE_LABEL.get(v["rule"], v["rule"]),
               "threshold": getattr(v["fitted"], "threshold_", 0.5),
               "CV Macro-F1 (mean +/- sd)": f"{v['cv_f1']:.3f} +/- {v['cv_sd']:.3f}",
               "VAL Accuracy": met["Accuracy"], "VAL Macro-F1 [95% CI]": _ci(met["Macro-F1"], *ci["Macro-F1 CI"]),
               "VAL ROC-AUC [95% CI]": _ci(met["ROC-AUC"], *ci["ROC-AUC CI"]), "VAL PR-AUC": met["PR-AUC"],
               "Brier": met["Brier"], "Recall died": met["R died"], "fit time, model (s)": fit_s,
               "fit time incl. threshold search (s)": fit_all, "inference (ms / 1000 rows)": inf_ms,
               "size (leaves or coef.)": _size(v["fitted"])}
        table_rows.append(row)
        raw.append({"model": key, "rule": v["rule"], "threshold": row["threshold"], "cv_f1": v["cv_f1"],
                    "cv_sd": v["cv_sd"], "cv_auc": v["cv_auc"], **met, "fit_s": fit_s, "fit_all_s": fit_all,
                    "inference_ms_per_1000": inf_ms,
                    "size": row["size (leaves or coef.)"], "Macro-F1 lo": ci["Macro-F1 CI"][0],
                    "Macro-F1 hi": ci["Macro-F1 CI"][1], "ROC-AUC lo": ci["ROC-AUC CI"][0],
                    "ROC-AUC hi": ci["ROC-AUC CI"][1]})
        for k, cls in [(0, "survived"), (1, "died")]:
            per_class.append({"model": LABELS[key], "class": cls, "Precision": met[f"P {cls}"],
                              "Recall": met[f"R {cls}"], "F1": met[f"F1 {cls}"], "support": int((yva == k).sum())})
    save_table(pd.DataFrame(table_rows), "q4_comparison", precision=3)
    pd.DataFrame(raw).to_csv(TABLES / "q4_comparison_raw.csv", index=False)
    save_table(pd.DataFrame(per_class), "q4_per_class", precision=3)
    summary["comparison"] = pd.DataFrame(raw).round(4).to_dict(orient="records")

    # ROC and PR curves (threshold-free)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9))
    prev = yva.mean()
    axes[0].plot([0, 1], [0, 1], ls="--", color=AXIS, lw=1.2, label="chance (AUC 0.500)")
    axes[1].axhline(prev, ls="--", color=AXIS, lw=1.2, label=f"prevalence (AP {prev:.3f})")
    for key in show:
        v = final[key]
        fpr, tpr, _ = roc_curve(yva, v["prob"])
        pr, rc, _ = precision_recall_curve(yva, v["prob"])
        ls = "--" if key == "LR" else "-"
        axes[0].plot(fpr, tpr, color=MODEL_COLORS[key], lw=1.7, ls=ls,
                     label=f"{LABELS[key]} (AUC {v['met']['ROC-AUC']:.3f})")
        axes[1].plot(rc, pr, color=MODEL_COLORS[key], lw=1.7, ls=ls, label=f"{LABELS[key]} (AP {v['met']['PR-AUC']:.3f})")
    axes[0].set(xlabel="false positive rate", ylabel="true positive rate (recall, died)",
                title="(a) ROC, validation set", xlim=(0, 1), ylim=(0, 1.01))
    axes[1].set(xlabel="recall (died)", ylabel="precision (died)", title="(b) Precision-recall, validation set",
                xlim=(0, 1), ylim=(0, 1.01))
    for ax in axes:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=1)
    fig.tight_layout(w_pad=3)
    save_fig(fig, "q4_roc_pr")

    out = {"rule": "per model, the decision rule (0.5 vs OOF-chosen threshold) with the higher 5-fold CV "
                   "Macro-F1 on TRAIN; VAL plays no part", "models": {}}
    for name in TREES:
        v = final[name]
        out["models"][name] = {"params": searches[name].best_params_, "decision_rule": v["rule"],
                               "cv_macro_f1": float(v["cv_f1"]), "cv_sd": float(v["cv_sd"]),
                               "threshold_on_full_train": float(getattr(v["fitted"], "threshold_", 0.5))}
    out["reference"] = {"model": "LR", "source": "results/q2_finalized.json", "decision_rule": q2["intervention"]}
    (RESULTS / "q4_finalized.json").write_text(json.dumps(out, indent=2))
    summary["finalized"] = out
    return {k: final[k]["fitted"] for k in show}, {k: final[k] for k in show}


# --------------------------------------------------------------------------------------------- e: importance
def importance(final_est, X_va, y_va) -> pd.DataFrame:
    rows, perm = [], {}
    for name in TREES + ["LR"]:
        est = final_est[name]
        r = permutation_importance(est, X_va, y_va, scoring=["roc_auc", "f1_macro"], n_repeats=PERM_REPEATS,
                                   random_state=SEED, n_jobs=N_JOBS)
        imp = grouped_impurity(_base(est), s2.FEATURES) if name in TREES else pd.Series(np.nan, index=s2.FEATURES)
        for j, f in enumerate(s2.FEATURES):
            rows.append({"feature": f, "model": name, "impurity share": imp[f],
                         "perm dAUC": r["roc_auc"].importances_mean[j], "perm dAUC sd": r["roc_auc"].importances_std[j],
                         "perm dMacro-F1": r["f1_macro"].importances_mean[j],
                         "perm dMacro-F1 sd": r["f1_macro"].importances_std[j]})
        perm[name] = r
        log(f"permutation importance {name} done")
    df = pd.DataFrame(rows)
    df["impurity rank"] = df.groupby("model")["impurity share"].rank(ascending=False)
    df["perm rank"] = df.groupby("model")["perm dAUC"].rank(ascending=False)
    df.to_csv(TABLES / "q4_importance_long.csv", index=False)

    # compact table: top 15 features by mean permutation rank over the tree models
    trees = df[df["model"].isin(TREES)]
    order = trees.groupby("feature")["perm rank"].mean().sort_values().index[:15]
    wide = pd.DataFrame({"feature": order})
    for name in TREES:
        sub = df[df["model"] == name].set_index("feature")
        wide[f"{LABELS[name]}: impurity %"] = [100 * sub.at[f, "impurity share"] for f in order]
        wide[f"{LABELS[name]}: dAUC x100"] = [100 * sub.at[f, "perm dAUC"] for f in order]
    sub = df[df["model"] == "LR"].set_index("feature")
    wide["LR: dAUC x100"] = [100 * sub.at[f, "perm dAUC"] for f in order]
    save_table(wide, "q4_importance", precision=2)

    agree = []
    for name in TREES:
        sub = df[df["model"] == name]
        top_imp = set(sub.nsmallest(5, "impurity rank")["feature"])
        top_perm = set(sub.nsmallest(5, "perm rank")["feature"])
        weak = sub[(sub["impurity rank"] <= 10) & (sub["perm dAUC"] - 2 * sub["perm dAUC sd"] <= 0)]["feature"]
        agree.append({"model": LABELS[name],
                      "Spearman (impurity vs permutation)": sub["impurity share"].corr(sub["perm dAUC"], method="spearman"),
                      "top-5 overlap": len(top_imp & top_perm),
                      "impurity top-10 but permutation ~0": ", ".join(weak) if len(weak) else "--"})
    agree = pd.DataFrame(agree)
    save_table(agree, "q4_importance_agreement", precision=2)
    summary["importance_agreement"] = agree.round(3).to_dict(orient="records")
    summary["importance_top"] = {n: df[df["model"] == n].nsmallest(8, "perm rank")[["feature", "perm dAUC",
                                                                                     "impurity share"]]
                                 .round(4).to_dict(orient="records") for n in TREES + ["LR"]}

    # dot plot: impurity (TRAIN) vs permutation (VAL), both normalized to sum to 1 per model
    feats = list(order)
    y = np.arange(len(feats))[::-1]
    fig, axes = plt.subplots(1, 4, figsize=(11, 4.6), sharey=True, sharex=True)
    for ax, name in zip(axes, TREES):
        sub = df[df["model"] == name].set_index("feature")
        tot = sub["perm dAUC"].clip(lower=0).sum()
        pm = sub.loc[feats, "perm dAUC"] / tot
        ps = sub.loc[feats, "perm dAUC sd"] / tot
        im = sub.loc[feats, "impurity share"]
        ax.hlines(y, pm - ps, pm + ps, color=MODEL_COLORS[name], lw=1.5, alpha=0.6)
        ax.scatter(pm, y, s=30, color=MODEL_COLORS[name], zorder=3, label="permutation on VAL (dAUC, +/- 1 sd)")
        ax.scatter(im, y, s=30, facecolor="white", edgecolor=INK, lw=1.2, zorder=3, label="impurity on TRAIN")
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_title(LABELS[name])
        ax.set_xlabel("share of total importance")
    axes[0].set_yticks(y, feats)
    h = [Line2D([], [], ls="-", marker="o", ms=5, color=INK2),
         Line2D([], [], ls="none", marker="o", ms=5, mfc="white", mec=INK, mew=1.2)]
    lab = ["permutation on VAL (drop in ROC-AUC, +/- 1 sd; model color)", "impurity (mean decrease) on TRAIN"]
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=2)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=1.0)
    save_fig(fig, "q4_importance")
    return df


def importance_pitfalls(searches, final_est, X_tr, y_tr, X_va, y_va) -> None:
    rng = np.random.default_rng(SEED)

    def with_noise(X):
        return X.assign(noise_cont=rng.random(len(X)), noise_bin=rng.integers(0, 2, len(X)).astype(float))

    Xn_tr, Xn_va = with_noise(X_tr), with_noise(X_va)
    feats = s2.FEATURES + ["noise_cont", "noise_bin"]

    def noise_pre():
        return build_preprocessor("tree", numeric=s2.NUMERIC + ["noise_cont"], binary=s2.BINARY + ["noise_bin"])

    tuned = {n: clone(searches[n].best_estimator_.named_steps["clf"]) for n in TREES}
    variants = {"Random forest, sklearn defaults (fully grown)": RandomForestClassifier(n_estimators=300,
                                                                                       random_state=SEED, n_jobs=1),
                "Random forest (tuned)": tuned["RF"], "Gradient boosting (tuned)": tuned["GB"],
                "AdaBoost (tuned)": tuned["AdaBoost"], "Decision tree (tuned)": tuned["DT"]}
    noise_rows = []
    for label, clf in variants.items():
        pipe = Pipeline([("pre", noise_pre()), ("clf", clf)]).fit(Xn_tr, y_tr)
        imp = grouped_impurity(pipe, feats)
        pv = permutation_importance(pipe, Xn_va, y_va, scoring="roc_auc", n_repeats=PERM_REPEATS,
                                    random_state=SEED, n_jobs=N_JOBS)
        pt = permutation_importance(pipe, Xn_tr, y_tr, scoring="roc_auc", n_repeats=PERM_REPEATS,
                                    random_state=SEED, n_jobs=N_JOBS)
        rank_imp = imp.rank(ascending=False)
        rank_pv = pd.Series(pv.importances_mean, index=feats).rank(ascending=False)
        rank_pt = pd.Series(pt.importances_mean, index=feats).rank(ascending=False)
        tot_v = pv.importances_mean.clip(min=0).sum()
        tot_t = pt.importances_mean.clip(min=0).sum()
        for f in ["noise_cont", "noise_bin"]:
            j = feats.index(f)
            noise_rows.append({"model": label, "noise column": f, "impurity share %": 100 * imp[f],
                               "impurity rank": rank_imp[f], "perm. VAL dAUC x100": 100 * pv.importances_mean[j],
                               "VAL sd": 100 * pv.importances_std[j], "perm. VAL rank": rank_pv[f],
                               "perm. TRAIN dAUC x100": 100 * pt.importances_mean[j], "perm. TRAIN rank": rank_pt[f],
                               "perm. VAL share %": 100 * pv.importances_mean[j] / tot_v,
                               "perm. VAL share sd": 100 * pv.importances_std[j] / tot_v,
                               "perm. TRAIN share %": 100 * pt.importances_mean[j] / tot_t,
                               "features used (impurity > 0)": int((imp > 0).sum()), "of": len(feats)})
    noise = pd.DataFrame(noise_rows)
    noise.to_csv(TABLES / "q4_importance_noise_raw.csv", index=False)
    save_table(noise[["model", "noise column", "features used (impurity > 0)", "impurity share %", "impurity rank",
                      "perm. VAL dAUC x100", "VAL sd", "perm. TRAIN dAUC x100"]], "q4_importance_noise", precision=2)
    summary["importance_noise"] = noise.round(3).to_dict(orient="records")
    log("noise-column diagnostic done")

    # correlated predictors: (i) the natural pair prg2m/prg6m, (ii) an exact copy of aps
    corr_rows = []
    r = float(X_tr[["prg2m", "prg6m"]].corr().iloc[0, 1])
    for name in TREES + ["LR"]:
        est = final_est[name]
        for cols, lab in [(["prg2m"], "prg2m alone"), (["prg6m"], "prg6m alone"), (["prg2m", "prg6m"], "both jointly")]:
            m, sd = grouped_permutation(est, X_va, y_va, cols)
            corr_rows.append({"experiment": f"natural pair (r = {r:.2f})", "model": LABELS[name], "model key": name,
                              "permuted": lab, "dAUC x100": 100 * m, "sd": 100 * sd})
    Xd_tr, Xd_va = X_tr.assign(aps_copy=X_tr["aps"]), X_va.assign(aps_copy=X_va["aps"])
    dup_rows = []
    for name in ["RF", "GB"]:
        orig = _base(final_est[name])
        imp0 = grouped_impurity(orig, s2.FEATURES)
        pipe = Pipeline([("pre", build_preprocessor("tree", numeric=s2.NUMERIC + ["aps_copy"])),
                         ("clf", clone(tuned[name]))]).fit(Xd_tr, y_tr)
        imp1 = grouped_impurity(pipe, s2.FEATURES + ["aps_copy"])
        m0, s0 = grouped_permutation(orig, X_va, y_va, ["aps"])
        corr_rows.append({"experiment": "exact copy of aps", "model": LABELS[name], "model key": name,
                          "permuted": "aps (model without copy)", "dAUC x100": 100 * m0, "sd": 100 * s0})
        for cols, lab in [(["aps"], "aps alone (copy present)"), (["aps_copy"], "copy alone"),
                          (["aps", "aps_copy"], "aps + copy jointly")]:
            m, sd = grouped_permutation(pipe, Xd_va, y_va, cols)
            corr_rows.append({"experiment": "exact copy of aps", "model": LABELS[name], "model key": name,
                              "permuted": lab, "dAUC x100": 100 * m, "sd": 100 * sd})
        dup_rows.append({"model": LABELS[name], "aps impurity % (no copy)": 100 * imp0["aps"],
                         "aps impurity % (with copy)": 100 * imp1["aps"],
                         "copy impurity % (with copy)": 100 * imp1["aps_copy"],
                         "aps + copy %": 100 * (imp1["aps"] + imp1["aps_copy"])})
    corr = pd.DataFrame(corr_rows)
    save_table(corr.drop(columns="model key"), "q4_importance_correlated", precision=2)
    dup = pd.DataFrame(dup_rows)
    save_table(dup, "q4_importance_duplicate", precision=1)
    summary["importance_correlated"] = {"prg2m_prg6m_r_train": r, "table": corr.round(3).to_dict(orient="records"),
                                        "duplicate_impurity": dup.round(2).to_dict(orient="records")}

    # figure
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.0), gridspec_kw={"width_ratios": [1.15, 1, 0.85]})
    ax = axes[0]
    rows = noise[noise["noise column"] == "noise_cont"].reset_index(drop=True)
    yv = np.arange(len(rows))[::-1]
    for i, rr in rows.iterrows():
        ax.plot([rr["impurity share %"], rr["perm. VAL share %"]], [yv[i]] * 2, color=AXIS, lw=1.5, zorder=1)
        ax.annotate(f"impurity rank {rr['impurity rank']:.0f} of {rr['of']}", (rr["impurity share %"], yv[i]),
                    textcoords="offset points", xytext=(0, 7), ha="center", fontsize=6.8, color=INK2)
    ax.errorbar(rows["perm. VAL share %"], yv, xerr=rows["perm. VAL share sd"], fmt="none", ecolor=C[0], lw=1,
                zorder=2)
    ax.scatter(rows["impurity share %"], yv, s=36, facecolor="white", edgecolor=INK, lw=1.2, zorder=3,
               label="impurity (TRAIN)")
    ax.scatter(rows["perm. TRAIN share %"], yv, s=36, marker="x", color=C[1], lw=1.5, zorder=3,
               label="permutation on TRAIN")
    ax.scatter(rows["perm. VAL share %"], yv, s=36, color=C[0], zorder=3, label="permutation on VAL (+/- 1 sd)")
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(yv, [textwrap.fill(m, 26) for m in rows["model"]], fontsize=7.5)
    ax.set_ylim(-0.5, len(rows) - 0.3)
    ax.set(xlabel="importance of a pure-noise column, % of the model's total",
           title="(a) A pure-noise continuous column")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7)

    ax = axes[1]
    nat = corr[corr["experiment"].str.startswith("natural")]
    conds = ["prg2m alone", "prg6m alone", "both jointly"]
    models = TREES + ["LR"]
    w = 0.26
    for k, (cond, col) in enumerate(zip(conds, [C[0], C[1], C[2]])):
        sub = nat[nat["permuted"] == cond].set_index("model key").loc[models]
        ax.barh(np.arange(len(models))[::-1] + (1 - k) * w, sub["dAUC x100"], height=w * 0.92, xerr=sub["sd"],
                color=col, error_kw={"ecolor": INK2, "lw": 0.8}, label=f"permute {cond}")
    ax.set_yticks(np.arange(len(models))[::-1], [LABELS[m].replace(" (Q2 ref.)", "\n(Q2 ref.)") for m in models],
                  fontsize=7.5)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set(xlabel="drop in VAL ROC-AUC (x100)", title=f"(b) Correlated pair prg2m / prg6m (r = {r:.2f})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=7)

    ax = axes[2]
    dupc = corr[corr["experiment"] == "exact copy of aps"]
    conds = ["aps (model without copy)", "aps alone (copy present)", "copy alone", "aps + copy jointly"]
    w = 0.2
    for k, (cond, col) in enumerate(zip(conds, [C[3], C[0], C[1], C[2]])):
        sub = dupc[dupc["permuted"] == cond].set_index("model key").loc[["RF", "GB"]]
        ax.barh(np.arange(2)[::-1] + (1.5 - k) * w, sub["dAUC x100"], height=w * 0.92, xerr=sub["sd"], color=col,
                error_kw={"ecolor": INK2, "lw": 0.8}, label=f"permute {cond}")
    ax.set_yticks(np.arange(2)[::-1], ["Random\nforest", "Gradient\nboosting"], fontsize=7.5)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set(xlabel="drop in VAL ROC-AUC (x100)", title="(c) Exact copy of aps")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=7)
    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "q4_importance_pitfalls")


# --------------------------------------------------------------------------------------------- Q2 follow-up
def q2_followup(final_est, X_va, y_va) -> None:
    """Do the tree models fix the error categories found for the Q2 candidate?"""
    err = pd.read_csv(TABLES / "q2_misclassified_all.csv", index_col=0)
    yva = pd.Series(np.asarray(y_va), index=X_va.index)
    preds = {n: pd.Series(final_est[n].predict(X_va), index=X_va.index) for n in TREES + ["LR"]}
    lr_wrong = set(yva.index[preds["LR"] != yva])
    rows = []
    groups = [("all", "all LR errors", err)] + [(o, c, g) for (o, c), g in err.groupby(["outcome", "category"])]
    for outcome, cat, g in groups:
        row = {"LR error": outcome, "category": cat, "n": len(g)}
        for n in TREES:  # % of these patients the tree model classifies correctly
            row[LABELS[n]] = 100 * (preds[n].loc[g.index] == yva.loc[g.index]).mean()
        rows.append(row)
    right = yva.index[preds["LR"] == yva]
    new = {"LR error": "none", "category": "LR correct: % the tree model gets wrong", "n": len(right)}
    for n in TREES:
        new[LABELS[n]] = 100 * (preds[n].loc[right] != yva.loc[right]).mean()
    rows.append(new)
    tab = pd.DataFrame(rows)
    save_table(tab, "q4_q2_error_followup", precision=1)
    summary["q2_followup"] = {"lr_errors_reproduced": len(lr_wrong) == len(err) and lr_wrong == set(err.index),
                              "table": tab.round(2).to_dict(orient="records")}


# ---------------------------------------------------------------------------------------------
def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    X_tr, y_tr, X_va, y_va = s2.get_dev()
    summary["sizes"] = {"train": len(X_tr), "val": len(X_va), "features": X_tr.shape[1]}
    searches = tune(X_tr, y_tr)
    dt_analysis(searches["DT"], X_tr, y_tr)
    small_params = small_tree(searches["DT"], X_tr, y_tr, X_va, y_va)
    log("decision tree analysis done")
    rf_analysis(searches["RF"], X_tr, y_tr, X_va, y_va)
    log("random forest analysis done")
    agg = staged_curves(searches, X_tr, y_tr)
    boosting_figures(agg, searches)
    log("staged curves done")
    final_est, final = compare(searches, small_params, X_tr, y_tr, X_va, y_va)
    log("comparison done")
    sequential_vs_bagged(final_est, X_va, y_va)
    importance(final_est, X_va, y_va)
    importance_pitfalls(searches, final_est, X_tr, y_tr, X_va, y_va)
    q2_followup(final_est, X_va, y_va)
    summary["runtime_s"] = round(time.time() - _T0, 1)
    summary["seed"] = SEED
    (RESULTS / "q4_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log("done")
    print(json.dumps(summary, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
