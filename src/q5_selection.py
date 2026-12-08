"""Question 5: frozen candidates, repeated CV, robustness, paired bootstrap and multi-criteria selection.

Development data only: repeated cross-validation runs on TRAIN; robustness and the paired bootstrap use
models fit on TRAIN and scored on VAL (plus out-of-fold predictions on TRAIN). The script ends by writing
results/frozen_selection.json (candidate specs, selection rule, selected model, hashes). The locked test
partition is evaluated once, from that file, by src/final_test.py.

Candidates (one per model family, frozen from Q2/Q4): for every family, the tuned configuration plus the
imbalance/decision rule with the highest 5-fold CV Macro-F1 on TRAIN. GaussianNB is left out: it was the
reference variant in Q2b, and CategoricalNB represents the naive Bayes family.

Run: python -m src.q5_selection
Outputs: results/tables/q5_*, results/figures/q5_*, results/q5_summary.json, results/frozen_selection.json
"""
from __future__ import annotations

import hashlib
import json
import pickle
import platform
import time

import imblearn
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from matplotlib.lines import Line2D
from sklearn.base import clone
from scipy import sparse
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from src import support2 as s2
from src.config import DATA_RAW, DATASETS, N_JOBS, RESULTS, SEED, TABLES
from src.data import sha256_of
from src.evaluation import CV, OOFThresholdClassifier, bootstrap_metrics, classification_metrics, corrected_ttest
from src.models import candidate_fingerprint, make_candidate
from src.reporting import AXIS, INK, INK2, MODEL_COLORS, save_fig, save_table

ORDER = ["LR", "CategoricalNB", "kNN", "DT", "RF", "AdaBoost", "GB"]
LABELS = {"LR": "Logistic regression", "CategoricalNB": "Categorical NB", "kNN": "k-NN", "DT": "Decision tree",
          "RF": "Random forest", "AdaBoost": "AdaBoost", "GB": "Gradient boosting"}
RULE_TEXT = {"grid best": "threshold 0.5", "none": "threshold 0.5", "oof threshold": "OOF-chosen threshold",
             "undersample": "in-fold undersampling", "oversample": "in-fold oversampling",
             "class weights": "class weights"}
N_SPLITS, N_REPEATS = 5, 5
RCV = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
MISSING_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.6]     # share of observed lab/vital values blanked (MCAR)
NOISE_LEVELS = [0.0, 0.1, 0.25, 0.5, 1.0]          # Gaussian noise sd, in units of the TRAIN sd
ROBUST_REPEATS = 10
B_BOOT = 10_000
FIT_REPEATS = 3

# ---- multi-criteria decision analysis (fixed in PLAN.md before any Q5 number existed)
CRITERIA = {  # name -> (direction, scale)
    "performance": ("max", "repeated-CV Macro-F1 (mean of 25 folds)"),
    "robustness": ("min", "mean Macro-F1 drop, lab/vital values missing at 10-60%"),
    "interpretability": ("max", "rubric 1-5 (see q5_mcda_rubric)"),
    "training cost": ("min", "log10 fit seconds on TRAIN, incl. threshold search"),
    "inference cost": ("min", "log10 ms per 1000 patients"),
    "implementation complexity": ("min", "count of components (see q5_mcda_rubric)"),
}
SHORT = {"performance": "perf.", "robustness": "robust.", "interpretability": "interp.",
         "training cost": "train", "inference cost": "infer.", "implementation complexity": "compl."}
BASE_WEIGHTS = {"performance": 0.35, "interpretability": 0.20, "robustness": 0.15,
                "implementation complexity": 0.15, "inference cost": 0.10, "training cost": 0.05}
WEIGHT_REASONS = {
    "performance": "primary goal: classify in-hospital death correctly; not higher because the strongest "
                   "candidates were already close in Q2/Q4, within fold-to-fold noise",
    "interpretability": "decision support for clinicians: a flagged patient must come with a reason a clinician "
                        "can check and an auditor can review",
    "robustness": "labs are often missing or not yet back at prediction time (Q1 missingness audit)",
    "implementation complexity": "every extra component (resampler, threshold search, hundreds of trees) has to "
                                 "be validated, versioned and monitored",
    "inference cost": "every candidate scores a patient in milliseconds; matters only at scale",
    "training cost": "training is offline and rare",
}
INTERPRETABILITY = {  # rubric 1 (opaque) .. 5 (fully transparent); judgment, justified
    "LR": (5, "additive log-odds coefficients; every prediction splits exactly into per-feature contributions"),
    "DT": (4, "every prediction is one readable if-then rule; the depth-6 tree is too large to read whole"),
    "CategoricalNB": (4, "per-feature probability tables over a few bins, additive in log-odds; the independence "
                         "assumption makes the probabilities over-confident"),
    "kNN": (2, "a prediction can be shown as its nearest patients, but there is no global model and distances "
               "over 50 scaled columns are hard to reason about"),
    "RF": (1, "hundreds of deep trees: only post-hoc explanations, which Q4 showed can mislead"),
    "AdaBoost": (1, "hundreds of weighted trees: only post-hoc explanations"),
    "GB": (1, "hundreds of shallow trees: only post-hoc explanations"),
}
SELECTION_RULE = ("highest weighted score under the base weights, criteria min-max normalised across the "
                  "candidates (1 = best); ties broken by the higher repeated-CV Macro-F1")
summary: dict = {}
_T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - _T0:6.0f}s] {msg}", flush=True)


def _pm(m, s, d=3) -> str:
    return f"{m:.{d}f} +/- {s:.{d}f}"


def _ci(v, lo, hi, d=3) -> str:
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def spec_hash(spec: dict) -> str:
    core = {k: spec[k] for k in ("model", "params", "rule")}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


def candidate_label(spec: dict) -> str:
    return f"{LABELS[spec['model']]} ({RULE_TEXT[spec['rule']]})"


# --------------------------------------------------------------------------------------------- a: candidates
def candidate_specs() -> list[dict]:
    """One frozen candidate per family, chosen by CV Macro-F1 on TRAIN only (never by VAL)."""
    q2 = json.loads((RESULTS / "q2_summary.json").read_text())
    q2_params = json.loads((RESULTS / "q2_best_params.json").read_text())
    q4 = json.loads((RESULTS / "q4_finalized.json").read_text())
    specs = []
    for name in ["LR", "CategoricalNB", "kNN"]:
        rows = [r for r in q2["imbalance"] if r["model"] == name]
        best = max(rows, key=lambda r: r["CV Macro-F1"])  # ties -> first listed
        specs.append({"model": name, "params": q2_params[name], "rule": best["key"],
                      "source": "Q2: tuned model, best of 4-5 imbalance variants (results/q2_summary.json)",
                      "selection CV Macro-F1": best["CV Macro-F1"], "selection VAL Macro-F1": best["VAL Macro-F1"]})
    raw = pd.read_csv(TABLES / "q4_comparison_raw.csv").set_index("model")
    for name in ["DT", "RF", "AdaBoost", "GB"]:
        m = q4["models"][name]
        specs.append({"model": name, "params": m["params"], "rule": m["decision_rule"],
                      "source": "Q4: tuned tree model, better of two decision rules (results/q4_finalized.json)",
                      "selection CV Macro-F1": round(m["cv_macro_f1"], 4),
                      "selection VAL Macro-F1": round(float(raw.loc[name, "Macro-F1"]), 4)})
    rows = [{"model": LABELS[s["model"]], "rule": RULE_TEXT[s["rule"]],
             "hyperparameters": ", ".join(f"{k.replace('clf__estimator__', 'base.').replace('clf__', '')}={v}"
                                          for k, v in s["params"].items()),
             "selected in": s["source"].split(":")[0], "CV Macro-F1 at selection": s["selection CV Macro-F1"]}
            for s in specs]
    save_table(pd.DataFrame(rows), "q5_candidates", precision=4)
    summary["candidates"] = [{**s, "sha256": spec_hash(s)} for s in specs]
    return specs


def _fold_task(name, est, X, y, r, f, tr, te):
    t0 = time.perf_counter()
    m = clone(est).fit(X.iloc[tr], y.iloc[tr])
    fit_s = time.perf_counter() - t0
    prob = m.predict_proba(X.iloc[te])[:, 1]
    pred = m.predict(X.iloc[te])
    met = classification_metrics(y.iloc[te].to_numpy(), pred, prob)
    row = {"model": name, "repeat": r, "fold": f, "Macro-F1": met["Macro-F1"], "ROC-AUC": met["ROC-AUC"],
           "Accuracy": met["Accuracy"], "Balanced acc.": met["Balanced acc."], "PR-AUC": met["PR-AUC"],
           "Recall died": met["R died"], "Recall survived": met["R survived"],
           "threshold": float(getattr(m, "threshold_", 0.5)), "fit s (parallel)": fit_s}
    return row, (name, r, te, prob, pred)


def repeated_cv(specs, X, y):
    splits = list(RCV.split(X, y))
    slow_first = ["AdaBoost", "GB", "RF", "kNN", "DT", "LR", "CategoricalNB"]
    tasks = [(s["model"], make_candidate(s), i // N_SPLITS, i % N_SPLITS, tr, te)
             for s in sorted(specs, key=lambda s: slow_first.index(s["model"]))
             for i, (tr, te) in enumerate(splits)]
    out = Parallel(n_jobs=N_JOBS)(delayed(_fold_task)(n, e, X, y, r, f, tr, te) for n, e, r, f, tr, te in tasks)
    folds = pd.DataFrame([o[0] for o in out])
    folds.to_csv(TABLES / "q5_cv_folds_raw.csv", index=False)

    # out-of-fold predictions of repeat 0 (every TRAIN patient predicted exactly once)
    oof = {}
    for name, r, te, prob, pred in (o[1] for o in out):
        if r == 0:
            p, d = oof.setdefault(name, (np.full(len(y), np.nan), np.full(len(y), -1)))
            p[te], d[te] = prob, pred
    assert all(not np.isnan(p).any() and (d >= 0).all() for p, d in oof.values())
    pd.DataFrame({"id": X.index, "y": y.to_numpy(),
                  **{f"{k} prob": v[0] for k, v in oof.items()}, **{f"{k} pred": v[1] for k, v in oof.items()}}
                 ).to_csv(TABLES / "q5_oof_predictions.csv", index=False)

    agg = folds.groupby("model").agg(["mean", "std"])
    rep = folds.groupby(["model", "repeat"])["Macro-F1"].mean().groupby("model").std()
    order = list(agg[("Macro-F1", "mean")].sort_values(ascending=False).index)
    by = {s["model"]: s for s in specs}
    rows = []
    for name in order:
        a = agg.loc[name]
        rows.append({"rank": len(rows) + 1, "candidate": candidate_label(by[name]),
                     "Macro-F1": _pm(a[("Macro-F1", "mean")], a[("Macro-F1", "std")]),
                     "min-max over folds": f"{folds.loc[folds.model == name, 'Macro-F1'].min():.3f}-"
                                           f"{folds.loc[folds.model == name, 'Macro-F1'].max():.3f}",
                     "sd of the 5 repeat means": rep[name],
                     "ROC-AUC": _pm(a[("ROC-AUC", "mean")], a[("ROC-AUC", "std")]),
                     "Accuracy": _pm(a[("Accuracy", "mean")], a[("Accuracy", "std")]),
                     "Balanced acc.": _pm(a[("Balanced acc.", "mean")], a[("Balanced acc.", "std")]),
                     "Recall died": _pm(a[("Recall died", "mean")], a[("Recall died", "std")]),
                     "mean threshold": a[("threshold", "mean")],
                     "CV Macro-F1 at selection": by[name]["selection CV Macro-F1"]})
    save_table(pd.DataFrame(rows), "q5_cv", precision=3)

    # corrected resampled t-test: best candidate vs every other (same 25 splits -> paired by fold)
    n_te = int(np.mean([len(te) for _, te in splits]))
    n_tr = len(y) - n_te
    piv = folds.pivot_table(index=["repeat", "fold"], columns="model", values="Macro-F1")
    tt = []
    for other in order[1:]:
        res = corrected_ttest(piv[order[0]] - piv[other], n_tr, n_te)
        tt.append({"comparison": f"{LABELS[order[0]]} - {LABELS[other]}", "mean diff": res["mean diff"],
                   "sd of fold diffs": res["sd diff"], "t (corrected)": res["t corrected"],
                   "p (corrected)": res["p corrected"], "t (naive)": res["t naive"], "p (naive)": res["p naive"],
                   "folds": res["folds"]})
    save_table(pd.DataFrame(tt), "q5_cv_ttest", precision=4)
    summary["repeated_cv"] = {"order": order, "n_train_per_fold": n_tr, "n_test_per_fold": n_te,
                              "table": rows, "ttest": tt}
    _cv_figure(folds, order, by)
    return folds, order, oof


def _cv_figure(folds, order, by):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), sharey=True)
    rng = np.random.default_rng(SEED)
    ypos = {name: len(order) - 1 - i for i, name in enumerate(order)}
    for ax, metric in zip(axes, ["Macro-F1", "ROC-AUC"]):
        for name in order:
            v = folds.loc[folds.model == name, metric].to_numpy()
            y0 = ypos[name]
            ax.scatter(v, y0 + rng.uniform(-0.18, 0.18, len(v)), s=12, color=MODEL_COLORS[name], alpha=0.45,
                       linewidths=0, zorder=2)
            ax.errorbar(v.mean(), y0, xerr=v.std(ddof=1), fmt="D", color=INK, mfc="white", mec=INK, ms=6,
                        capsize=3, lw=1.4, zorder=3)
            if metric == "Macro-F1":
                ax.plot(by[name]["selection CV Macro-F1"], y0 + 0.36, marker="v", color=INK2, ms=5, ls="none",
                        zorder=3)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(list(ypos.values()), [LABELS[n] for n in ypos])
    axes[0].set(xlabel="Macro-F1 per fold", title="(a) Macro-F1, 5 x 5 repeated CV on TRAIN")
    axes[1].set(xlabel="ROC-AUC per fold", title="(b) ROC-AUC, same folds")
    handles = [Line2D([], [], marker="o", color=INK2, alpha=0.5, ls="none", ms=5, label="one fold"),
               Line2D([], [], marker="D", color=INK, mfc="white", ls="-", lw=1.4, ms=6, label="mean +/- sd"),
               Line2D([], [], marker="v", color=INK2, ls="none", ms=5,
                      label="single 5-fold CV value when the candidate was chosen (Q2/Q4)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2)
    save_fig(fig, "q5_cv_folds")


# --------------------------------------------------------------------------------------------- costs + VAL
def _describe_size(est) -> str:
    base = est.estimator_ if isinstance(est, OOFThresholdClassifier) else est
    clf = base.steps[-1][1]
    if hasattr(clf, "coef_"):
        return f"{np.count_nonzero(clf.coef_) + 1} coefficients"
    if hasattr(clf, "get_n_leaves"):
        return f"{clf.get_n_leaves()} leaves"
    if hasattr(clf, "estimators_"):
        trees = clf.estimators_.ravel() if isinstance(clf.estimators_, np.ndarray) else clf.estimators_
        return f"{len(trees)} trees, {sum(t.get_n_leaves() for t in trees):,} leaves"
    if hasattr(clf, "category_count_"):
        return f"{sum(c.size for c in clf.category_count_)} table entries"
    if hasattr(clf, "_fit_X"):
        return f"stores {clf._fit_X.shape[0]:,} training patients"
    return ""


def fit_and_time(specs, X_tr, y_tr, X_va):
    """Sequential, identical conditions for every candidate: median of FIT_REPEATS full fits (including the
    threshold search where the candidate has one) and median of 7 predict_proba calls on VAL."""
    fitted, rows = {}, []
    for s in specs:
        est, fits = make_candidate(s), []
        for _ in range(FIT_REPEATS):
            e = clone(est)
            t0 = time.perf_counter()
            e.fit(X_tr, y_tr)
            fits.append(time.perf_counter() - t0)
        preds = []
        for _ in range(7):
            t0 = time.perf_counter()
            e.predict_proba(X_va)
            preds.append(time.perf_counter() - t0)
        fitted[s["model"]] = e
        rows.append({"model": s["model"], "fit s": float(np.median(fits)),
                     "inference ms per 1000": float(np.median(preds)) / len(X_va) * 1e6,
                     "pickle KB": len(pickle.dumps(e)) / 1024, "size": _describe_size(e),
                     "threshold": float(getattr(e, "threshold_", 0.5))})
        log(f"timed {s['model']}: fit {rows[-1]['fit s']:.2f}s")
    return fitted, pd.DataFrame(rows).set_index("model")


def val_predictions(fitted, specs, X_va, y_va):
    """VAL predictions of the TRAIN-fit candidates, checked against the numbers Q2/Q4 reported."""
    preds, rows = {}, []
    yv = y_va.to_numpy()
    for s in specs:
        m = fitted[s["model"]]
        prob, pred = m.predict_proba(X_va)[:, 1], m.predict(X_va)
        preds[s["model"]] = (pred, prob)
        mf1 = classification_metrics(yv, pred, prob)["Macro-F1"]
        rows.append({"model": s["model"], "VAL Macro-F1 now": mf1, "reported in Q2/Q4": s["selection VAL Macro-F1"],
                     "match": bool(abs(mf1 - s["selection VAL Macro-F1"]) < 6e-4)})
    check = pd.DataFrame(rows)
    summary["val_reproduction_check"] = check.round(4).to_dict(orient="records")
    log("VAL reproduction check:\n" + check.to_string(index=False))
    if not check["match"].all():
        log("WARNING: a candidate does not reproduce its Q2/Q4 validation score")
    return preds


# --------------------------------------------------------------------------------------------- b: robustness
SCENARIOS = {  # name -> (severities, table name, what is corrupted)
    "missing labs": (MISSING_LEVELS, "q5_robustness",
                     "main: the 14 lab/vital columns blanked completely at random (MCAR)"),
    "missing labs + aps": (MISSING_LEVELS, "q5_robustness_aps",
                           "sensitivity: the same blanks plus aps, the physiology score computed from those labs"),
    "noise": (NOISE_LEVELS, "q5_robustness_noise", "secondary: Gaussian noise on the observed lab/vital values"),
}
DIAGNOSTIC = "LR, no indicators"
DIAG_LABEL = "Logistic regression without missing indicators (diagnostic, not a candidate)"


def _label(name: str) -> str:
    return DIAG_LABEL if name == DIAGNOSTIC else LABELS[name]


def _diagnostic_lr(specs):
    """Not a candidate and never part of the selection: the frozen LR with its missing-value indicators
    switched off, to test the mechanism behind LR's fragility under missing labs."""
    s = next(s for s in specs if s["model"] == "LR")
    return make_candidate({**s, "params": {**s["params"], "pre__num__impute__add_indicator": False}})


def _draws(r: int, n: int):
    """Random numbers of robustness repeat r: lab masks U, aps mask u, noise Z (drawn in this order)."""
    rng = np.random.default_rng(SEED + r)
    U = rng.random((n, len(s2.LABS_AND_VITALS)))
    Z = rng.standard_normal((n, len(s2.LABS_AND_VITALS)))
    return U, rng.random(n), Z


def _corrupt(X, scenario, sev, U, u_aps=None, Z=None, sd=None):
    labs = s2.LABS_AND_VITALS
    Xc = X.copy()
    if scenario == "noise":
        Xc[labs] = X[labs].to_numpy() + sev * sd * Z
    else:
        Xc[labs] = X[labs].mask(U < sev)
        if scenario == "missing labs + aps":
            Xc["aps"] = X["aps"].mask(u_aps < sev)
    return Xc


def robustness(fitted, specs, X_tr, y_tr, X_va, y_va):
    """Same corrupted copies of VAL for every model (common random numbers).

    Main scenario: lab and vital values unavailable at prediction time (results not back, interface down),
    MCAR. In repeat r every VAL cell of the 14 lab/vital columns gets one uniform number U; at severity s
    the cells with U < s are blanked, so the masks are nested (a value missing at 20% is also missing at
    40%). Already-missing values stay missing. Sensitivity: aps is blanked with the labs (it is computed
    from them, so a lab outage would plausibly remove it too). Secondary: Gaussian measurement noise,
    s * TRAIN sd, on the observed lab/vital values.
    """
    labs = s2.LABS_AND_VITALS
    yv = y_va.to_numpy()
    sd = X_tr[labs].std().to_numpy()
    base_missing = float(X_va[labs].isna().to_numpy().mean())
    diag = _diagnostic_lr(specs)
    diag_cv = cross_validate(diag, X_tr, y_tr, cv=CV, scoring="f1_macro", n_jobs=N_JOBS)["test_score"]
    models = {**fitted, DIAGNOSTIC: clone(diag).fit(X_tr, y_tr)}
    rows = []
    for r in range(ROBUST_REPEATS):
        U, u_aps, Z = _draws(r, len(X_va))
        for scenario, (levels, _, _) in SCENARIOS.items():
            for sev in levels:
                Xc = _corrupt(X_va, scenario, sev, U, u_aps, Z, sd)
                share = float(Xc[labs].isna().to_numpy().mean())
                for name, m in models.items():
                    prob, pred = m.predict_proba(Xc)[:, 1], m.predict(Xc)
                    met = classification_metrics(yv, pred, prob)
                    rows.append({"scenario": scenario, "severity": sev, "repeat": r, "model": name,
                                 "lab/vital values missing": share, "Macro-F1": met["Macro-F1"],
                                 "ROC-AUC": met["ROC-AUC"], "Recall died": met["R died"],
                                 "Recall survived": met["R survived"], "% predicted died": 100 * pred.mean()})
        log(f"robustness repeat {r + 1}/{ROBUST_REPEATS}")
    raw = pd.DataFrame(rows)
    raw.to_csv(TABLES / "q5_robustness_raw.csv", index=False)
    agg = raw.groupby(["scenario", "model", "severity"]).agg(["mean", "std"]).reset_index()
    clean = raw[raw.severity == 0].groupby("model")["Macro-F1"].mean()
    drops = {}
    for scenario, (levels, table_name, _) in SCENARIOS.items():
        sub = raw[(raw.scenario == scenario) & (raw.severity > 0)]
        drops[scenario] = (clean - sub.groupby("model")["Macro-F1"].mean())
        table = []
        for name in models:
            a = agg[(agg.scenario == scenario) & (agg.model == name)].set_index("severity")
            row = {"model": _label(name)}
            for sev in levels:
                key = f"{int(sev * 100)}%" if scenario != "noise" else f"{sev:g} sd"
                row[key] = _pm(a.loc[sev, ("Macro-F1", "mean")], a.loc[sev, ("Macro-F1", "std")]) if sev > 0 \
                    else f"{a.loc[sev, ('Macro-F1', 'mean')]:.3f}"
            row["mean drop"] = drops[scenario][name]
            row["recall died clean"] = a.loc[0.0, ("Recall died", "mean")]
            row["recall died at max."] = a.loc[levels[-1], ("Recall died", "mean")]
            table.append(row)
        save_table(pd.DataFrame(table), table_name, precision=3)
    shares = raw[raw.scenario == "missing labs"].groupby("severity")["lab/vital values missing"].mean()
    summary["robustness"] = {"scenarios": {k: v[2] for k, v in SCENARIOS.items()},
                             "baseline_missing_share_val": base_missing,
                             "missing_share_by_severity": shares.to_dict(),
                             "mean_drop": {k: v.round(4).to_dict() for k, v in drops.items()},
                             "diagnostic_lr_cv_macro_f1": [float(diag_cv.mean()), float(diag_cv.std())],
                             "repeats": ROBUST_REPEATS}
    robustness_mechanism(fitted, X_va, y_va)
    lr_indicator_shift(fitted, X_tr)
    _robustness_figure(agg, list(fitted), 100 * float(y_va.mean()))
    return {k: v.drop(DIAGNOSTIC) for k, v in drops.items()}


def _split_pipeline(est):
    """(preprocessor, classifier, decision function on the preprocessed matrix) of a fitted candidate."""
    base = est.estimator_ if isinstance(est, OOFThresholdClassifier) else est
    pre, clf = base.steps[0][1], base.steps[-1][1]
    if isinstance(est, OOFThresholdClassifier):
        return pre, clf, lambda Z: (clf.predict_proba(Z)[:, 1] >= est.threshold_).astype(int)
    return pre, clf, clf.predict


def _dense(Z):
    return Z.toarray() if sparse.issparse(Z) else np.asarray(Z, dtype=float)


def robustness_mechanism(fitted, X_va, y_va):
    """Where does the damage come from? For every model whose preprocessing has separate missing-value
    indicators, the corrupted input is rebuilt in halves: only the imputed values changed (indicators as in
    the clean data), or only the indicators flipped (values as in the clean data). Same masks as above."""
    labs = s2.LABS_AND_VITALS
    yv = y_va.to_numpy()
    rows = []
    for name, m in fitted.items():
        pre, _, decide = _split_pipeline(m)
        try:
            cols = [n.split("__")[-1] for n in pre.get_feature_names_out()]
        except AttributeError:
            continue
        is_val, is_ind = np.isin(cols, labs), np.isin(cols, [f"missing_{c}" for c in labs])
        if not is_ind.any():
            continue
        Z0 = _dense(pre.transform(X_va))
        for r in range(ROBUST_REPEATS):
            U, _, _ = _draws(r, len(X_va))
            for sev in MISSING_LEVELS[1:]:
                Z1 = _dense(pre.transform(_corrupt(X_va, "missing labs", sev, U)))
                for variant, Z in (("imputed values only", np.where(is_val, Z1, Z0)),
                                   ("indicators only", np.where(is_ind, Z1, Z0)), ("both", Z1)):
                    rows.append({"model": name, "severity": sev, "repeat": r, "variant": variant,
                                 "Macro-F1": f1_score(yv, decide(Z), average="macro")})
    raw = pd.DataFrame(rows)
    raw.to_csv(TABLES / "q5_robustness_mechanism_raw.csv", index=False)
    top = MISSING_LEVELS[-1]
    clean = {k: f1_score(yv, fitted[k].predict(X_va), average="macro") for k in raw.model.unique()}
    piv = raw[raw.severity == top].groupby(["model", "variant"])["Macro-F1"].mean().unstack()
    table = pd.DataFrame({"model": [LABELS[k] for k in piv.index], "clean": [clean[k] for k in piv.index],
                          **{f"{v} ({int(100 * top)}%)": piv[v].to_numpy()
                             for v in ("imputed values only", "indicators only", "both")}})
    save_table(table, "q5_robustness_mechanism", precision=3)
    summary["robustness_mechanism"] = table.round(4).to_dict(orient="records")


def lr_indicator_shift(fitted, X_tr):
    """Why the logistic regression is fragile: its missing indicators are standardised like every other
    column, so the indicator of a lab that is almost never missing in TRAIN jumps by many sd when blanked."""
    pre, clf, _ = _split_pipeline(fitted["LR"])
    names = [n.split("__")[-1] for n in pre.get_feature_names_out()]
    scaler = pre.named_transformers_["num"].named_steps["scale"]
    rows = []
    for lab in s2.LABS_AND_VITALS:
        j = names.index(f"missing_{lab}")  # numeric block comes first, so j also indexes the scaler
        p = float(X_tr[lab].isna().mean())
        assert j < len(scaler.mean_) and abs(scaler.mean_[j] - p) < 1e-9
        z_obs, z_mis = (0 - scaler.mean_[j]) / scaler.scale_[j], (1 - scaler.mean_[j]) / scaler.scale_[j]
        rows.append({"lab/vital": lab, "missing in TRAIN (%)": 100 * p, "indicator z, observed": z_obs,
                     "indicator z, missing": z_mis, "coefficient": clf.coef_[0][j],
                     "log-odds change when blanked": clf.coef_[0][j] * (z_mis - z_obs)})
    tab = pd.DataFrame(rows).sort_values("log-odds change when blanked", key=np.abs, ascending=False)
    tab = pd.concat([tab, pd.DataFrame([{"lab/vital": "all 14 blanked (sum)",
                                         "log-odds change when blanked": tab["log-odds change when blanked"].sum()}])])
    save_table(tab, "q5_lr_indicator_shift", precision=3)
    summary["lr_indicator_shift"] = tab.round(4).to_dict(orient="records")


def _robustness_figure(agg, names, prevalence):
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.6))
    panels = [(axes[0, 0], "missing labs", "Macro-F1", "(a) Lab/vital values missing (MCAR)"),
              (axes[0, 1], "missing labs", "% predicted died", "(b) Share predicted to die, same masks"),
              (axes[1, 0], "missing labs + aps", "Macro-F1", "(c) Same masks, aps also blanked"),
              (axes[1, 1], "noise", "Macro-F1", "(d) Gaussian noise on lab/vital values")]
    for ax, scenario, metric, title in panels:
        for name in names + ([DIAGNOSTIC] if scenario != "noise" else []):
            a = agg[(agg.scenario == scenario) & (agg.model == name)]
            x = a["severity"].to_numpy() * (100 if scenario != "noise" else 1)
            m, s = a[(metric, "mean")].to_numpy(), a[(metric, "std")].fillna(0).to_numpy()
            if name == DIAGNOSTIC:
                ax.plot(x, m, marker="o", ms=3.5, mfc="white", lw=1.3, ls=":", color=MODEL_COLORS["LR"],
                        label=_label(name))
                continue
            ls = "--" if name in ("LR", "CategoricalNB", "kNN") else "-"
            ax.plot(x, m, marker="o", ms=4, lw=1.6, ls=ls, color=MODEL_COLORS[name], label=_label(name))
            ax.fill_between(x, m - s, m + s, color=MODEL_COLORS[name], alpha=0.12, lw=0)
        ax.set_title(title)
    lo = min(axes[0, 0].get_ylim()[0], axes[1, 0].get_ylim()[0])
    hi = max(axes[0, 0].get_ylim()[1], axes[1, 0].get_ylim()[1])
    xl = "share of observed values blanked (%)"
    axes[0, 0].set(xlabel=xl, ylabel="Macro-F1 (VAL, mean of 10 masks)", ylim=(lo, hi))
    axes[0, 1].set(xlabel=xl, ylabel="% of VAL patients predicted 'died'")
    axes[1, 0].set(xlabel=xl, ylabel="Macro-F1 (VAL, mean of 10 masks)", ylim=(lo, hi))
    axes[1, 1].set(xlabel="noise sd (multiples of the TRAIN sd)", ylabel="Macro-F1 (VAL, mean of 10 draws)")
    axes[0, 1].axhline(prevalence, color=AXIS, lw=1.2, ls=":")
    axes[0, 1].text(0.02, 0.97, f"dotted: VAL prevalence ({prevalence:.1f}%)", transform=axes[0, 1].transAxes,
                    ha="left", va="top", fontsize=7.5, color=INK2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=2.2, h_pad=1.6)
    save_fig(fig, "q5_robustness")


# --------------------------------------------------------------------------------------------- c: bootstrap
def paired_bootstrap(order, val_preds, y_va, oof, y_tr):
    """Best candidate (by repeated-CV mean) vs every other, on VAL and on the repeat-0 out-of-fold
    predictions on TRAIN. Sampling unit: one patient; B resamples shared by all models (paired)."""
    best, m = order[0], len(order) - 1
    sets = {"VAL": (y_va.to_numpy(), val_preds),
            "OOF (TRAIN)": (y_tr.to_numpy(), {k: (v[1], v[0]) for k, v in oof.items()})}
    rows, per_model, dists = [], [], {}
    q = [2.5, 97.5]
    qb = [100 * 0.025 / m, 100 * (1 - 0.025 / m)]  # Bonferroni over the m comparisons
    for set_name, (y, preds) in sets.items():
        t0 = time.time()
        bs = bootstrap_metrics(y, preds, B=B_BOOT, seed=SEED)
        log(f"bootstrap on {set_name}: {time.time() - t0:.1f}s")
        point = {k: classification_metrics(y, p, pr) for k, (p, pr) in preds.items()}
        for k in order:
            per_model.append({"set": set_name, "model": LABELS[k],
                              "Macro-F1 [95% CI]": _ci(point[k]["Macro-F1"], *np.percentile(bs[k]["Macro-F1"], q)),
                              "ROC-AUC [95% CI]": _ci(point[k]["ROC-AUC"], *np.percentile(bs[k]["ROC-AUC"], q))})
        for other in order[1:]:
            d = bs[best]["Macro-F1"] - bs[other]["Macro-F1"]
            da = bs[best]["ROC-AUC"] - bs[other]["ROC-AUC"]
            lo, hi = np.percentile(d, q)
            blo, bhi = np.percentile(d, qb)
            rows.append({"set": set_name, "n patients": len(y), "comparison": f"{LABELS[best]} - {LABELS[other]}",
                         "other": other, "diff Macro-F1": point[best]["Macro-F1"] - point[other]["Macro-F1"],
                         "95% CI lo": lo, "95% CI hi": hi, "Bonferroni CI lo": blo, "Bonferroni CI hi": bhi,
                         "share of resamples diff <= 0": float((d <= 0).mean()),
                         "diff ROC-AUC": point[best]["ROC-AUC"] - point[other]["ROC-AUC"],
                         "ROC-AUC CI lo": np.percentile(da, 2.5), "ROC-AUC CI hi": np.percentile(da, 97.5)})
            if other == order[1]:
                dists[set_name] = d
    res = pd.DataFrame(rows)
    res.to_csv(TABLES / "q5_bootstrap_raw.csv", index=False)
    show = res.assign(**{"diff Macro-F1 [95% CI]": [_ci(r["diff Macro-F1"], r["95% CI lo"], r["95% CI hi"])
                                                    for _, r in res.iterrows()],
                         f"Bonferroni ({m} comparisons)": [f"[{r['Bonferroni CI lo']:.3f}, {r['Bonferroni CI hi']:.3f}]"
                                                           for _, r in res.iterrows()],
                         "diff ROC-AUC [95% CI]": [_ci(r["diff ROC-AUC"], r["ROC-AUC CI lo"], r["ROC-AUC CI hi"])
                                                   for _, r in res.iterrows()]})
    save_table(show[["set", "comparison", "diff Macro-F1 [95% CI]", f"Bonferroni ({m} comparisons)",
                     "share of resamples diff <= 0", "diff ROC-AUC [95% CI]"]], "q5_bootstrap", precision=3)
    save_table(pd.DataFrame(per_model), "q5_bootstrap_models", precision=3)
    summary["bootstrap"] = {"B": B_BOOT, "unit": "patient", "seed": SEED, "best": best, "headline": [best, order[1]],
                            "rows": res.drop(columns="other").round(4).to_dict(orient="records")}
    _bootstrap_figure(res, dists, order)
    return res


def _bootstrap_figure(res, dists, order):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    others = order[1:]
    style = {"VAL": dict(marker="o", color=INK, mfc=INK, off=0.14),
             "OOF (TRAIN)": dict(marker="s", color=INK2, mfc="white", off=-0.14)}
    for set_name, st in style.items():
        sub = res[res.set == set_name].set_index("other")
        for i, o in enumerate(others):
            y0 = len(others) - 1 - i + st["off"]
            r = sub.loc[o]
            ax.plot([r["95% CI lo"], r["95% CI hi"]], [y0, y0], color=st["color"], lw=1.6)
            ax.plot(r["diff Macro-F1"], y0, marker=st["marker"], color=st["color"], mfc=st["mfc"], ms=6, ls="none")
    ax.axvline(0, color=AXIS, lw=1.2, ls="--")
    ax.set_yticks(range(len(others)), [LABELS[o] for o in reversed(others)])
    ax.grid(axis="y", visible=False)
    ax.set(xlabel=f"Macro-F1: {LABELS[order[0]]} minus row model (95% CI)",
           title=f"(a) {LABELS[order[0]]} vs each other candidate")
    ax2 = axes[1]
    for set_name, st in style.items():
        d = dists[set_name]
        ax2.hist(d, bins=60, histtype="step", color=st["color"], lw=1.5, density=True)
        for v in np.percentile(d, [2.5, 97.5]):
            ax2.axvline(v, color=st["color"], lw=1, ls=":")
    ax2.axvline(0, color=AXIS, lw=1.2, ls="--")
    ax2.set(xlabel=f"Macro-F1 difference, {LABELS[order[0]]} minus {LABELS[order[1]]}", ylabel="density",
            title=f"(b) Headline pair, {B_BOOT:,} paired resamples")
    handles = [Line2D([], [], marker="o", color=INK, ls="-", ms=6, label="VAL (1,821 patients)"),
               Line2D([], [], marker="s", color=INK2, mfc="white", ls="-", ms=6,
                      label="out-of-fold on TRAIN (5,463 patients)"),
               Line2D([], [], color=INK2, ls=":", lw=1, label="95% percentile interval")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2.5)
    save_fig(fig, "q5_bootstrap")


# --------------------------------------------------------------------------------------------- d: MCDA
def complexity_points(spec: dict) -> tuple[int, str]:
    parts = ["model"]
    if spec["rule"] == "oof threshold":
        parts.append("threshold search")
    if spec["rule"] in ("oversample", "undersample"):
        parts.append("resampler")
    if spec["model"] in ("RF", "AdaBoost", "GB"):
        parts.append("tree ensemble")
    if spec["model"] in ("AdaBoost", "GB"):
        parts.append("sequential fit (size x learning rate)")
    if spec["model"] == "kNN":
        parts.append("ships training data")
    return len(parts), " + ".join(parts)


def normalise(raw: pd.DataFrame, how: str = "minmax") -> pd.DataFrame:
    out = pd.DataFrame(index=raw.index)
    for c in raw.columns:
        v = raw[c].astype(float)
        if CRITERIA[c][0] == "min":
            v = -v
        if how == "minmax":
            out[c] = (v - v.min()) / (v.max() - v.min()) if v.max() > v.min() else 1.0
        else:  # rank: best 1, worst 0, ties share the average rank
            r = v.rank(method="average")
            out[c] = (r - 1) / (len(v) - 1)
    return out


def scores(norm: pd.DataFrame, weights: dict) -> pd.Series:
    w = pd.Series(weights)[norm.columns]
    return norm.mul(w / w.sum(), axis=1).sum(axis=1)


def winner(norm, weights, perf) -> str:
    s = scores(norm, weights)
    top = s[np.isclose(s, s.max())].index
    return max(top, key=lambda k: perf[k])


def mcda(specs, cv_folds, cost, drops, val_preds, y_va):
    by = {s["model"]: s for s in specs}
    perf = cv_folds.groupby("model")["Macro-F1"].mean()
    raw = pd.DataFrame({
        "performance": perf,
        "robustness": drops["missing labs"],
        "interpretability": pd.Series({k: INTERPRETABILITY[k][0] for k in by}),
        "training cost": np.log10(cost["fit s"]),
        "inference cost": np.log10(cost["inference ms per 1000"]),
        "implementation complexity": pd.Series({k: complexity_points(by[k])[0] for k in by}),
    }).loc[ORDER]
    norm = normalise(raw)
    total = scores(norm, BASE_WEIGHTS)
    sel = winner(norm, BASE_WEIGHTS, perf)
    ranked = total.sort_values(ascending=False)

    # rubric and weights tables
    save_table(pd.DataFrame([{"model": LABELS[k], "interpretability (1-5)": INTERPRETABILITY[k][0],
                              "why": INTERPRETABILITY[k][1], "complexity points": complexity_points(by[k])[0],
                              "components": complexity_points(by[k])[1], "fitted size": cost.loc[k, "size"],
                              "pickle (KB)": cost.loc[k, "pickle KB"]} for k in ORDER]), "q5_mcda_rubric", precision=0)
    save_table(pd.DataFrame([{"criterion": c, "weight": BASE_WEIGHTS[c], "direction": CRITERIA[c][0],
                              "measured as": CRITERIA[c][1], "why this weight": WEIGHT_REASONS[c]}
                             for c in BASE_WEIGHTS]), "q5_mcda_weights", precision=2)
    show = pd.DataFrame({"model": [LABELS[k] for k in ranked.index],
                         "CV Macro-F1": raw.loc[ranked.index, "performance"].to_numpy(),
                         "Macro-F1 drop (missing labs)": raw.loc[ranked.index, "robustness"].to_numpy(),
                         "interpret. (1-5)": raw.loc[ranked.index, "interpretability"].to_numpy(),
                         "fit (s)": cost.loc[ranked.index, "fit s"].to_numpy(),
                         "inference (ms/1000)": cost.loc[ranked.index, "inference ms per 1000"].to_numpy(),
                         "complexity points": raw.loc[ranked.index, "implementation complexity"].to_numpy(),
                         **{f"n. {SHORT[c]}": norm.loc[ranked.index, c].to_numpy() for c in BASE_WEIGHTS},
                         "score": ranked.to_numpy()})
    save_table(show, "q5_mcda", precision=3)
    pd.concat([raw.add_prefix("raw "), norm.add_prefix("norm "), total.rename("score")], axis=1).to_csv(
        TABLES / "q5_mcda_raw.csv")

    # sensitivity 1: one weight at a time, x0.5 and x1.5 (renormalised)
    oat = []
    for c in BASE_WEIGHTS:
        for f in (0.5, 1.5):
            w = dict(BASE_WEIGHTS)
            w[c] *= f
            s = scores(norm, w).sort_values(ascending=False)
            oat.append({"criterion": c, "change": f"x{f}", "weight after renorm.": w[c] / sum(w.values()),
                        "winner": LABELS[winner(norm, w, perf)], "runner-up": LABELS[s.index[1]],
                        "margin": s.iloc[0] - s.iloc[1], "selected still wins": winner(norm, w, perf) == sel})
    save_table(pd.DataFrame(oat), "q5_mcda_oat", precision=3)

    # sensitivity 2: sweep each weight 0..1 (the others keep their relative sizes)
    grid = np.round(np.linspace(0, 1, 201), 3)
    sweep_rows, sweeps = [], {}
    for c in BASE_WEIGHTS:
        rest = {k: v for k, v in BASE_WEIGHTS.items() if k != c}
        wins, curves = [], []
        for g in grid:
            w = {k: v * (1 - g) / sum(rest.values()) for k, v in rest.items()}
            w[c] = g
            wins.append(winner(norm, w, perf))
            curves.append(scores(norm, w))
        sweeps[c] = pd.DataFrame(curves, index=grid)
        keep = grid[[x == sel for x in wins]]
        changes = [f"{LABELS[wins[i]]} from {grid[i]:.3f}" for i in range(1, len(grid)) if wins[i] != wins[i - 1]]
        sweep_rows.append({"criterion": c, "base weight": BASE_WEIGHTS[c],
                           f"{LABELS[sel]} wins for weight in": f"[{keep.min():.3f}, {keep.max():.3f}]" if len(keep) else "never",
                           "contiguous": bool(len(keep) and np.allclose(np.diff(keep), grid[1] - grid[0])),
                           "winner changes to": "; ".join(changes) if changes else "-"})
    save_table(pd.DataFrame(sweep_rows), "q5_mcda_sweep", precision=3)

    # sensitivity 3: random weights (Dirichlet), uniform over the simplex and centred on the base weights
    rng = np.random.default_rng(SEED)
    keys = list(BASE_WEIGHTS)
    base = np.array([BASE_WEIGHTS[k] for k in keys])
    N = norm[keys].to_numpy()
    freq = {}
    for scheme, alpha in (("uniform Dirichlet(1,...,1)", np.ones(len(keys))),
                          ("centred Dirichlet(20 x base)", 20 * base)):
        Wd = rng.dirichlet(alpha, size=B_BOOT)
        S = Wd @ N.T                                      # draws x models
        best_idx = S.argmax(1)
        freq[scheme] = pd.Series(np.bincount(best_idx, minlength=len(norm)) / len(Wd), index=norm.index)
    fr = pd.DataFrame(freq).loc[ORDER]
    save_table(fr.rename(index=LABELS).reset_index(names="model").round(4), "q5_mcda_dirichlet", precision=3)

    # sensitivity 4: other modelling choices for the table itself
    alt_rows = [{"variant": "base: min-max normalisation, base weights", "winner": LABELS[sel]}]
    alt_rows.append({"variant": "rank normalisation instead of min-max",
                     "winner": LABELS[winner(normalise(raw, "rank"), BASE_WEIGHTS, perf)]})
    for scen in ("missing labs + aps", "noise"):
        raw_alt = raw.assign(robustness=drops[scen].loc[raw.index])
        alt_rows.append({"variant": f"robustness from the '{scen}' scenario",
                         "winner": LABELS[winner(normalise(raw_alt), BASE_WEIGHTS, perf)]})
    yv = y_va.to_numpy()
    raw_val = raw.assign(performance=pd.Series({k: classification_metrics(yv, *val_preds[k])["Macro-F1"]
                                                for k in raw.index}))
    alt_rows.append({"variant": "performance = VAL Macro-F1 instead of repeated CV",
                     "winner": LABELS[winner(normalise(raw_val), BASE_WEIGHTS, perf)]})
    raw_lin = raw.assign(**{"training cost": cost["fit s"], "inference cost": cost["inference ms per 1000"]})
    alt_rows.append({"variant": "costs on a linear (not log) scale",
                     "winner": LABELS[winner(normalise(raw_lin), BASE_WEIGHTS, perf)]})
    perf_only = {k: (1.0 if k == "performance" else 0.0) for k in BASE_WEIGHTS}
    alt_rows.append({"variant": "performance only (weight 1)", "winner": LABELS[winner(norm, perf_only, perf)]})
    save_table(pd.DataFrame(alt_rows), "q5_mcda_alternatives")

    summary["mcda"] = {"weights": BASE_WEIGHTS, "raw": raw.round(4).to_dict(), "normalised": norm.round(4).to_dict(),
                       "score": total.round(4).to_dict(), "selected": sel, "oat": oat, "sweep": sweep_rows,
                       "dirichlet": fr.round(4).to_dict(), "alternatives": alt_rows,
                       "costs": cost.round(4).to_dict()}
    _mcda_figure(sweeps, fr, sel)
    log(f"MCDA scores:\n{ranked.round(3)}\nselected: {sel}")
    return sel


def _mcda_figure(sweeps, fr, sel):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for ax, c, title in ((axes[0], "performance", "(a) Weight on performance"),
                         (axes[1], "interpretability", "(b) Weight on interpretability")):
        sw = sweeps[c]
        for name in ORDER:
            ls = "--" if name in ("LR", "CategoricalNB", "kNN") else "-"
            ax.plot(sw.index, sw[name], color=MODEL_COLORS[name], lw=1.6, ls=ls, label=LABELS[name])
        ax.axvline(BASE_WEIGHTS[c], color=INK2, lw=1, ls=":")
        ax.annotate("base", (BASE_WEIGHTS[c], 1.0), xytext=(3, -2), textcoords="offset points", fontsize=7.5,
                    color=INK2, va="top")
        ax.set(xlabel=f"weight on {c} (other weights rescaled)", ylabel="weighted score", title=title,
               xlim=(0, 1), ylim=(0, 1.02))
    ax = axes[2]
    y = np.arange(len(fr))[::-1]
    cols = list(fr.columns)
    for j, (scheme, color) in enumerate(zip(cols, [INK2, "#bdbdbd"])):
        ax.barh(y + (0.2 if j == 0 else -0.2), fr[scheme] * 100, height=0.38, color=color, label=scheme)
    for j, scheme in enumerate(cols):
        for yy, v in zip(y + (0.2 if j == 0 else -0.2), fr[scheme] * 100):
            ax.text(v + 1, yy, f"{v:.0f}%" if v >= 0.5 else ("<1%" if v > 0 else "0%"), va="center",
                    fontsize=7, color=INK2)
    ax.set_yticks(y, [LABELS[k] for k in fr.index])
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="% of 10,000 random weight vectors won", title="(c) Winner under random weights", xlim=(0, 100))
    ax.legend(loc="lower right")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=2.2)
    save_fig(fig, "q5_mcda")


# --------------------------------------------------------------------------------------------- e: freeze
def freeze(specs, selected) -> dict:
    """Deterministic file (no timings, no timestamps), so re-running Q5 reproduces it byte for byte as long
    as the selection does not change; final_test.py binds its lock to this file's hash."""
    import scipy

    data_file = DATA_RAW / "support2" / DATASETS["support2"]["filename"]
    cands = [{"model": s["model"], "params": s["params"], "rule": s["rule"], "sha256": spec_hash(s),
              "built": candidate_fingerprint(s)} for s in specs]
    frozen = {
        "question": "CENG463 Q5e: frozen candidates, selection rule and selected model (SUPPORT2, hospdead)",
        "candidates": cands,
        "selection_rule": SELECTION_RULE,
        "weights": BASE_WEIGHTS,
        "selected": selected,
        "final_protocol": {
            "primary": "refit every candidate on TRAIN+VAL with its frozen hyperparameters and rule (an OOF "
                       "threshold is re-chosen by the same inner 5-fold procedure on TRAIN+VAL); evaluate once on TEST",
            "secondary": "the TRAIN-only fits used in Q5a-d, evaluated on the same TEST rows (effect of refitting)",
            "metrics": ["Macro-F1", "ROC-AUC", "Accuracy", "Balanced acc.", "PR-AUC", "Brier", "per-class P/R/F1"],
            "intervals": {"method": "percentile bootstrap", "unit": "patient", "B": B_BOOT, "seed": SEED},
            "groups": s2.GROUP_COLS,
        },
        "hashes": {"data": sha256_of(data_file), "split": sha256_of(s2.SPLIT_FILE),
                   "candidates": hashlib.sha256(json.dumps(cands, sort_keys=True).encode()).hexdigest()},
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "imbalanced-learn": imblearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__},
        "seed": SEED,
    }
    path = RESULTS / "frozen_selection.json"
    text = json.dumps(frozen, indent=2, sort_keys=False) + "\n"
    data = text.encode("utf-8")  # LF line endings on every OS, so the sha256 is the same everywhere
    if path.exists() and path.read_bytes() != data:
        log("NOTE: frozen_selection.json changed; final_test.py will refuse if TEST was already evaluated")
    path.write_bytes(data)
    log(f"wrote {path.name}: selected {selected}")
    return frozen


# ---------------------------------------------------------------------------------------------
def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    X_tr, y_tr, X_va, y_va = s2.get_dev()
    specs = candidate_specs()
    log("candidates: " + ", ".join(candidate_label(s) for s in specs))
    folds, order, oof = repeated_cv(specs, X_tr, y_tr)
    log("repeated CV done: " + ", ".join(order))
    fitted, cost = fit_and_time(specs, X_tr, y_tr, X_va)
    val_preds = val_predictions(fitted, specs, X_va, y_va)
    drops = robustness(fitted, specs, X_tr, y_tr, X_va, y_va)
    paired_bootstrap(order, val_preds, y_va, oof, y_tr)
    selected = mcda(specs, folds, cost, drops, val_preds, y_va)
    summary["frozen"] = freeze(specs, selected)
    summary["runtime_s"] = round(time.time() - _T0, 1)
    summary["seed"] = SEED
    (RESULTS / "q5_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log("done")


if __name__ == "__main__":
    main()
