"""Question 2: Logistic Regression, Naive Bayes and k-NN on SUPPORT2.

Tuning (GridSearchCV, same 5 folds and selection metric for every model), validation metrics,
class-imbalance interventions, and an error analysis of the finalized candidate on VAL.
The test partition is never touched here.

Run: python -m src.q2_classifiers
Outputs: results/tables/q2_*, results/figures/q2_*, results/q2_best_params.json,
         results/q2_finalized.json, results/q2_summary.json
"""
from __future__ import annotations

import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import skew
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
from sklearn.model_selection import GridSearchCV, cross_validate

from src import support2 as s2
from src.config import N_JOBS, RESULTS, SEED, TABLES
from src.evaluation import (CV, GRID_SCORING, SELECTION_METRIC, bootstrap_ci, classification_metrics,
                            threshold_curve, wilson)
from src.models import (INTERVENTIONS, SEARCH_SPACES, build, grid_size, has_intervention,
                        make_variant)
from src.reporting import AXIS, C, INK, INK2, MODEL_COLORS, SEQ_BLUE, save_fig, save_table

TUNED = ["LR", "CategoricalNB", "GaussianNB", "kNN"]
ORDER = ["Dummy"] + TUNED
LABELS = {"Dummy": "Dummy (majority)", "LR": "Logistic regression", "CategoricalNB": "Categorical NB",
          "GaussianNB": "Gaussian NB (reference)", "kNN": "k-NN"}
SEQ = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
summary: dict = {}


def _fmt_params(params: dict) -> str:
    short = {"clf__": "", "pre__num__impute__": "impute.", "pre__": "bins."}
    out = []
    for k, v in params.items():
        for a, b in short.items():
            if k.startswith(a):
                k = b + k[len(a):]
                break
        out.append(f"{k}={v}")
    return ", ".join(out)


def _ci(v, lo, hi) -> str:
    return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


# --------------------------------------------------------------------------------------------- a+b
def tune(X_tr, y_tr) -> dict:
    """Grid search per model on TRAIN; returns fitted GridSearchCV objects (refit on all TRAIN)."""
    searches, rows, space_rows = {}, [], []
    for name in TUNED:
        gs = GridSearchCV(build(name), SEARCH_SPACES[name], scoring=GRID_SCORING, refit=SELECTION_METRIC,
                          cv=CV, n_jobs=N_JOBS, return_train_score=True)
        t0 = time.time()
        gs.fit(X_tr, y_tr)
        wall = time.time() - t0
        cvr = pd.DataFrame(gs.cv_results_)
        keep = ["params"] + [c for c in cvr.columns if c.startswith(("mean_", "std_", "rank_"))]
        raw = cvr[keep].copy()
        raw["params"] = raw["params"].map(_fmt_params)
        raw.to_csv(TABLES / f"q2_cv_results_{name}.csv", index=False)
        searches[name] = gs
        b = gs.best_index_
        rows.append({
            "model": LABELS[name], "configs": grid_size(name), "best configuration": _fmt_params(gs.best_params_),
            "CV Macro-F1": cvr.loc[b, "mean_test_f1_macro"], "sd": cvr.loc[b, "std_test_f1_macro"],
            "train Macro-F1": cvr.loc[b, "mean_train_f1_macro"],
            "CV ROC-AUC": cvr.loc[b, "mean_test_roc_auc"], "CV PR-AUC": cvr.loc[b, "mean_test_average_precision"],
            "search time (s)": wall})
        for k, v in SEARCH_SPACES[name].items():
            space_rows.append({"model": LABELS[name], "hyperparameter": _fmt_params({k: ""}).rstrip("="),
                               "values": ", ".join(map(str, v))})
    d = cross_validate(build("Dummy"), X_tr, y_tr, cv=CV, scoring=GRID_SCORING, return_train_score=True)
    rows.insert(0, {"model": LABELS["Dummy"], "configs": 1, "best configuration": "strategy=most_frequent",
                    "CV Macro-F1": d["test_f1_macro"].mean(), "sd": d["test_f1_macro"].std(),
                    "train Macro-F1": d["train_f1_macro"].mean(), "CV ROC-AUC": d["test_roc_auc"].mean(),
                    "CV PR-AUC": d["test_average_precision"].mean(), "search time (s)": np.nan})
    save_table(pd.DataFrame(space_rows), "q2_search_spaces")
    best = pd.DataFrame(rows)
    save_table(best, "q2_best_params", precision=3)
    summary["tuning"] = best.round(4).to_dict(orient="records")
    (RESULTS / "q2_best_params.json").write_text(json.dumps(
        {n: searches[n].best_params_ for n in TUNED}, indent=2))
    return searches


def tuning_figures(searches) -> None:
    # LR: CV Macro-F1 vs C, by class weight (color) and imputation (line style)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    cvr = pd.DataFrame(searches["LR"].cv_results_)
    P = pd.DataFrame(list(cvr["params"]))
    P["clf__class_weight"] = [str(p["clf__class_weight"]) for p in cvr["params"]]  # keep None as "None"
    P["score"] = cvr["mean_test_f1_macro"]
    ax = axes[0]
    for (cw, col), (imp, ls) in [((cw, col), (imp, ls)) for cw, col in [("balanced", C[0]), (None, C[1])]
                                 for imp, ls in [("median", "-"), ("normal", "--")]]:
        sel = P[(P["clf__class_weight"].astype(str) == str(cw)) & (P["pre__num__impute__strategy"] == imp)]
        sel = sel.sort_values("clf__C")
        ax.plot(sel["clf__C"], sel["score"], ls=ls, color=col, marker="o", ms=4,
                label=f"class_weight={cw}, {imp} impute")
    ax.set_xscale("log")
    ax.set(xlabel="C (inverse regularization strength)", ylabel="CV Macro-F1", title="(a) Logistic regression")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)

    # kNN: CV Macro-F1 vs k for weights x p, at the best indicator setting
    cvr = pd.DataFrame(searches["kNN"].cv_results_)
    P = pd.DataFrame(list(cvr["params"]))
    P["cv"], P["train"] = cvr["mean_test_f1_macro"], cvr["mean_train_f1_macro"]
    bp = searches["kNN"].best_params_
    P = P[P["pre__num__impute__add_indicator"] == bp["pre__num__impute__add_indicator"]]
    ax = axes[1]
    for (w, col), (p, ls) in [((w, col), (p, ls)) for w, col in [("uniform", C[0]), ("distance", C[1])]
                              for p, ls in [(1, "-"), (2, "--")]]:
        sel = P[(P["clf__weights"] == w) & (P["clf__p"] == p)].sort_values("clf__n_neighbors")
        ax.plot(sel["clf__n_neighbors"], sel["cv"], ls=ls, color=col, marker="o", ms=4,
                label=f"{w} weights, p={p} ({'Manhattan' if p == 1 else 'Euclidean'})")
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 5, 9, 15, 25, 41, 61, 101], labels=["1", "3", "5", "9", "15", "25", "41", "61", "101"])
    ax.minorticks_off()
    ax.set(xlabel="k (neighbours, log scale)", ylabel="CV Macro-F1",
           title=f"(b) k-NN (indicators={bp['pre__num__impute__add_indicator']})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)

    # kNN: train vs CV for the best p, both weightings (bias-variance view)
    ax = axes[2]
    for w, col in [("uniform", C[0]), ("distance", C[1])]:
        sel = P[(P["clf__weights"] == w) & (P["clf__p"] == bp["clf__p"])].sort_values("clf__n_neighbors")
        ax.plot(sel["clf__n_neighbors"], sel["train"], ls=":", color=col, marker="s", ms=4,
                label=f"{w}: training folds")
        ax.plot(sel["clf__n_neighbors"], sel["cv"], ls="-", color=col, marker="o", ms=4,
                label=f"{w}: held-out folds")
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 5, 9, 15, 25, 41, 61, 101], labels=["1", "3", "5", "9", "15", "25", "41", "61", "101"])
    ax.minorticks_off()
    ax.set(xlabel="k (neighbours, log scale)", ylabel="Macro-F1", title=f"(c) k-NN train vs CV (p={bp['clf__p']})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
    fig.tight_layout(w_pad=2.5)
    save_fig(fig, "q2_tuning_lr_knn")

    # Categorical NB: alpha x n_bins heatmaps, one per binning strategy, shared color scale
    cvr = pd.DataFrame(searches["CategoricalNB"].cv_results_)
    P = pd.DataFrame(list(cvr["params"]))
    P["score"] = cvr["mean_test_f1_macro"]
    # color range = the top 0.03 of Macro-F1; anything lower is clipped to the lightest shade
    vmax = P["score"].max()
    vmin = vmax - 0.03
    best = searches["CategoricalNB"].best_params_
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0), sharey=True)
    for ax, strat in zip(axes, ["quantile", "uniform"]):
        M = P[P["pre__strategy"] == strat].pivot(index="clf__alpha", columns="pre__n_bins", values="score")
        im = ax.imshow(np.clip(M.to_numpy(), vmin, vmax), cmap=SEQ, vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.iat[i, j]
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7.5,
                        color="white" if (v - vmin) / (vmax - vmin) > 0.55 else INK)
                if (strat == best["pre__strategy"] and M.index[i] == best["clf__alpha"]
                        and M.columns[j] == best["pre__n_bins"]):
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.6))
        ax.set_xticks(range(M.shape[1]), M.columns)
        ax.set_yticks(range(M.shape[0]), M.index)
        ax.grid(False)
        ax.set(xlabel="number of bins", title=f"{strat} bins")
    axes[0].set_ylabel("alpha (Laplace/Lidstone smoothing)")
    cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02)
    cb.set_label(f"CV Macro-F1 (values < {vmin:.3f} clipped)", color=INK2)
    cb.outline.set_visible(False)
    fig.suptitle("Categorical NB: 5-fold CV Macro-F1 (best cell outlined)", x=0.01, ha="left",
                 fontsize=10, fontweight="bold")
    save_fig(fig, "q2_tuning_nb")


# --------------------------------------------------------------------------------------------- c
def validation_metrics(searches, X_tr, y_tr, X_va, y_va):
    fitted = {"Dummy": build("Dummy").fit(X_tr, y_tr)}
    fitted.update({n: searches[n].best_estimator_ for n in TUNED})
    preds, rows, raw_rows, per_class = {}, [], [], []
    for name in ORDER:
        m = fitted[name]
        prob, pred = m.predict_proba(X_va)[:, 1], m.predict(X_va)
        preds[name] = (pred, prob)
        met = classification_metrics(y_va, pred, prob)
        ci = bootstrap_ci(y_va, pred, prob)
        raw_rows.append({"model": name, **met, "Macro-F1 lo": ci["Macro-F1 CI"][0], "Macro-F1 hi": ci["Macro-F1 CI"][1],
                         "ROC-AUC lo": ci["ROC-AUC CI"][0], "ROC-AUC hi": ci["ROC-AUC CI"][1]})
        rows.append({"model": LABELS[name], "Accuracy": met["Accuracy"], "Balanced acc.": met["Balanced acc."],
                     "Macro-F1 [95% CI]": _ci(met["Macro-F1"], *ci["Macro-F1 CI"]),
                     "ROC-AUC [95% CI]": _ci(met["ROC-AUC"], *ci["ROC-AUC CI"]),
                     "PR-AUC": met["PR-AUC"], "Brier": met["Brier"]})
        for k, cls in [(0, "survived"), (1, "died")]:
            per_class.append({"model": LABELS[name], "class": cls, "Precision": met[f"P {cls}"],
                              "Recall": met[f"R {cls}"], "F1": met[f"F1 {cls}"],
                              "support": int((np.asarray(y_va) == k).sum())})
    save_table(pd.DataFrame(rows), "q2_val_metrics", precision=3)
    pd.DataFrame(raw_rows).to_csv(TABLES / "q2_val_metrics_raw.csv", index=False)
    save_table(pd.DataFrame(per_class), "q2_per_class", precision=3)
    summary["val_metrics"] = pd.DataFrame(raw_rows).round(4).to_dict(orient="records")

    # class-wise errors at the default decision rule
    y = np.asarray(y_va)
    cw = []
    for name in ORDER:
        pred = preds[name][0]
        fn, fp = int(((y == 1) & (pred == 0)).sum()), int(((y == 0) & (pred == 1)).sum())
        cw.append({"model": LABELS[name], "Accuracy": (pred == y).mean(),
                   "missed deaths (FN)": fn, "FN rate (died)": fn / (y == 1).sum(),
                   "false alarms (FP)": fp, "FP rate (survived)": fp / (y == 0).sum()})
    save_table(pd.DataFrame(cw), "q2_classwise_errors", precision=3)

    # ROC + PR curves
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9))
    prev = y.mean()
    axes[0].plot([0, 1], [0, 1], ls="--", color=AXIS, lw=1.2, label="chance = dummy (AUC 0.500)")
    axes[1].axhline(prev, ls="--", color=AXIS, lw=1.2, label=f"prevalence = dummy (AP {prev:.3f})")
    for name in TUNED:
        prob = preds[name][1]
        fpr, tpr, _ = roc_curve(y, prob)
        pr, rc, _ = precision_recall_curve(y, prob)
        met = classification_metrics(y, preds[name][0], prob)
        axes[0].plot(fpr, tpr, color=MODEL_COLORS[name], lw=1.8, label=f"{LABELS[name]} (AUC {met['ROC-AUC']:.3f})")
        axes[1].plot(rc, pr, color=MODEL_COLORS[name], lw=1.8, label=f"{LABELS[name]} (AP {met['PR-AUC']:.3f})")
    axes[0].set(xlabel="false positive rate (1 - specificity)", ylabel="true positive rate (recall, died)",
                title="(a) ROC, validation set", xlim=(0, 1), ylim=(0, 1.01))
    axes[1].set(xlabel="recall (died)", ylabel="precision (died)", title="(b) Precision-recall, validation set",
                xlim=(0, 1), ylim=(0, 1.01))
    for ax in axes:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
    fig.tight_layout(w_pad=3)
    save_fig(fig, "q2_roc_pr")

    # Naive Bayes variant: evidence that Gaussian assumptions do not hold for this representation
    num = X_tr[s2.NUMERIC].astype(float)
    sk = num.apply(lambda c: skew(c.dropna()))
    gnb_pre = fitted["GaussianNB"].named_steps["pre"]
    Z = gnb_pre.transform(X_tr)
    n_binary = int(sum(len(np.unique(Z[:, j])) <= 2 for j in range(Z.shape[1])))
    nbv = []
    for name in ["CategoricalNB", "GaussianNB"]:
        pred, prob = preds[name]
        met = classification_metrics(y_va, pred, prob)
        nbv.append({"variant": LABELS[name], "representation": "binned codes (missing = own bin)"
                    if name == "CategoricalNB" else "standardized numeric + one-hot + 0/1 indicators",
                    "CV Macro-F1": searches[name].best_score_, "VAL Macro-F1": met["Macro-F1"],
                    "VAL ROC-AUC": met["ROC-AUC"], "Brier": met["Brier"], "Log-loss": met["Log-loss"],
                    "% probs <0.01 or >0.99": 100 * np.mean((prob < 0.01) | (prob > 0.99))})
    save_table(pd.DataFrame(nbv), "q2_nb_variant", precision=3)
    summary["nb_variant_evidence"] = {
        "numeric_features": len(s2.NUMERIC), "numeric_abs_skew_gt_1": int((sk.abs() > 1).sum()),
        "most_skewed": sk.abs().sort_values(ascending=False).head(5).round(2).to_dict(),
        "gaussian_nb_input_columns": int(Z.shape[1]), "gaussian_nb_binary_columns": n_binary}
    return fitted, preds


def confusion_figure(preds, extra, y_va) -> None:
    """Row-normalized confusion matrices (counts printed) for the tuned models + one extra variant."""
    items = [(LABELS[n], preds[n][0]) for n in ORDER] + [extra]
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.6))
    y = np.asarray(y_va)
    for ax, (title, pred) in zip(axes.ravel(), items):
        cm = confusion_matrix(y, pred, labels=[0, 1])
        rate = cm / cm.sum(1, keepdims=True)
        ax.imshow(rate, cmap=SEQ, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n{100 * rate[i, j]:.1f}%", ha="center", va="center", fontsize=9,
                        color="white" if rate[i, j] > 0.6 else INK)
        ax.set_xticks([0, 1], ["survived", "died"])
        ax.set_yticks([0, 1], ["survived", "died"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        ax.grid(False)
        ax.set_title(title, fontsize=9)
    fig.suptitle("Validation confusion matrices (count and row %)", x=0.01, ha="left", fontsize=10,
                 fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "q2_confusion_matrices")


# --------------------------------------------------------------------------------------------- d
IV_LABEL = {"none": "none (tuned, no rebalancing)", "class weights": "class weights",
            "oversample": "random oversampling (in-fold)", "undersample": "random undersampling (in-fold)",
            "oof threshold": "threshold moving (OOF-chosen)"}


def imbalance(searches, X_tr, y_tr, X_va, y_va) -> pd.DataFrame:
    rows, fitted = [], {}
    for name in ["LR", "CategoricalNB", "kNN"]:
        params = searches[name].best_params_
        for iv in INTERVENTIONS:
            if not has_intervention(name, iv):
                continue
            est = make_variant(name, params, iv)
            cv = cross_validate(est, X_tr, y_tr, cv=CV, scoring={"f1": "f1_macro", "auc": "roc_auc"},
                                n_jobs=N_JOBS)
            est = make_variant(name, params, iv).fit(X_tr, y_tr)
            fitted[(name, iv)] = est
            prob, pred = est.predict_proba(X_va)[:, 1], est.predict(X_va)
            met = classification_metrics(y_va, pred, prob)
            label = IV_LABEL[iv]
            if iv == "class weights" and name == "CategoricalNB":
                label = "uniform class prior (fit_prior=False)"
            rows.append({"model": name, "intervention": label, "key": iv,
                         "CV Macro-F1": cv["test_f1"].mean(), "CV sd": cv["test_f1"].std(),
                         "CV ROC-AUC": cv["test_auc"].mean(),
                         "threshold": getattr(est, "threshold_", 0.5),
                         "VAL Accuracy": met["Accuracy"], "VAL Macro-F1": met["Macro-F1"],
                         "VAL ROC-AUC": met["ROC-AUC"], "Recall died": met["R died"],
                         "Recall survived": met["R survived"], "Precision died": met["P died"],
                         "% predicted died": 100 * pred.mean()})
    df = pd.DataFrame(rows)
    out = df.drop(columns="key").assign(model=df["model"].map(LABELS))
    save_table(out, "q2_imbalance", precision=3)
    summary["imbalance"] = df.round(4).to_dict(orient="records")

    # dumbbell: recall per class for each intervention (one shared row per intervention)
    models = ["LR", "CategoricalNB", "kNN"]
    row_label = {"none": "none (tuned,\nno rebalancing)", "class weights": "class weights\n(NB: uniform prior)",
                 "oversample": "random oversampling\n(in-fold)", "undersample": "random undersampling\n(in-fold)",
                 "oof threshold": "threshold moving\n(OOF-chosen)"}
    ypos = {iv: len(INTERVENTIONS) - 1 - i for i, iv in enumerate(INTERVENTIONS)}
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.15, right=0.97, wspace=0.28, bottom=0.25, top=0.9)
    for ax, name in zip(axes, models):
        sub = df[df["model"] == name]
        for iv in INTERVENTIONS:
            r = sub[sub["key"] == iv]
            if r.empty:
                ax.text(0.5, ypos[iv], "not applicable", ha="center", va="center", fontsize=7.5, color=INK2)
                continue
            r = r.iloc[0]
            ax.plot([r["Recall died"], r["Recall survived"]], [ypos[iv]] * 2, color=AXIS, lw=1.5, zorder=1)
            ax.text(1.0, ypos[iv] + 0.3, f"Macro-F1 {r['VAL Macro-F1']:.3f}", ha="right", va="center",
                    fontsize=7, color=INK2)
        yv = sub["key"].map(ypos)
        ax.scatter(sub["Recall died"], yv, s=40, color=INK, zorder=3, label="recall, died (sensitivity)")
        ax.scatter(sub["Recall survived"], yv, s=40, facecolor="white", edgecolor=INK, lw=1.4, zorder=3,
                   label="recall, survived (specificity)")
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, len(INTERVENTIONS) - 0.4)
        ax.set_title(LABELS[name], pad=6)
        ax.set_xlabel("validation recall")
    axes[0].set_yticks(list(ypos.values()), [row_label[iv] for iv in ypos], fontsize=7.5)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2)
    save_fig(fig, "q2_imbalance")
    return df, fitted


def threshold_figure(fitted, y_tr, X_va, y_va, name="LR") -> None:
    est = fitted[(name, "oof threshold")]
    oof = threshold_curve(y_tr, est.oof_prob_)
    val = threshold_curve(y_va, est.predict_proba(X_va)[:, 1])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    series = [("Macro-F1", C[0]), ("R died", C[1]), ("P died", C[2]), ("Accuracy", C[3])]
    names = {"Macro-F1": "Macro-F1", "R died": "recall (died)", "P died": "precision (died)", "Accuracy": "accuracy"}
    for col, color in series:
        ax.plot(oof["threshold"], oof[col], color=color, lw=1.8, label=f"{names[col]}, training OOF")
    ax.plot(val["threshold"], val["Macro-F1"], color=C[0], lw=1.2, ls="--", label="Macro-F1, validation")
    ax.axvline(0.5, color=AXIS, lw=1, ls=":")
    ax.axvline(est.threshold_, color=INK2, lw=1, ls="--")
    ax.text(est.threshold_, 1.02, f"chosen t = {est.threshold_:.2f}", ha="center", fontsize=8, color=INK2,
            transform=ax.get_xaxis_transform())
    ax.text(0.5, 1.02, "default 0.5", ha="center", fontsize=8, color=INK2, transform=ax.get_xaxis_transform())
    ax.set(xlabel="decision threshold on P(died)", ylabel="score", xlim=(0.05, 0.95), ylim=(0, 1))
    ax.set_title(f"Threshold moving for {LABELS[name].lower()} (no class weights)", pad=16)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    save_fig(fig, "q2_threshold")
    summary["threshold"] = {"model": name, "threshold": est.threshold_,
                            "oof_macro_f1_at_t": float(oof.loc[oof.threshold == est.threshold_, "Macro-F1"].iloc[0]),
                            "oof_macro_f1_at_0.5": float(oof.loc[oof.threshold == 0.5, "Macro-F1"].iloc[0])}


# --------------------------------------------------------------------------------------------- e
def finalize(searches, imb: pd.DataFrame) -> dict:
    """Finalized Q2 candidate = highest CV Macro-F1 among all tuned models and imbalance variants
    (TRAIN folds only; VAL plays no part in the choice)."""
    cands = [{"model": n, "intervention": "grid best", "cv": searches[n].best_score_} for n in TUNED]
    cands += [{"model": r["model"], "intervention": r["key"], "cv": r["CV Macro-F1"]} for _, r in imb.iterrows()]
    best = max(cands, key=lambda c: c["cv"])
    out = {"model": best["model"], "intervention": best["intervention"], "cv_macro_f1": best["cv"],
           "params": searches[best["model"]].best_params_,
           "rule": "highest 5-fold CV Macro-F1 on TRAIN among tuned models and imbalance variants"}
    (RESULTS / "q2_finalized.json").write_text(json.dumps(out, indent=2))
    summary["finalized"] = out
    return out


def _age_band(a):
    return pd.cut(a, [0, 50, 65, 80, 200], right=False, labels=["<50", "50-64", "65-79", "80+"])


def _missing_band(n):
    return pd.cut(n, [-1, 2, 5, 14], labels=["0-2", "3-5", "6+"])


def error_analysis(final, searches, fitted_imb, X_tr, y_tr, X_va, y_va) -> None:
    name, iv = final["model"], final["intervention"]
    est = searches[name].best_estimator_ if iv == "grid best" else fitted_imb[(name, iv)]
    thr = getattr(est, "threshold_", 0.5)
    prob, pred = est.predict_proba(X_va)[:, 1], est.predict(X_va)
    y = np.asarray(y_va)
    full = s2.load_clean().set_index(s2.ID).loc[X_va.index]  # excluded columns only for diagnosis
    groups = s2.get_groups("val")
    d = X_va.copy()
    d["y"], d["p"], d["pred"] = y, prob, pred
    d["n_missing"] = X_va[s2.LABS_AND_VITALS].isna().sum(axis=1)
    d["dnr_raw"], d["slos"] = full["dnr"], full["slos"]
    d["race"], d["income"] = groups["race"], groups["income"]
    d["outcome"] = np.select([(d.y == 1) & (d.pred == 1), (d.y == 1) & (d.pred == 0),
                              (d.y == 0) & (d.pred == 0)], ["TP", "FN", "TN"], "FP")

    # reference values from TRAIN only
    aps_surv = float(X_tr.loc[y_tr == 0, "aps"].median())
    aps_died = float(X_tr.loc[y_tr == 1, "aps"].median())
    grp_mort = y_tr.groupby(X_tr["dzgroup"]).mean()
    low_mort = set(grp_mort[grp_mort < 0.15].index)
    high_mort = set(grp_mort[grp_mort > 0.35].index)

    def category(r):
        """First matching rule wins; every rule uses model inputs only (thresholds from TRAIN)."""
        if abs(r.p - thr) < 0.10:
            return "borderline (|p - t| < 0.10)"
        if r.n_missing >= 6:
            return "sparse record (6+ labs/vitals missing)"
        if r.outcome == "FN":
            if r.aps < aps_died and r.scoma < 44 and not (pd.notna(r.prg2m) and r.prg2m < 0.5):
                return "stable-looking at day 3 (APS < death median, no coma, prg2m >= 0.5)"
            if r.dzgroup in low_mort:
                return "low-mortality disease group"
            return "other"
        if r.aps >= aps_died or r.scoma >= 44:
            return "high-acuity survivor (APS >= death median or coma)"
        if r.ca == "metastatic" or (pd.notna(r.prg2m) and r.prg2m <= 0.25):
            return "pessimistic prognosis (metastatic or prg2m <= 0.25)"
        if r.dzgroup in high_mort:
            return "high-mortality disease group"
        return "other"

    err = d[d.outcome.isin(["FN", "FP"])].copy()
    err["category"] = err.apply(category, axis=1)

    # profile of errors against correct predictions of the same true class
    prof_rows = [
        ("n patients", lambda g: len(g), "{:.0f}"),
        ("mean P(died)", lambda g: g.p.mean(), "{:.3f}"),
        ("age, mean", lambda g: g.age.mean(), "{:.1f}"),
        ("APS (acute physiology), median", lambda g: g.aps.median(), "{:.0f}"),
        ("coma score > 0, %", lambda g: 100 * (g.scoma > 0).mean(), "{:.1f}"),
        ("metastatic cancer, %", lambda g: 100 * (g.ca == "metastatic").mean(), "{:.1f}"),
        ("physician 2-month survival estimate, median", lambda g: g.prg2m.median(), "{:.2f}"),
        ("DNR at study entry, %", lambda g: 100 * g.dnr_at_entry.mean(), "{:.1f}"),
        ("labs/vitals missing, mean count", lambda g: g.n_missing.mean(), "{:.2f}"),
        ("[diagnostic] DNR placed after entry, %", lambda g: 100 * (g.dnr_raw == "dnr after sadm").mean(), "{:.1f}"),
        ("[diagnostic] length of stay, median days", lambda g: g.slos.median(), "{:.0f}"),
    ]
    cols = {"TP": "died, predicted died (TP)", "FN": "died, missed (FN)",
            "TN": "survived, correct (TN)", "FP": "survived, false alarm (FP)"}
    prof = pd.DataFrame({"characteristic": [r[0] for r in prof_rows]})
    for k, lab in cols.items():
        g = d[d.outcome == k]
        prof[lab] = [fmt.format(f(g)) for _, f, fmt in prof_rows]
    save_table(prof, "q2_error_profiles")

    # category table
    fixes = {
        "borderline (|p - t| < 0.10)": "report calibrated probabilities instead of a hard label; choose t by "
                                       "clinical cost of a miss vs a false alarm",
        "sparse record (6+ labs/vitals missing)": "model missingness patterns explicitly (indicator interactions, "
                                                  "NaN-aware trees in Q4); clinical-normal imputation",
        "stable-looking at day 3 (APS < death median, no coma, prg2m >= 0.5)":
            "not recoverable from day-3 inputs; needs time-updated physiology or care-limitation "
            "information at the time of prediction",
        "low-mortality disease group": "disease-group prior pulls risk down; group-specific calibration or "
                                       "interaction terms (disease group x APS)",
        "high-acuity survivor (APS >= death median or coma)": "non-linear effects / interactions (APS x disease "
                                                             "group, coma x age): tree ensembles in Q4",
        "pessimistic prognosis (metastatic or prg2m <= 0.25)": "separate in-hospital risk from long-term "
                                                              "prognosis: in-hospital death is not 6-month death",
        "high-mortality disease group": "disease-group prior pushes risk up; interaction terms or trees (Q4)",
        "other": "no single input explains these; more data or richer features",
    }
    cat = (err.groupby(["outcome", "category"])
           .agg(n=("p", "size"), median_p=("p", "median"),
                dnr_after=("dnr_raw", lambda s: 100 * (s == "dnr after sadm").mean()),
                median_slos=("slos", "median"))
           .reset_index())
    cat["share of this error type, %"] = 100 * cat["n"] / cat.groupby("outcome")["n"].transform("sum")
    cat["proposed fix"] = cat["category"].map(fixes)
    cat = cat.rename(columns={"outcome": "error", "median_p": "median P(died)",
                              "dnr_after": "[diag.] DNR after entry, %", "median_slos": "[diag.] median stay (days)"})
    cat = cat.sort_values(["error", "n"], ascending=[True, False])
    cat = cat[["error", "category", "n", "share of this error type, %", "median P(died)",
               "[diag.] DNR after entry, %", "[diag.] median stay (days)", "proposed fix"]]
    save_table(cat, "q2_error_categories", precision=2)

    # >= 10 concrete misclassified patients: the most confident misses and false alarms
    show = pd.concat([err[err.outcome == "FN"].nsmallest(6, "p"), err[err.outcome == "FP"].nlargest(6, "p")])
    ex = pd.DataFrame({
        "id": show.index, "error": show.outcome, "P(died)": show.p, "age": show.age.round(0),
        "disease group": show.dzgroup, "cancer": show.ca, "APS": show.aps, "coma": show.scoma,
        "prg2m": show.prg2m, "missing labs": show.n_missing, "category": show.category,
        "[diag.] DNR": show.dnr_raw.str.replace("dnr ", "", regex=False), "[diag.] stay": show.slos})
    save_table(ex, "q2_misclassified", precision=2)
    err.drop(columns=["race", "income"]).to_csv(TABLES / "q2_misclassified_all.csv")

    # error rates by subgroup (clinical attributes + audit-only sensitive attributes)
    d["age band"] = _age_band(d["age"])
    d["missing labs"] = _missing_band(d["n_missing"])
    d["DNR at entry"] = d["dnr_at_entry"].map({0.0: "no", 1.0: "yes"})
    sub_rows = []
    for attr, col in [("disease group", "dzgroup"), ("age band", "age band"), ("cancer", "ca"),
                      ("DNR at entry", "DNR at entry"), ("missing labs/vitals", "missing labs"),
                      ("race (audit only)", "race"), ("income (audit only)", "income")]:
        g = d.groupby(col, observed=True, sort=True)
        for lev, gg in g:
            n, deaths = len(gg), int(gg.y.sum())
            errs = int((gg.y != gg.pred).sum())
            fn = int(((gg.y == 1) & (gg.pred == 0)).sum())
            fp = int(((gg.y == 0) & (gg.pred == 1)).sum())
            lo, hi = wilson(errs, n)
            flo, fhi = wilson(fn, deaths) if deaths else (np.nan, np.nan)
            plo, phi = wilson(fp, n - deaths) if n - deaths else (np.nan, np.nan)
            sub_rows.append({"attribute": attr, "group": str(lev), "n": n, "mortality %": 100 * deaths / n,
                             "accuracy %": 100 * (1 - errs / n), "error %": 100 * errs / n,
                             "error lo": 100 * lo, "error hi": 100 * hi,
                             "missed deaths % (FNR)": 100 * fn / deaths if deaths else np.nan,
                             "FNR lo": 100 * flo, "FNR hi": 100 * fhi,
                             "false alarms % (FPR)": 100 * fp / (n - deaths) if n - deaths else np.nan,
                             "FPR lo": 100 * plo, "FPR hi": 100 * phi})
    sub = pd.DataFrame(sub_rows)
    sub.to_csv(TABLES / "q2_error_by_subgroup_raw.csv", index=False)
    save_table(sub[["attribute", "group", "n", "mortality %", "accuracy %", "missed deaths % (FNR)",
                    "false alarms % (FPR)"]], "q2_error_by_subgroup", precision=1)

    overall = {"error %": 100 * (y != pred).mean(),
               "FNR": 100 * ((y == 1) & (pred == 0)).sum() / (y == 1).sum(),
               "FPR": 100 * ((y == 0) & (pred == 1)).sum() / (y == 0).sum()}
    summary["error_analysis"] = {
        "model": name, "intervention": iv, "threshold": thr, "n_errors": int(len(err)),
        "n_FN": int((err.outcome == "FN").sum()), "n_FP": int((err.outcome == "FP").sum()),
        "overall": overall, "aps_median_train_survivors": aps_surv, "aps_median_train_deaths": aps_died}

    # figure: FNR and FPR per subgroup with Wilson intervals
    sub = sub[sub["n"] >= 30].reset_index(drop=True)
    labels, ypos, yv, heads = [], [], 0, []
    for attr, gg in sub.groupby("attribute", sort=False):
        heads.append((yv, attr))
        yv += 1
        for i in gg.index:
            labels.append(f"{sub.at[i, 'group']} (n={sub.at[i, 'n']})".replace("$", r"\$"))
            ypos.append(yv)
            yv += 1
        yv += 0.4
    ypos = -np.asarray(ypos, dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 0.21 * yv + 1.2), sharey=True)
    color = MODEL_COLORS[name]
    for ax, (col, lo, hi, ref, title) in zip(axes, [
            ("missed deaths % (FNR)", "FNR lo", "FNR hi", overall["FNR"], "(a) Missed deaths (FNR, % of deaths)"),
            ("false alarms % (FPR)", "FPR lo", "FPR hi", overall["FPR"], "(b) False alarms (FPR, % of survivors)")]):
        ax.hlines(ypos, sub[lo], sub[hi], color=AXIS, lw=2)
        ax.scatter(sub[col], ypos, s=28, color=color, zorder=3)
        ax.axvline(ref, color=INK2, lw=1, ls="--")
        ax.text(ref, 1.0, f" overall {ref:.1f}%", fontsize=7.5, color=INK2, transform=ax.get_xaxis_transform(),
                va="bottom")
        ax.set_title(title, pad=14)
        ax.set_xlabel("% with 95% Wilson interval")
        ax.set_xlim(0, 100)
    axes[0].set_yticks(ypos, labels, fontsize=7.5)
    for y0, attr in heads:
        axes[0].text(-0.02, -y0, attr, transform=axes[0].get_yaxis_transform(), ha="right", va="center",
                     fontsize=8, fontweight="bold", color=INK)
    axes[0].tick_params(axis="y", pad=2)
    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "q2_error_subgroups")


# ---------------------------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    TABLES.mkdir(parents=True, exist_ok=True)
    X_tr, y_tr, X_va, y_va = s2.get_dev()
    summary["sizes"] = {"train": len(X_tr), "val": len(X_va), "features": X_tr.shape[1],
                        "train_mortality": float(y_tr.mean()), "val_mortality": float(y_va.mean())}
    searches = tune(X_tr, y_tr)
    tuning_figures(searches)
    fitted, preds = validation_metrics(searches, X_tr, y_tr, X_va, y_va)
    imb, fitted_imb = imbalance(searches, X_tr, y_tr, X_va, y_va)
    threshold_figure(fitted_imb, y_tr, X_va, y_va)
    lr_thr = fitted_imb[("LR", "oof threshold")]
    confusion_figure(preds, (f"LR, threshold {lr_thr.threshold_:.2f} (OOF)", lr_thr.predict(X_va)), y_va)
    final = finalize(searches, imb)
    error_analysis(final, searches, fitted_imb, X_tr, y_tr, X_va, y_va)
    summary["runtime_s"] = round(time.time() - t0, 1)
    summary["seed"] = SEED
    (RESULTS / "q2_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=1, default=str)[:8000])


if __name__ == "__main__":
    main()
