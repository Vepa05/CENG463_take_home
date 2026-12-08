"""Post-hoc diagnostic, not used for selection: logistic regression with its missing-value indicators left
unscaled.

The frozen logistic regression standardizes its 0/1 missing-value indicators together with the numeric
columns (src/preprocessing.py, linear family), so the indicator of a lab that is rarely missing in TRAIN
jumps by many sd when the lab is blanked. This script refits the frozen LR candidate (same C, same
out-of-fold threshold rule) with one change: the imputed numeric and binary values are standardized as
before, while the indicators stay 0/1. It then repeats the Q5b robustness curve with the same masks.

Development data only (TRAIN for CV, VAL for the robustness curve). It reads the frozen candidate from
results/frozen_selection.json but changes nothing there, never loads TEST, and its result is not fed back
into the selection.

Run: python -m src.q5_posthoc_indicators
Outputs: results/q5_posthoc_summary.json, results/tables/q5_posthoc_indicators*, results/figures/q5_posthoc_indicators.*
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import support2 as s2
from src.config import N_JOBS, RESULTS, SEED, TABLES
from src.evaluation import CV, classification_metrics
from src.models import make_candidate
from src.preprocessing import ClinicalImputer
from src.q5_selection import MISSING_LEVELS, ROBUST_REPEATS, _corrupt, _draws
from src.reporting import AXIS, INK2, MODEL_COLORS, save_fig, save_table

LABEL = "Logistic regression, indicators unscaled (post-hoc)"


class ScaleValuesOnly(TransformerMixin, BaseEstimator):
    """Standardize the first n_values columns (the imputed values) and pass the rest (0/1 indicators) through."""

    def __init__(self, n_values: int):
        self.n_values = n_values

    def fit(self, X, y=None):
        self.scaler_ = StandardScaler().fit(np.asarray(X, float)[:, :self.n_values])
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        return np.hstack([self.scaler_.transform(X[:, :self.n_values]), X[:, self.n_values:]])

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def unscaled_indicator_preprocessor(impute: str = "median"):
    """The linear-family preprocessor of src/preprocessing.py with one change: indicators are not scaled."""
    num_all = list(s2.NUMERIC) + list(s2.BINARY)
    num = Pipeline([("impute", ClinicalImputer(impute, True)), ("scale", ScaleValuesOnly(len(num_all)))])
    cat = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                    ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                                             sparse_output=False))])
    return ColumnTransformer([("num", num, num_all), ("cat", cat, list(s2.CATEGORICAL))],
                             verbose_feature_names_out=False)


def frozen_lr_spec() -> dict:
    frozen = json.loads((RESULTS / "frozen_selection.json").read_text())
    return next(c for c in frozen["candidates"] if c["model"] == "LR")


def build_variant(spec: dict):
    est = make_candidate(spec)  # OOFThresholdClassifier(Pipeline(pre, clf)) with the frozen C and rule
    impute = spec["params"].get("pre__num__impute__strategy", "median")
    return est.set_params(estimator__pre=unscaled_indicator_preprocessor(impute))


def indicator_shift(model, X_tr) -> pd.DataFrame:
    """Log-odds change when each lab is blanked, through its indicator only (the indicator is now 0 -> 1)."""
    pipe = model.estimator_
    names = list(pipe.named_steps["pre"].get_feature_names_out())
    coef = pipe.named_steps["clf"].coef_[0]
    rows = [{"lab/vital": lab, "missing in TRAIN (%)": 100 * float(X_tr[lab].isna().mean()),
             "coefficient (0/1 indicator)": coef[names.index(f"missing_{lab}")],
             "log-odds change when blanked": coef[names.index(f"missing_{lab}")]}
            for lab in s2.LABS_AND_VITALS]
    return pd.DataFrame(rows).sort_values("log-odds change when blanked", key=np.abs, ascending=False)


def main() -> None:
    X_tr, y_tr, X_va, y_va = s2.get_dev()
    spec = frozen_lr_spec()
    variant = build_variant(spec)
    frozen = make_candidate(spec)

    # CV on TRAIN: the same 5 folds as the Q2 numbers, and the same 5x5 repeated folds as Q5a
    cv = {}
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    for name, est in (("frozen", frozen), ("unscaled", variant)):
        s5 = cross_validate(est, X_tr, y_tr, cv=CV, scoring="f1_macro", n_jobs=N_JOBS)["test_score"]
        s25 = cross_validate(est, X_tr, y_tr, cv=rcv, scoring="f1_macro", n_jobs=N_JOBS)["test_score"]
        cv[name] = {"cv5_mean": float(s5.mean()), "cv5_sd": float(s5.std()),
                    "rcv_mean": float(s25.mean()), "rcv_sd": float(s25.std())}
        print(f"{name}: CV {s5.mean():.4f} +/- {s5.std():.4f}; repeated CV {s25.mean():.4f} +/- {s25.std():.4f}")

    # robustness on VAL with the Q5b masks (same seeds, so the curves are paired with Figure q5_robustness)
    models = {"LR": clone(frozen).fit(X_tr, y_tr), "LR unscaled": clone(variant).fit(X_tr, y_tr)}
    yv = y_va.to_numpy()
    labs = s2.LABS_AND_VITALS
    rows = []
    for r in range(ROBUST_REPEATS):
        U, u_aps, _ = _draws(r, len(X_va))
        for scenario in ("missing labs", "missing labs + aps"):
            for sev in MISSING_LEVELS:
                Xc = _corrupt(X_va, scenario, sev, U, u_aps)
                for name, m in models.items():
                    pred, prob = m.predict(Xc), m.predict_proba(Xc)[:, 1]
                    met = classification_metrics(yv, pred, prob)
                    rows.append({"scenario": scenario, "severity": sev, "repeat": r, "model": name,
                                 "Macro-F1": met["Macro-F1"], "ROC-AUC": met["ROC-AUC"],
                                 "Recall died": met["R died"], "% predicted died": 100 * pred.mean()})
    raw = pd.DataFrame(rows)
    raw.to_csv(TABLES / "q5_posthoc_indicators_raw.csv", index=False)

    # the published Q5b curves of the other models, for the figure (same masks)
    q5 = pd.read_csv(TABLES / "q5_robustness_raw.csv")
    check = (q5[(q5.model == "LR") & (q5.scenario.isin(["missing labs", "missing labs + aps"]))]
             .groupby(["scenario", "severity"])["Macro-F1"].mean())
    mine = raw[raw.model == "LR"].groupby(["scenario", "severity"])["Macro-F1"].mean()
    assert np.allclose(check.to_numpy(), mine.loc[check.index].to_numpy(), atol=1e-9), "masks do not match Q5b"

    agg = raw.groupby(["scenario", "model", "severity"])[["Macro-F1", "ROC-AUC", "Recall died",
                                                          "% predicted died"]].agg(["mean", "std"])
    clean = raw[raw.severity == 0].groupby("model")["Macro-F1"].mean()
    table, drops = [], {}
    for scenario in ("missing labs", "missing labs + aps"):
        sub = raw[(raw.scenario == scenario) & (raw.severity > 0)]
        drops[scenario] = (clean - sub.groupby("model")["Macro-F1"].mean()).to_dict()
    for name in models:
        a = agg.loc[("missing labs", name)]
        row = {"model": name}
        for sev in MISSING_LEVELS:
            row[f"{int(sev * 100)}%"] = a.loc[sev, ("Macro-F1", "mean")]
        row["mean drop"] = drops["missing labs"][name]
        row["mean drop, aps also blanked"] = drops["missing labs + aps"][name]
        row["recall died at 60%"] = a.loc[MISSING_LEVELS[-1], ("Recall died", "mean")]
        table.append(row)
    save_table(pd.DataFrame(table), "q5_posthoc_indicators", precision=3)

    shift = indicator_shift(models["LR unscaled"], X_tr)
    save_table(shift, "q5_posthoc_indicator_shift", precision=3)

    curves = {f"{sc}|{name}|{sev}": {k: float(agg.loc[(sc, name, sev), (k, "mean")])
                                     for k in ("Macro-F1", "ROC-AUC", "Recall died", "% predicted died")}
              for sc in ("missing labs", "missing labs + aps") for name in models for sev in MISSING_LEVELS}
    summary = {"note": "post-hoc diagnostic on TRAIN (CV) and VAL only; not a candidate, not used for selection",
               "change": "indicators left 0/1; imputed numeric and binary values standardized as before; "
                         "same C, class weights, imputation and out-of-fold threshold rule as the frozen LR",
               "threshold_train_fit": {k: float(m.threshold_) for k, m in models.items()},
               "cv": cv, "mean_drop": drops, "curves": curves,
               "indicator_logodds_sum": float(shift["log-odds change when blanked"].sum()),
               "indicator_logodds_temp": float(shift.set_index("lab/vital").loc["temp",
                                                                               "log-odds change when blanked"]),
               "repeats": ROBUST_REPEATS, "seed": SEED}
    (RESULTS / "q5_posthoc_summary.json").write_text(json.dumps(summary, indent=2))

    # figure: the Q5b panel (a) curves plus the post-hoc variant
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))
    x = 100 * np.asarray(MISSING_LEVELS)
    for ax, metric, title in ((axes[0], "Macro-F1", "(a) Macro-F1, lab/vital values missing (MCAR)"),
                              (axes[1], "% predicted died", "(b) Share predicted to die, same masks")):
        q5m = q5[q5.scenario == "missing labs"].groupby(["model", "severity"])[metric].mean()
        for name, ls in (("RF", "-"), ("AdaBoost", "-"), ("LR, no indicators", ":")):
            color = MODEL_COLORS.get(name, MODEL_COLORS["LR"])
            lab = {"RF": "Random forest", "AdaBoost": "AdaBoost",
                   "LR, no indicators": "Logistic regression, no indicators (diagnostic)"}[name]
            ax.plot(x, q5m.loc[name].to_numpy(), color=color, ls=ls, lw=1.4, marker="o", ms=3.5,
                    mfc="white" if ls == ":" else color, label=lab)
        for name, ls, lab in (("LR", "--", "Logistic regression (frozen, indicators scaled)"),
                              ("LR unscaled", "-", LABEL)):
            m = [agg.loc[("missing labs", name, s), (metric, "mean")] for s in MISSING_LEVELS]
            sd = [agg.loc[("missing labs", name, s), (metric, "std")] for s in MISSING_LEVELS]
            ax.plot(x, m, color=MODEL_COLORS["LR"], ls=ls, lw=2.0 if ls == "-" else 1.6, marker="o", ms=4,
                    label=lab)
            ax.fill_between(x, np.subtract(m, sd), np.add(m, sd), color=MODEL_COLORS["LR"], alpha=0.10, lw=0)
        ax.set_title(title)
        ax.set_xlabel("share of observed values blanked (%)")
    axes[0].set_ylabel("Macro-F1 (VAL, mean of 10 masks)")
    axes[1].set_ylabel("% of VAL patients predicted 'died'")
    axes[1].axhline(100 * float(y_va.mean()), color=AXIS, lw=1.2, ls=":")
    axes[1].text(0.02, 0.04, f"dotted: VAL prevalence ({100 * y_va.mean():.1f}%)", transform=axes[1].transAxes,
                 ha="left", va="bottom", fontsize=7.5, color=INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=2.2)
    save_fig(fig, "q5_posthoc_indicators")
    print(pd.DataFrame(table).round(3).to_string(index=False))
    print(shift.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
