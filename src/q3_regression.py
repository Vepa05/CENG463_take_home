"""Question 3: regression, regularization and generalization on Superconductivity (critical temperature, K).

Group-aware protocol: a composition group (one distinct feature vector; src/superconductivity.py) never
straddles TRAIN/VAL/TEST or two CV folds. CV = 5-fold GroupKFold, shuffled with seed 463. Every model is a
Pipeline that starts with StandardScaler, refit inside each fold (a no-op for the trees, whose splits are
invariant to monotone rescaling; kept so every model shares one contract). Hyperparameters are tuned by CV
RMSE on TRAIN; VAL is used for complexity curves, the comparison and the error analysis. Statistics that
use Tc come from TRAIN only; label-free structure (duplicates, groups) is audited on all rows because the
split needs it. The TEST partition is never read here: src/q3_final_test.py evaluates the frozen
candidates (results/q3_frozen.json) once.

Run: python -m src.q3_regression
Outputs: results/tables/q3_*, results/figures/q3_*, results/q3_summary.json, results/q3_frozen.json
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from joblib import Parallel, delayed
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Lasso, LinearRegression, Ridge, lasso_path
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, cross_validate, learning_curve
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src import superconductivity as sc
from src.config import DATA_RAW, DATASETS, N_JOBS, RESULTS, SEED, TABLES
from src.data import sha256_of
from src.evaluation import bootstrap_regression, regression_metrics
from src.models import pipeline_fingerprint
from src.reporting import AXIS, C, DIVERGING, INK, INK2, save_fig, save_table

T = sc.TARGET
CV = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}
MODELS = ["Dummy", "OLS", "Ridge", "Lasso", "DT", "RF"]
LABELS = {"Dummy": "Dummy (mean)", "OLS": "OLS", "Ridge": "Ridge", "Lasso": "Lasso", "DT": "Decision tree",
          "RF": "Random forest", "Ridge-log": "Ridge, log(1+Tc) target (diagnostic)"}
COLORS = {"Dummy": "#8c8c8c", "OLS": C[0], "Ridge": C[1], "Lasso": C[2], "DT": C[4], "RF": C[5],
          "Ridge-log": C[3]}
FAM_COLORS = dict(zip(sc.FAMILY_ORDER, [C[0], C[3], C[2], C[1], C[6], "#9a9a9a"]))
SPACES = {
    "Dummy": {},
    "OLS": {},
    "Ridge": {"reg__alpha": list(np.logspace(-3, 4, 29))},
    "Lasso": {"reg__alpha": list(np.logspace(-4, 1, 21))},
    "DT": {"reg__max_depth": [2, 4, 6, 8, 10, 12, 14, 16, 20, 25, None],
           "reg__min_samples_leaf": [1, 2, 5, 10, 20, 50]},
    "RF": {"reg__max_features": [0.05, 0.1, 0.2, 0.33, 0.5], "reg__min_samples_leaf": [1, 3, 10]},
}
FIXED = {"Dummy": "strategy=mean", "OLS": "fit_intercept=True",
         "Ridge": "solver=auto", "Lasso": "max_iter=300000, precompute=True (Gram matrix)",
         "DT": "criterion=squared_error, random_state=463",
         "RF": "n_estimators=200, bootstrap=True, random_state=463"}
DEPTHS = list(range(1, 31))
BV_DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]
BV_REPEATS, BV_RF_REPEATS = 30, 20
POLY = {10: [1, 2, 3, 4], 20: [1, 2, 3]}
N_FEATURES = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 70, 81]
STABILITY_B = 200
LASSO_MAX_ITER = 300_000  # coordinate descent needs ~68k iterations at alpha=1e-4 (near-collinear features)
summary: dict = {}
_T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - _T0:6.0f}s] {msg}", flush=True)


def factory(name: str) -> Pipeline:
    reg = {"Dummy": lambda: DummyRegressor(strategy="mean"),
           "OLS": LinearRegression,
           "Ridge": Ridge,
           "Lasso": lambda: Lasso(max_iter=LASSO_MAX_ITER, precompute=True),
           "DT": lambda: DecisionTreeRegressor(random_state=SEED),
           "RF": lambda: RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=1)}[name]()
    return Pipeline([("scale", StandardScaler()), ("reg", reg)])


def build(name: str, params: dict | None = None) -> Pipeline:
    return factory(name).set_params(**(params or {}))


def pooled_within_sd(df: pd.DataFrame) -> float:
    """sd of Tc around its composition-group mean, pooled over groups with repeats (K). Identical inputs,
    different Tc: no function of the features can explain this part, so it is a floor for the RMSE."""
    g = df.groupby("group")[T]
    n = g.transform("count")
    rep = n > 1
    dev = (df[T] - g.transform("mean"))[rep]
    dof = (g.count()[g.count() > 1] - 1).sum()
    return float(np.sqrt((dev ** 2).sum() / dof))


def _ci(v, lo, hi, d=2) -> str:
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


# --------------------------------------------------------------------------------------------- a: audit
def audit(full, tr, va):
    feats = sc.feature_names(full)
    split = pd.read_csv(sc.SPLIT_FILE)
    g = full["group"]
    k = g.map(g.value_counts())
    per_group = full.groupby("group")["material"].nunique()
    big = full.groupby("group").agg(material=("material", "first"), n=("row", "size")).nlargest(1, "n").iloc[0]
    y = tr[T]
    floor = pooled_within_sd(tr)
    gt = tr.groupby("group")[T].agg(["size", "min", "max"]).nlargest(1, "size")
    big_tr = tr.loc[tr["group"] == gt.index[0], "material"].iloc[0]
    rows = [
        ("all rows, label-free", "rows (measurements)", f"{len(full):,}"),
        ("all rows, label-free", "features (numeric, computed from the formula)", str(len(feats))),
        ("all rows, label-free", "missing cells", str(int(full[feats].isna().sum().sum()))),
        ("all rows, label-free", "negative or non-finite feature values (all features are counts, masses, "
         "means, ranges or entropies of element properties, so >= 0)",
         str(int((full[feats] < 0).sum().sum() + (~np.isfinite(full[feats].to_numpy())).sum()))),
        ("all rows, label-free", "rows whose feature vector occurs more than once", f"{int((k > 1).sum()):,}"),
        ("all rows, label-free", "distinct formula strings", f"{full['material'].nunique():,}"),
        ("all rows, label-free", "composition groups (distinct feature vectors)", f"{g.nunique():,}"),
        ("all rows, label-free", "groups that merge several formula strings", str(int((per_group > 1).sum()))),
        ("all rows, label-free", "largest group", f"{big['material']} ({big['n']} rows)"),
        ("TRAIN", "exact duplicate rows (features and Tc)", str(int(tr[feats + [T]].duplicated().sum()))),
        ("TRAIN", "Tc min / median / mean / max (K)", f"{y.min():.4g} / {y.median():.1f} / {y.mean():.1f} / {y.max():.0f}"),
        ("TRAIN", "Tc sd (K) / skewness", f"{y.std():.1f} / {y.skew():.2f}"),
        ("TRAIN", "rows with Tc <= 0 K (impossible)", str(int((y <= 0).sum()))),
        ("TRAIN", "rows with Tc < 1 K", str(int((y < 1).sum()))),
        ("TRAIN", "largest group: rows, Tc range (K)",
         f"{big_tr}: {int(gt['size'].iloc[0])} rows, {gt['min'].iloc[0]:.1f}-{gt['max'].iloc[0]:.1f}"),
        ("TRAIN", "pooled within-composition sd of Tc (K)", f"{floor:.2f}"),
        ("TRAIN", "features with |skewness| > 1", str(int((tr[feats].skew().abs() > 1).sum()))),
    ]
    save_table(pd.DataFrame(rows, columns=["scope", "item", "value"]), "q3_audit")
    summary["audit"] = {r[1]: r[2] for r in rows}
    summary["noise_floor_train_K"] = floor

    # partitions (sizes from the split file; Tc statistics only for TRAIN and VAL)
    srows = []
    for part in ["train", "val", "test"]:
        s = split[split["part"] == part]
        fam = full.loc[s["row"].to_numpy(), "family"]
        row = {"partition": part.upper(), "rows": len(s), "share of rows": len(s) / len(split),
               "composition groups": s["group"].nunique(), "% cuprate (Cu-O)": 100 * (fam == sc.FAMILY_ORDER[0]).mean()}
        if part != "test":
            yy = (tr if part == "train" else va)[T]
            row.update({"Tc mean (K)": yy.mean(), "Tc median (K)": yy.median(), "Tc sd (K)": yy.std()})
        srows.append(row)
    save_table(pd.DataFrame(srows), "q3_split", precision=2)
    summary["split"] = srows

    # correlation (TRAIN), clustered order
    corr = tr[feats].corr()
    d = 1 - corr.abs().to_numpy()
    np.fill_diagonal(d, 0)
    order = leaves_list(linkage(squareform(d, checks=False), method="average"))
    up = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack().dropna()  # pandas 3 keeps NaN
    pairs = up.rename("r").reset_index().rename(columns={"level_0": "feature A", "level_1": "feature B"})
    pairs["|r|"] = pairs["r"].abs()
    pairs = pairs.sort_values("|r|", ascending=False)
    pairs[pairs["|r|"] > 0.9].to_csv(TABLES / "q3_high_corr_all.csv", index=False)
    save_table(pairs.head(15)[["feature A", "feature B", "r"]], "q3_high_corr", precision=3)
    summary["corr"] = {"pairs_gt_0.9": int((pairs["|r|"] > 0.9).sum()), "pairs_gt_0.99": int((pairs["|r|"] > 0.99).sum()),
                       "pairs_gt_0.8": int((pairs["|r|"] > 0.8).sum())}
    Xs = StandardScaler().fit_transform(tr[feats])
    summary["corr"]["condition_number_standardised_train"] = float(np.linalg.cond(Xs))

    # outliers (TRAIN): robust z > 5 per feature, Tc above the upper Tukey fence
    med = tr[feats].median()
    mad = (tr[feats] - med).abs().median() * 1.4826
    z = (tr[feats] - med).abs() / mad.replace(0, np.nan)
    flags = z > 5
    q1, q3 = y.quantile([0.25, 0.75])
    fence = q3 + 1.5 * (q3 - q1)
    out_rows = flags.sum().sort_values(ascending=False).head(6)
    summary["outliers"] = {"rows_with_any_feature_robust_z_gt_5": int(flags.any(axis=1).sum()),
                           "features_with_zero_MAD": int((mad == 0).sum()),
                           "top_features": out_rows.to_dict(), "tc_upper_fence_K": float(fence),
                           "rows_above_fence": int((y > fence).sum()),
                           "families_above_fence": tr.loc[y > fence, "family"].value_counts().to_dict()}
    # suspicious records: highest Tc outside the cuprate family (TRAIN)
    sus = tr[tr["family"] != sc.FAMILY_ORDER[0]].nlargest(8, T)[["material", "family", "n_elements", T]]
    save_table(sus.rename(columns={T: "Tc (K)", "n_elements": "elements"}), "q3_suspicious", precision=1)
    _target_figure(tr)
    _corr_figure(corr, order)
    return pairs


def _target_figure(tr):
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.0), gridspec_kw={"width_ratios": [1.25, 1, 1]},
                             layout="constrained")
    data = [tr.loc[tr["family"] == f, T] for f in sc.FAMILY_ORDER]
    axes[0].hist(data, bins=np.arange(0, 190, 5), stacked=True, color=[FAM_COLORS[f] for f in sc.FAMILY_ORDER],
                 label=sc.FAMILY_ORDER, edgecolor="white", linewidth=0.4)
    axes[0].set(xlabel="critical temperature Tc (K)", ylabel="rows (TRAIN)", title="(a) Tc, stacked by family")
    axes[1].hist(np.log10(tr[T]), bins=60, color=INK2, edgecolor="white", linewidth=0.3)
    ticks = [1e-3, 1e-2, 1e-1, 1, 10, 100]
    axes[1].set_xticks(np.log10(ticks), ["0.001", "0.01", "0.1", "1", "10", "100"])
    axes[1].set(xlabel="Tc (K, log scale)", ylabel="rows (TRAIN)", title="(b) Same, log scale")
    fams = [f for f in sc.FAMILY_ORDER if (tr["family"] == f).any()][::-1]
    bp = axes[2].boxplot([tr.loc[tr["family"] == f, T] for f in fams], vert=False, widths=0.6, patch_artist=True,
                         flierprops=dict(marker="o", ms=2, alpha=0.35, mec="none", mfc=INK2),
                         medianprops=dict(color=INK, lw=1.4))
    for patch, f in zip(bp["boxes"], fams):
        patch.set(facecolor=FAM_COLORS[f], alpha=0.55, edgecolor=INK2)
    axes[2].set_yticks(range(1, len(fams) + 1), [f"{f} (n={int((tr['family'] == f).sum()):,})" for f in fams])
    axes[2].grid(axis="y", visible=False)
    axes[2].set(xlabel="Tc (K)", title="(c) Tc by family")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=6)
    save_fig(fig, "q3_target")


def _corr_figure(corr, order):
    cmap = LinearSegmentedColormap.from_list("div", list(DIVERGING))
    M = corr.to_numpy()[np.ix_(order, order)]
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    im = ax.imshow(M, cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
    names = corr.columns[order]
    step = 3
    ax.set_xticks(range(0, len(names), step), names[::step], rotation=90, fontsize=5)
    ax.set_yticks(range(0, len(names), step), names[::step], fontsize=5)
    ax.grid(False)
    ax.set_title("Pearson r between the 81 features (TRAIN), clustered by |r|")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Pearson r")
    fig.tight_layout()
    save_fig(fig, "q3_correlation")


def split_optimism(X, y, groups):
    """How much a random row split overstates performance when repeated measurements exist."""
    kf = KFold(5, shuffle=True, random_state=SEED)
    seen = []
    for tr_i, te_i in kf.split(X):
        seen.append(np.isin(groups[te_i], groups[tr_i]).mean())
    models = {"OLS": build("OLS"), "DT": build("DT"), "RF": build("RF", {"reg__max_features": 0.33})}
    rows = []
    for name, est in models.items():
        res = {}
        for cv_name, cv, g in (("random KFold", kf, None), ("GroupKFold", CV, groups)):
            r = cross_validate(est, X, y, groups=g, cv=cv, scoring=SCORING, n_jobs=N_JOBS)
            res[cv_name] = (-r["test_rmse"].mean(), r["test_rmse"].std(), r["test_r2"].mean())
        rows.append({"model": LABELS[name] + (" (unpruned)" if name == "DT" else ""),
                     "RMSE, random KFold (K)": res["random KFold"][0],
                     "RMSE, GroupKFold (K)": res["GroupKFold"][0],
                     "R2, random": res["random KFold"][2], "R2, group": res["GroupKFold"][2],
                     "RMSE understated by (%)": 100 * (1 - res["random KFold"][0] / res["GroupKFold"][0])})
    tab = pd.DataFrame(rows)
    save_table(tab, "q3_split_optimism", precision=2)
    summary["split_optimism"] = {"heldout_rows_with_composition_in_training_folds_random_kfold": float(np.mean(seen)),
                                 "table": tab.round(4).to_dict(orient="records")}
    log(f"split optimism: {np.mean(seen):.1%} of held-out rows seen in training under random KFold")


# --------------------------------------------------------------------------------------------- b: models
def tune(X, y, groups):
    searches, rows = {}, []
    for name in MODELS:
        gs = GridSearchCV(build(name), SPACES[name] or [{}], scoring=SCORING, refit="rmse", cv=CV, n_jobs=N_JOBS,
                          return_train_score=True)
        t0 = time.time()
        gs.fit(X, y, groups=groups)
        searches[name] = gs
        i = gs.best_index_
        cvr = gs.cv_results_
        best = {k.replace("reg__", ""): v for k, v in gs.best_params_.items()}
        edge = []
        for k, grid in SPACES[name].items():
            v = gs.best_params_[k]
            if len(grid) > 1 and v in (grid[0], grid[-1]) and v is not None:
                note = k.replace("reg__", "")
                if k == "reg__min_samples_leaf" and v == 1:
                    note += " (1 is the smallest possible value)"
                if k == "reg__alpha" and v == grid[0]:  # alpha -> 0 is OLS, already fitted: the edge is bounded
                    gap = -cvr["mean_test_rmse"][i] + searches["OLS"].cv_results_["mean_test_rmse"][0]
                    note += f" (smallest; the OLS limit, CV RMSE {gap:+.4f} K vs OLS)"
                edge.append(note)
        rows.append({"model": LABELS[name], "configs": len(cvr["params"]),
                     "best": ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in best.items()) or "-",
                     "CV RMSE (K)": -cvr["mean_test_rmse"][i], "CV sd": cvr["std_test_rmse"][i],
                     "CV MAE (K)": -cvr["mean_test_mae"][i], "CV R2": cvr["mean_test_r2"][i],
                     "train RMSE (K)": -cvr["mean_train_rmse"][i], "at grid edge": ", ".join(edge) or "-",
                     "search time (s)": time.time() - t0})
        log(f"tuned {name}: CV RMSE {-cvr['mean_test_rmse'][i]:.3f} ({best})")
        pd.DataFrame(cvr).drop(columns="params").to_csv(TABLES / f"q3_cv_results_{name}.csv", index=False)
    tab = pd.DataFrame(rows)
    save_table(tab, "q3_tuning", precision=3)
    save_table(pd.DataFrame([{"model": LABELS[m], "searched": "; ".join(
        f"{k.replace('reg__', '')}: " + (f"logspace {np.log10(v[0]):g}..{np.log10(v[-1]):g} ({len(v)} values)"
                                         if k == "reg__alpha" else ", ".join(str(x) for x in v))
        for k, v in SPACES[m].items()) or "(none)", "fixed": FIXED[m]} for m in MODELS]), "q3_search_spaces")
    summary["tuning"] = tab.round(4).to_dict(orient="records")
    summary["lasso_convergence"] = lasso_convergence(X, y, groups)
    return searches


def lasso_convergence(X, y, groups) -> dict:
    """Refit every Lasso alpha on every CV training fold in this process and read n_iter_: warnings raised in
    the parallel workers of the grid search are not visible here, so convergence is checked directly."""
    its, hit = [], 0
    for tr_i, _ in CV.split(X, y, groups):
        for a in SPACES["Lasso"]["reg__alpha"]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                n = build("Lasso", {"reg__alpha": a}).fit(X.iloc[tr_i], y.iloc[tr_i]).named_steps["reg"].n_iter_
            its.append(n)
            hit += n >= LASSO_MAX_ITER
    out = {"fits": len(its), "max_iter": LASSO_MAX_ITER, "fits_reaching_max_iter": int(hit),
           "most_iterations_used": int(max(its))}
    log(f"Lasso convergence: {hit} of {len(its)} fold fits reached max_iter (most used {max(its)})")
    return out


def one_se_alpha(gs) -> float:
    """Largest alpha whose CV RMSE is within one standard error of the best (more regularised, as good)."""
    cvr = gs.cv_results_
    m, s = -cvr["mean_test_rmse"], cvr["std_test_rmse"] / np.sqrt(CV.get_n_splits())
    i = int(np.argmin(m))
    alphas = np.array([p["reg__alpha"] for p in cvr["params"]])
    ok = m <= m[i] + s[i]
    return float(alphas[ok].max())


def compare(searches, tr, va):
    X_tr, y_tr = sc.xy(tr)
    X_va, y_va = sc.xy(va)
    preds, rows, raw = {}, [], []
    fitted = {m: searches[m].best_estimator_ for m in MODELS}
    # diagnostic: Ridge on log(1+Tc), alpha tuned the same way, scored back in K
    ttr = TransformedTargetRegressor(regressor=build("Ridge"), func=np.log1p, inverse_func=np.expm1)
    gs_log = GridSearchCV(ttr, {"regressor__reg__alpha": SPACES["Ridge"]["reg__alpha"]}, scoring=SCORING,
                          refit="rmse", cv=CV, n_jobs=N_JOBS).fit(X_tr, y_tr, groups=tr["group"])
    fitted["Ridge-log"] = gs_log.best_estimator_
    cv_rmse = {m: -searches[m].cv_results_["mean_test_rmse"][searches[m].best_index_] for m in MODELS}
    cv_rmse["Ridge-log"] = -gs_log.cv_results_["mean_test_rmse"][gs_log.best_index_]
    for m, est in fitted.items():
        t0 = time.perf_counter()
        p = est.predict(X_va)
        pred_ms = (time.perf_counter() - t0) / len(X_va) * 1e6
        preds[m] = p
        tr_met = regression_metrics(y_tr, est.predict(X_tr))
        met = regression_metrics(y_va, p)
        raw.append({"model": m, **met, "train RMSE": tr_met["RMSE"], "CV RMSE": cv_rmse[m],
                    "negative predictions": int((p < 0).sum()), "inference ms per 1000": pred_ms,
                    "refit s": getattr(searches.get(m), "refit_time_", gs_log.refit_time_)})
    boot = bootstrap_regression(y_va, preds, va["group"], B=2000, seed=SEED)
    for r in raw:
        b = boot[r["model"]]
        q = lambda a: np.percentile(a, [2.5, 97.5])  # noqa: E731
        r.update({"MAE lo": q(b["MAE"])[0], "MAE hi": q(b["MAE"])[1], "RMSE lo": q(b["RMSE"])[0],
                  "RMSE hi": q(b["RMSE"])[1], "R2 lo": q(b["R2"])[0], "R2 hi": q(b["R2"])[1]})
        rows.append({"model": LABELS[r["model"]], "CV RMSE (K)": r["CV RMSE"], "train RMSE (K)": r["train RMSE"],
                     "VAL MAE (K) [95% CI]": _ci(r["MAE"], r["MAE lo"], r["MAE hi"]),
                     "VAL RMSE (K) [95% CI]": _ci(r["RMSE"], r["RMSE lo"], r["RMSE hi"]),
                     "VAL R2 [95% CI]": _ci(r["R2"], r["R2 lo"], r["R2 hi"], 3),
                     "mean residual (K)": r["mean residual"], "predictions < 0 K": r["negative predictions"],
                     "fit (s)": r["refit s"], "inference (ms/1000)": r["inference ms per 1000"]})
    save_table(pd.DataFrame(rows), "q3_val_metrics", precision=2)
    pd.DataFrame(raw).to_csv(TABLES / "q3_val_metrics_raw.csv", index=False)
    # paired differences: selected (lowest CV RMSE) vs every other candidate, VAL, group bootstrap
    sel = min(MODELS, key=lambda m: cv_rmse[m])
    diff = [{"comparison": f"{LABELS[m]} - {LABELS[sel]}",
             "RMSE difference (K) [95% CI]": _ci(raw[MODELS.index(m)]["RMSE"] - raw[MODELS.index(sel)]["RMSE"],
                                                  *np.percentile(boot[m]["RMSE"] - boot[sel]["RMSE"], [2.5, 97.5]))}
            for m in MODELS if m != sel]
    save_table(pd.DataFrame(diff), "q3_val_paired")
    floor_val = pooled_within_sd(va)
    oracle = float(np.sqrt(((va[T] - va.groupby("group")[T].transform("mean")) ** 2).mean()))
    summary["val"] = {"rows": pd.DataFrame(raw).round(4).to_dict(orient="records"), "selected": sel,
                      "paired": diff, "pooled_within_sd_val": floor_val,
                      "oracle_rmse_val_composition_means": oracle,
                      "ridge_log_alpha": gs_log.best_params_["regressor__reg__alpha"]}
    log(f"VAL comparison done; selected by CV RMSE: {sel}; oracle RMSE on VAL {oracle:.2f} K")
    return fitted, preds, sel, cv_rmse


# --------------------------------------------------------------------------------------------- c: complexity
def _bv_task(est, X, y, rows_by_group, X_va, b):
    rng = np.random.default_rng(SEED + b)
    pick = rng.integers(0, len(rows_by_group), len(rows_by_group))
    idx = np.concatenate([rows_by_group[i] for i in pick])
    return clone(est).fit(X[idx], y[idx]).predict(X_va)


def bias_variance(est_by_key, X, y, groups, X_va, y_va, repeats):
    """Empirical decomposition on VAL over training sets redrawn by group bootstrap from TRAIN:
    mean squared error = (y - mean prediction)^2 [bias^2 + noise] + variance of the prediction."""
    rows_by_group = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    tasks = [(k, b) for k in est_by_key for b in range(repeats[k])]
    out = Parallel(n_jobs=N_JOBS)(delayed(_bv_task)(est_by_key[k], X, y, rows_by_group, X_va, b) for k, b in tasks)
    res = {}
    for k in est_by_key:
        P = np.vstack([p for (kk, _), p in zip(tasks, out) if kk == k])
        mean = P.mean(0)
        res[k] = {"bias2+noise": float(np.mean((y_va - mean) ** 2)), "variance": float(np.mean(P.var(0))),
                  "mse": float(np.mean((P - y_va[None, :]) ** 2)), "repeats": len(P)}
    return res


def complexity(searches, tr, va):
    X_tr, y_tr = sc.xy(tr)
    X_va, y_va = sc.xy(va)
    groups = tr["group"].to_numpy()
    # depth curve: train / CV / VAL RMSE, min_samples_leaf=1 so depth is the only control
    gs = GridSearchCV(build("DT"), {"reg__max_depth": DEPTHS}, scoring="neg_root_mean_squared_error", cv=CV,
                      n_jobs=N_JOBS, return_train_score=True, refit=False).fit(X_tr, y_tr, groups=groups)
    val = Parallel(n_jobs=N_JOBS)(delayed(lambda d: float(np.sqrt(np.mean(
        (build("DT", {"reg__max_depth": d}).fit(X_tr, y_tr).predict(X_va) - y_va) ** 2))))(d) for d in DEPTHS)
    depth = pd.DataFrame({"depth": DEPTHS, "train RMSE": -gs.cv_results_["mean_train_score"],
                          "CV RMSE": -gs.cv_results_["mean_test_score"], "CV sd": gs.cv_results_["std_test_score"],
                          "VAL RMSE": val})
    full_depth = build("DT").fit(X_tr, y_tr).named_steps["reg"].get_depth()
    log(f"depth curve done (fully grown depth {full_depth})")

    # bias-variance decomposition vs depth, plus the tuned random forest
    Xn, yn, Xv = X_tr.to_numpy(), y_tr.to_numpy(), X_va.to_numpy()
    ests = {f"DT{d}": build("DT", {"reg__max_depth": d}) for d in BV_DEPTHS}
    ests["RF"] = clone(searches["RF"].best_estimator_)
    reps = {k: (BV_RF_REPEATS if k == "RF" else BV_REPEATS) for k in ests}
    bv = bias_variance(ests, Xn, yn, groups, Xv, y_va.to_numpy(), reps)
    bv_tab = pd.DataFrame([{"model": "random forest (tuned)" if k == "RF" else f"tree, depth {k[2:]}",
                            "MSE (K^2)": v["mse"], "bias^2 + noise (K^2)": v["bias2+noise"],
                            "variance (K^2)": v["variance"], "training sets": v["repeats"]} for k, v in bv.items()])
    save_table(bv_tab, "q3_bias_variance", precision=1)
    log("bias-variance done")

    # polynomial degree on the top-k features (selected inside each fold)
    poly_rows = []
    for k, degrees in POLY.items():
        for deg in degrees:
            pipe = Pipeline([("select", SelectKBest(f_regression, k=k)), ("scale1", StandardScaler()),
                             ("poly", PolynomialFeatures(deg, include_bias=False)), ("scale2", StandardScaler()),
                             ("reg", LinearRegression())])
            r = cross_validate(pipe, X_tr, y_tr, groups=groups, cv=CV, scoring="neg_root_mean_squared_error",
                               n_jobs=N_JOBS, return_train_score=True)
            n_terms = PolynomialFeatures(deg, include_bias=False).fit(np.zeros((1, k))).n_output_features_
            poly_rows.append({"top-k features": k, "degree": deg, "terms": n_terms,
                              "train RMSE": -r["train_score"].mean(), "CV RMSE": -r["test_score"].mean(),
                              "CV sd": r["test_score"].std(), "worst fold CV RMSE": -r["test_score"].min()})
    poly = pd.DataFrame(poly_rows)
    save_table(poly, "q3_polynomial", precision=2)
    log("polynomial curve done")

    # number of features (OLS on the k best by univariate F-test, selected inside each fold)
    nf_rows = []
    for k in N_FEATURES:
        pipe = Pipeline([("select", SelectKBest(f_regression, k=k)), ("scale", StandardScaler()),
                         ("reg", LinearRegression())])
        r = cross_validate(pipe, X_tr, y_tr, groups=groups, cv=CV, scoring="neg_root_mean_squared_error",
                           n_jobs=N_JOBS, return_train_score=True)
        nf_rows.append({"features": k, "train RMSE": -r["train_score"].mean(), "CV RMSE": -r["test_score"].mean(),
                        "CV sd": r["test_score"].std()})
    nfeat = pd.DataFrame(nf_rows)
    nfeat.to_csv(TABLES / "q3_n_features.csv", index=False)

    # learning curves
    lc = {}
    for name in ["OLS", "DT", "RF"]:
        sizes, trs, tes = learning_curve(clone(searches[name].best_estimator_), X_tr, y_tr, groups=groups, cv=CV,
                                         train_sizes=[0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0],
                                         scoring="neg_root_mean_squared_error", shuffle=True, random_state=SEED,
                                         n_jobs=N_JOBS)
        lc[name] = pd.DataFrame({"model": name, "train size": sizes, "train RMSE": -trs.mean(1),
                                 "CV RMSE": -tes.mean(1), "CV sd": tes.std(1)})
    lcd = pd.concat(lc.values())
    lcd.to_csv(TABLES / "q3_learning_curves.csv", index=False)
    log("learning curves done")
    floor = summary["noise_floor_train_K"]
    summary["complexity"] = {"depth": depth.round(3).to_dict(orient="records"), "fully_grown_depth": full_depth,
                             "best_cv_depth": int(depth.loc[depth["CV RMSE"].idxmin(), "depth"]),
                             "bias_variance": bv_tab.round(2).to_dict(orient="records"),
                             "polynomial": poly.round(3).to_dict(orient="records"),
                             "n_features": nfeat.round(3).to_dict(orient="records"),
                             "learning_curves": lcd.round(3).to_dict(orient="records")}
    _complexity_figure(depth, full_depth, bv, poly, nfeat, floor)
    _learning_figure(lcd, floor)


def _complexity_figure(depth, full_depth, bv, poly, nfeat, floor):
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.0))
    ax = axes[0, 0]
    ax.plot(depth["depth"], depth["train RMSE"], color=INK2, ls="--", lw=1.6, label="training folds")
    ax.plot(depth["depth"], depth["CV RMSE"], color=COLORS["DT"], lw=1.8, label="CV (GroupKFold, mean +/- sd)")
    ax.fill_between(depth["depth"], depth["CV RMSE"] - depth["CV sd"], depth["CV RMSE"] + depth["CV sd"],
                    color=COLORS["DT"], alpha=0.15, lw=0)
    ax.plot(depth["depth"], depth["VAL RMSE"], color=INK, lw=1.2, marker="o", ms=2.5, label="VAL (fit on TRAIN)")
    ax.axhline(floor, color=AXIS, ls=":", lw=1.2)
    ax.annotate(f"noise floor {floor:.1f} K", (depth["depth"].max(), floor), xytext=(0, 3), textcoords="offset points",
                ha="right", va="bottom", fontsize=7.5, color=INK2)
    best = depth.loc[depth["CV RMSE"].idxmin()]
    ax.axvline(best["depth"], color=COLORS["DT"], ls=":", lw=1)
    ax.set(xlabel=f"max_depth (fully grown tree: depth {full_depth})", ylabel="RMSE (K)",
           title="(a) Decision tree: depth", ylim=(0, None))
    ax.legend(loc="upper right")

    ax = axes[0, 1]
    keys = [k for k in bv if k != "RF"]
    d = [int(k[2:]) for k in keys]
    b2 = [bv[k]["bias2+noise"] for k in keys]
    var = [bv[k]["variance"] for k in keys]
    mse = [bv[k]["mse"] for k in keys]
    ax.plot(d, mse, color=INK, lw=1.8, marker="o", ms=3, label="expected MSE")
    ax.plot(d, b2, color=C[0], lw=1.6, marker="s", ms=3, label="bias$^2$ + noise")
    ax.plot(d, var, color=C[1], lw=1.6, marker="^", ms=3, label="variance")
    ax.axhline(floor ** 2, color=AXIS, ls=":", lw=1.2)
    ax.annotate(f"noise floor$^2$ {floor ** 2:.0f} K$^2$", (min(d), floor ** 2), xytext=(4, 3),
                textcoords="offset points", ha="left", va="bottom", fontsize=7.5, color=INK2)
    rf = bv["RF"]
    for val, mk, col in ((rf["mse"], "o", INK), (rf["bias2+noise"], "s", C[0]), (rf["variance"], "^", C[1])):
        ax.plot(max(d) + 3, val, marker=mk, color=col, ms=6, mfc="white", mew=1.6, ls="none")
    ax.annotate("random\nforest", (max(d) + 3, rf["mse"]), xytext=(0, 8), textcoords="offset points", ha="center",
                fontsize=7.5, color=INK2)
    ax.set(xlabel="max_depth (decision tree)", ylabel="squared error on VAL (K$^2$)",
           title=f"(b) Bias-variance on VAL ({BV_REPEATS} bootstrap training sets)", ylim=(0, None))
    ax.legend(loc="upper center")

    ax = axes[1, 0]
    for k, col in zip(POLY, [C[0], C[6]]):
        sub = poly[poly["top-k features"] == k]
        ax.plot(sub["degree"], sub["train RMSE"], color=col, ls="--", lw=1.5, marker="o", ms=3.5)
        ax.plot(sub["degree"], sub["CV RMSE"], color=col, lw=1.8, marker="o", ms=4, label=f"top {k} features")
    ax.axhline(floor, color=AXIS, ls=":", lw=1.2)
    top = poly["CV RMSE"].max()
    ax.set(xlabel="polynomial degree (OLS on the expanded features)", ylabel="RMSE (K)", xticks=[1, 2, 3, 4],
           title="(c) Polynomial degree (dashed: training folds)")
    if top > 60:  # unstable fits: keep the informative range visible, note the clipped values
        ax.set_ylim(0, 60)
        for _, r in poly[poly["CV RMSE"] > 60].iterrows():
            ax.annotate(f"CV {r['CV RMSE']:.3g} K", (r["degree"], 60), xytext=(0, -10), textcoords="offset points",
                        ha="center", fontsize=7.5, color=INK2)
    else:
        ax.set_ylim(0, None)
    ax.legend(loc="lower left")

    ax = axes[1, 1]
    ax.plot(nfeat["features"], nfeat["train RMSE"], color=INK2, ls="--", lw=1.6, label="training folds")
    ax.plot(nfeat["features"], nfeat["CV RMSE"], color=COLORS["OLS"], lw=1.8, marker="o", ms=3, label="CV")
    ax.fill_between(nfeat["features"], nfeat["CV RMSE"] - nfeat["CV sd"], nfeat["CV RMSE"] + nfeat["CV sd"],
                    color=COLORS["OLS"], alpha=0.15, lw=0)
    ax.axhline(floor, color=AXIS, ls=":", lw=1.2)
    ax.set(xlabel="number of features (k best by F-test, chosen inside each fold)", ylabel="RMSE (K)",
           title="(d) OLS: number of features", ylim=(0, None))
    ax.legend(loc="upper right")
    fig.tight_layout(h_pad=2, w_pad=2)
    save_fig(fig, "q3_complexity")


def _learning_figure(lcd, floor):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name in ["OLS", "DT", "RF"]:
        sub = lcd[lcd["model"] == name]
        ax.plot(sub["train size"], sub["train RMSE"], color=COLORS[name], ls="--", lw=1.5)
        ax.plot(sub["train size"], sub["CV RMSE"], color=COLORS[name], lw=1.8, marker="o", ms=3.5, label=LABELS[name])
        ax.fill_between(sub["train size"], sub["CV RMSE"] - sub["CV sd"], sub["CV RMSE"] + sub["CV sd"],
                        color=COLORS[name], alpha=0.12, lw=0)
    ax.axhline(floor, color=INK2, ls=":", lw=1.2)
    ax.set(xlabel="training rows (inside each CV split)", ylabel="RMSE (K)", ylim=(0, None),
           title="Learning curves (solid: CV, dashed: training folds)")
    handles, labels = ax.get_legend_handles_labels()
    handles += [Line2D([], [], color=INK2, ls="--", lw=1.5), Line2D([], [], color=INK2, lw=1.8),
                Line2D([], [], color=INK2, ls=":", lw=1.2)]
    labels += ["training folds", "CV (GroupKFold)", f"noise floor ({floor:.1f} K)"]
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    fig.tight_layout()
    save_fig(fig, "q3_learning_curves")


# --------------------------------------------------------------------------------------------- d: regularization
def _stab_task(alphas, X, y, rows_by_group, b):
    rng = np.random.default_rng(SEED + 10_000 + b)
    pick = rng.integers(0, len(rows_by_group), len(rows_by_group))
    idx = np.concatenate([rows_by_group[i] for i in pick])
    Xb, yb = X[idx], y[idx]
    out = {}
    for key, est in alphas.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[key] = clone(est).fit(Xb, yb).named_steps["reg"].coef_.copy()
    return out


def regularization(searches, tr, pairs):
    X_tr, y_tr = sc.xy(tr)
    feats = list(X_tr.columns)
    groups = tr["group"].to_numpy()
    ridge, lasso = searches["Ridge"], searches["Lasso"]
    a_r, a_l = ridge.best_params_["reg__alpha"], lasso.best_params_["reg__alpha"]
    a_l1se, a_r1se = one_se_alpha(lasso), one_se_alpha(ridge)

    # coefficient paths on the standardised TRAIN matrix
    Xs = StandardScaler().fit_transform(X_tr)
    yc = y_tr.to_numpy() - y_tr.mean()
    ridge_alphas = np.logspace(-3, 6, 46)
    R = np.array([Ridge(alpha=a).fit(Xs, yc).coef_ for a in ridge_alphas])
    lasso_alphas = np.logspace(-4, 1.5, 56)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        la, L, _ = lasso_path(Xs, yc, alphas=lasso_alphas[::-1], max_iter=LASSO_MAX_ITER)
    L = L.T[::-1]                                         # rows follow lasso_alphas (ascending)
    ols = LinearRegression().fit(Xs, yc).coef_
    nz = (np.abs(L) > 1e-10).sum(1)

    # the five linear variants side by side: CV error, sparsity, shrinkage (fit on all of TRAIN)
    variants = {"OLS": ("OLS", None), f"Ridge (alpha={a_r:.3g})": ("Ridge", a_r),
                f"Ridge 1-SE (alpha={a_r1se:.3g})": ("Ridge", a_r1se), f"Lasso (alpha={a_l:.3g})": ("Lasso", a_l),
                f"Lasso 1-SE (alpha={a_l1se:.3g})": ("Lasso", a_l1se)}
    methods, var_rows = {}, []
    for label, (m, a) in variants.items():
        methods[label] = build(m, None if a is None else {"reg__alpha": a})
        cvr = searches[m].cv_results_
        j = 0 if a is None else [p["reg__alpha"] for p in cvr["params"]].index(a)
        coef = clone(methods[label]).fit(X_tr, y_tr).named_steps["reg"].coef_
        var_rows.append({"model": label, "CV RMSE (K)": -cvr["mean_test_rmse"][j], "CV sd": cvr["std_test_rmse"][j],
                         "non-zero coefficients": int(np.sum(np.abs(coef) > 1e-10)),
                         "||coef|| / ||coef OLS||": float(np.linalg.norm(coef) / np.linalg.norm(ols)),
                         "||coef - coef OLS|| / ||coef OLS||": float(np.linalg.norm(coef - ols) / np.linalg.norm(ols)),
                         "largest |coef| (K per sd)": float(np.abs(coef).max())})
    save_table(pd.DataFrame(var_rows), "q3_linear_variants", precision=3)

    # bootstrap stability of the coefficients (groups resampled) for the same five variants
    rows_by_group = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    out = Parallel(n_jobs=N_JOBS)(delayed(_stab_task)(methods, X_tr.to_numpy(), y_tr.to_numpy(), rows_by_group, b)
                                  for b in range(STABILITY_B))
    coefs = {m: np.vstack([o[m] for o in out]) for m in methods}
    top_pairs = pairs[pairs["|r|"] > 0.99].head(4)
    pair_rows = []
    for _, pr in top_pairs.iterrows():
        ia, ib = feats.index(pr["feature A"]), feats.index(pr["feature B"])
        for m, Cm in coefs.items():
            a, b = Cm[:, ia], Cm[:, ib]
            row = {"pair": f"{pr['feature A']} / {pr['feature B']}", "r": pr["r"], "method": m,
                   "coef A mean (sd)": f"{a.mean():.2f} ({a.std():.2f})", "coef B mean (sd)": f"{b.mean():.2f} ({b.std():.2f})",
                   "A + B mean (sd)": f"{(a + b).mean():.2f} ({(a + b).std():.2f})",
                   "corr(A, B) over bootstraps": np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan}
            if m.startswith("Lasso"):
                za, zb = np.abs(a) > 1e-10, np.abs(b) > 1e-10
                row.update({"% both kept": 100 * (za & zb).mean(), "% only A": 100 * (za & ~zb).mean(),
                            "% only B": 100 * (~za & zb).mean(), "% neither": 100 * (~za & ~zb).mean()})
            pair_rows.append(row)
    save_table(pd.DataFrame(pair_rows), "q3_coef_stability_pairs", precision=1)
    sum_rows = []
    for m, Cm in coefs.items():
        sign_flip = ((Cm > 1e-10).mean(0).clip(0, 1), (Cm < -1e-10).mean(0))
        flips = int(np.sum(np.minimum(sign_flip[0], sign_flip[1]) > 0.10))
        sum_rows.append({"method": m, "median coefficient sd": float(np.median(Cm.std(0))),
                         "max coefficient sd": float(Cm.std(0).max()),
                         "mean |coef|": float(np.abs(Cm).mean()),
                         "features changing sign in >10% of bootstraps": flips,
                         "non-zero coefficients (mean)": float((np.abs(Cm) > 1e-10).sum(1).mean())})
    save_table(pd.DataFrame(sum_rows), "q3_coef_stability", precision=2)
    summary["regularization"] = {"ridge_alpha": a_r, "ridge_alpha_1se": a_r1se, "lasso_alpha": a_l,
                                 "lasso_alpha_1se": a_l1se, "lasso_nonzero_at_best": int(np.sum(
                                     np.abs(lasso.best_estimator_.named_steps["reg"].coef_) > 1e-10)),
                                 "stability_B": STABILITY_B, "pairs": pair_rows, "summary": sum_rows,
                                 "variants": var_rows,
                                 "ols_coef_norm": float(np.linalg.norm(ols))}
    log(f"regularization: ridge alpha {a_r:.3g} (1-SE {a_r1se:.3g}), lasso alpha {a_l:.3g} (1-SE {a_l1se:.3g})")
    hl = top_pairs.iloc[0]
    _reg_figure(ridge, lasso, a_r, a_l, a_r1se, a_l1se, ridge_alphas, R, lasso_alphas, L, nz, ols, feats,
                (hl["feature A"], hl["feature B"]))
    # the CV-best Ridge and Lasso are drawn only through OLS when their coefficients are close to it
    gap = max(r["||coef - coef OLS|| / ||coef OLS||"] for r in var_rows if r["model"].startswith(("Ridge (", "Lasso (")))
    ols_label = f"OLS (CV-best Ridge, Lasso within {gap:.0%})" if gap < 0.05 else "OLS"
    shown = {(ols_label if k == "OLS" else k): v for k, v in coefs.items()
             if k == "OLS" or "1-SE" in k or (gap >= 0.05 and not k.startswith("OLS"))}
    _stability_figure(shown, feats, (hl["feature A"], hl["feature B"]), hl["r"])


def _reg_figure(ridge, lasso, a_r, a_l, a_r1se, a_l1se, ridge_alphas, R, lasso_alphas, L, nz, ols, feats, pair):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
    for ax, gs, name, a_best, a_1se in ((axes[0, 0], ridge, "Ridge", a_r, a_r1se), (axes[0, 1], lasso, "Lasso", a_l, a_l1se)):
        cvr = gs.cv_results_
        al = np.array([p["reg__alpha"] for p in cvr["params"]])
        m, s = -cvr["mean_test_rmse"], cvr["std_test_rmse"]
        ax.plot(al, -cvr["mean_train_rmse"], color=INK2, ls="--", lw=1.5, label="training folds")
        ax.plot(al, m, color=COLORS[name], lw=1.8, marker="o", ms=3, label="CV (mean +/- sd)")
        ax.fill_between(al, m - s, m + s, color=COLORS[name], alpha=0.15, lw=0)
        ax.axvline(a_best, color=INK, ls=":", lw=1)
        ax.axvline(a_1se, color=INK2, ls="-.", lw=1)
        ax.set(xscale="log", xlabel="alpha", ylabel="RMSE (K)", title=f"({'ab'[name == 'Lasso']}) {name}: CV RMSE vs alpha")
        ax.legend(loc="upper left")
    ax = axes[0, 2]
    ax.plot(lasso_alphas, nz, color=COLORS["Lasso"], lw=1.8, drawstyle="steps-mid")
    ax.axvline(a_l, color=INK, ls=":", lw=1)
    ax.axvline(a_l1se, color=INK2, ls="-.", lw=1)
    ax.set(xscale="log", xlabel="alpha", ylabel="non-zero coefficients (of 81)", ylim=(0, 85),
           title="(c) Lasso: sparsity vs alpha")
    ia, ib = feats.index(pair[0]), feats.index(pair[1])
    for ax, al, P, name, a_best, a_1se, title in ((axes[1, 0], ridge_alphas, R, "Ridge", a_r, a_r1se, "(d) Ridge path"),
                                                  (axes[1, 1], lasso_alphas, L, "Lasso", a_l, a_l1se, "(e) Lasso path")):
        for j in range(P.shape[1]):
            if j not in (ia, ib):
                ax.plot(al, P[:, j], color="#cfcfcf", lw=0.6)
        ax.plot(al, P[:, ia], color=C[0], lw=2, label=pair[0])
        ax.plot(al, P[:, ib], color=C[1], lw=2, label=pair[1])
        ax.axvline(a_best, color=INK, ls=":", lw=1)
        ax.axvline(a_1se, color=INK2, ls="-.", lw=1)
        ax.set(xscale="log", xlabel="alpha", ylabel="standardised coefficient (K per sd)", title=title)
        ax.legend(loc="lower right", fontsize=7)
    ax = axes[1, 2]
    ax.plot(ridge_alphas, np.linalg.norm(R, axis=1) / np.linalg.norm(ols), color=COLORS["Ridge"], lw=1.8, label="Ridge")
    ax.plot(lasso_alphas, np.linalg.norm(L, axis=1) / np.linalg.norm(ols), color=COLORS["Lasso"], lw=1.8, label="Lasso")
    ax.set(xscale="log", xlabel="alpha", ylabel=r"$\|\beta\|_2\,/\,\|\beta_{OLS}\|_2$", title="(f) Shrinkage of the coefficient vector",
           ylim=(0, 1.05))
    ax.legend(loc="upper right")
    handles = [Line2D([], [], color=INK, ls=":", lw=1, label="alpha with the lowest CV RMSE"),
               Line2D([], [], color=INK2, ls="-.", lw=1, label="1-SE alpha (largest within one standard error)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=2, w_pad=2)
    save_fig(fig, "q3_regularization")


def _stability_figure(coefs, feats, pair, r):
    ia, ib = feats.index(pair[0]), feats.index(pair[1])
    fig, axes = plt.subplots(1, len(coefs), figsize=(3.9 * len(coefs), 3.7))
    allx = np.r_[0, np.concatenate([Cm[:, ia] for Cm in coefs.values()])]
    ally = np.r_[0, np.concatenate([Cm[:, ib] for Cm in coefs.values()])]
    pad = lambda v: (v.min() - 0.08 * np.ptp(v), v.max() + 0.08 * np.ptp(v))  # noqa: E731
    for ax, (m, Cm) in zip(axes, coefs.items()):
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.scatter(Cm[:, ia], Cm[:, ib], s=9, alpha=0.5, color=C[0], linewidths=0)
        ax.set(xlim=pad(allx), ylim=pad(ally), xlabel=f"coef of {pair[0]}", title=m)
    axes[0].set_ylabel(f"coef of {pair[1]}")
    fig.suptitle(f"Coefficients of the most correlated pair (r = {r:.3f}) over {STABILITY_B} group-bootstrap "
                 "refits on TRAIN", fontsize=10, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "q3_coef_stability")


# --------------------------------------------------------------------------------------------- e: errors
def residuals(fitted, preds, sel, tr, va):
    X_tr, y_tr = sc.xy(tr)
    X_va, y_va = sc.xy(va)
    yv = y_va.to_numpy()
    p = preds[sel]
    res = yv - p
    # nearest TRAIN composition (standardised feature space) for context
    comp = tr.groupby("group").agg(material=("material", "first"), tc=(T, "mean"), n=(T, "size"))
    first = tr.drop_duplicates("group").set_index("group").loc[comp.index]
    scaler = StandardScaler().fit(X_tr)
    nn = NearestNeighbors(n_neighbors=1).fit(scaler.transform(first[X_tr.columns]))
    dist, idx = nn.kneighbors(scaler.transform(X_va))
    g = va.groupby("group")[T]
    top = np.argsort(-np.abs(res))[:12]
    rows = []
    for i in top:
        gi = va.loc[i, "group"]
        nb = comp.iloc[idx[i, 0]]
        rows.append({"material": va.loc[i, "material"], "family": va.loc[i, "family"], "Tc (K)": yv[i],
                     f"{LABELS[sel]} (K)": p[i], "residual (K)": res[i], "Ridge (K)": preds["Ridge"][i],
                     "VAL rows of this composition": int(g.count()[gi]),
                     "their Tc range (K)": f"{g.min()[gi]:.1f}-{g.max()[gi]:.1f}",
                     "nearest TRAIN composition": nb["material"], "its mean Tc (K)": nb["tc"],
                     "distance (sd units)": dist[i, 0]})
    save_table(pd.DataFrame(rows), "q3_top_residuals", precision=1)

    fam_rows = []
    for fam in sc.FAMILY_ORDER:
        m = (va["family"] == fam).to_numpy()
        if not m.any():
            continue
        for key in (sel, "Ridge"):
            e = yv[m] - preds[key][m]
            fam_rows.append({"family": fam, "model": LABELS[key], "rows": int(m.sum()), "mean Tc (K)": yv[m].mean(),
                             "MAE (K)": np.abs(e).mean(), "RMSE (K)": np.sqrt((e ** 2).mean()),
                             "mean residual (K)": e.mean()})
    save_table(pd.DataFrame(fam_rows), "q3_residuals_by_family", precision=2)
    bins = [0, 10, 30, 60, 90, 200]
    band = pd.cut(yv, bins, right=False)
    tc_rows = []
    for key in (sel, "Ridge", "Ridge-log"):
        e = pd.Series(yv - preds[key])
        agg = e.groupby(band, observed=True).agg(["size", "mean", lambda s: np.sqrt((s ** 2).mean())])
        for b_, r in agg.iterrows():
            tc_rows.append({"model": LABELS[key], "true Tc band (K)": str(b_), "rows": int(r["size"]),
                            "mean residual (K)": r["mean"], "RMSE (K)": r.iloc[2]})
    save_table(pd.DataFrame(tc_rows), "q3_residuals_by_tc", precision=2)
    summary["residuals"] = {"top": pd.DataFrame(rows).round(2).to_dict(orient="records"),
                            "by_family": pd.DataFrame(fam_rows).round(3).to_dict(orient="records"),
                            "by_tc": pd.DataFrame(tc_rows).round(3).to_dict(orient="records")}
    _residual_figure(preds, sel, va, yv)


def _residual_figure(preds, sel, va, yv):
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 8.6))
    fam = va["family"].to_numpy()
    for r_, key in enumerate([sel, "Ridge"]):
        p = preds[key]
        ax = axes[r_, 0]
        for f in sc.FAMILY_ORDER:
            m = fam == f
            ax.scatter(yv[m], p[m], s=5, alpha=0.35, color=FAM_COLORS[f], linewidths=0, label=f)
        lim = (min(yv.min(), p.min()) - 5, max(yv.max(), p.max()) + 5)
        ax.plot(lim, lim, color=INK, lw=1, ls="--")
        met = regression_metrics(yv, p)
        ax.set(xlim=lim, ylim=lim, xlabel="actual Tc (K)", ylabel="predicted Tc (K)",
               title=f"({'ac'[r_]}) {LABELS[key]}: predicted vs actual (VAL)")
        ax.text(0.03, 0.97, f"RMSE {met['RMSE']:.2f} K\nMAE {met['MAE']:.2f} K\nR$^2$ {met['R2']:.3f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=8, color=INK)
        ax = axes[r_, 1]
        e = yv - p
        for f in sc.FAMILY_ORDER:
            m = fam == f
            ax.scatter(p[m], e[m], s=5, alpha=0.35, color=FAM_COLORS[f], linewidths=0)
        edges = np.quantile(p, np.linspace(0, 1, 16))
        centre, mean = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (p >= lo) & (p <= hi)
            if m.sum() > 10:
                centre.append(p[m].mean())
                mean.append(e[m].mean())
        ax.plot(centre, mean, color=INK, lw=1.8, marker="o", ms=3, label="mean residual per prediction bin")
        ax.axhline(0, color=INK, lw=0.8)
        floor = summary["noise_floor_train_K"]
        for s in (-floor, floor):
            ax.axhline(s, color=INK2, ls=":", lw=1)
        ax.set(xlabel="predicted Tc (K)", ylabel="residual = actual - predicted (K)",
               title=f"({'bd'[r_]}) {LABELS[key]}: residuals vs predicted")
        ax.legend(loc="upper right", fontsize=7)
    handles = [Line2D([], [], marker="o", ls="none", color=FAM_COLORS[f], ms=5, label=f) for f in sc.FAMILY_ORDER]
    handles.append(Line2D([], [], color=INK2, ls=":", lw=1, label="+/- noise floor (TRAIN)"))
    fig.legend(handles=handles, loc="lower center", ncol=7, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=2, w_pad=2)
    save_fig(fig, "q3_residuals")


# --------------------------------------------------------------------------------------------- freeze
def freeze(searches, sel, cv_rmse) -> dict:
    """Deterministic (no timings or timestamps), LF line endings; q3_final_test.py binds its lock to it."""
    cands = []
    for m in MODELS:
        params = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in searches[m].best_params_.items()}
        spec = {"model": m, "params": params}
        spec["sha256"] = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        spec["built"] = pipeline_fingerprint(build(m, params), params.keys())
        cands.append(spec)
    frozen = {
        "question": "CENG463 Q3: frozen regression candidates (Superconductivity, critical_temp in K)",
        "candidates": cands,
        "selection_rule": "lowest 5-fold GroupKFold CV RMSE on TRAIN (groups = composition, shuffled, seed 463)",
        "selected": sel,
        "final_protocol": {"refit_on": "TRAIN+VAL", "metrics": ["MAE", "RMSE", "R2"], "unit": "K",
                           "intervals": {"method": "cluster percentile bootstrap", "unit": "composition group",
                                         "B": 2000, "seed": SEED}},
        "hashes": {"data": sha256_of(DATA_RAW / "superconductivity" / DATASETS["superconductivity"]["filename"]),
                   "split": sha256_of(sc.SPLIT_FILE),
                   "candidates": hashlib.sha256(json.dumps(cands, sort_keys=True).encode()).hexdigest()},
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
        "seed": SEED,
    }
    path = RESULTS / "q3_frozen.json"
    data = (json.dumps(frozen, indent=2) + "\n").encode("utf-8")
    if path.exists() and path.read_bytes() != data:
        log("NOTE: q3_frozen.json changed; q3_final_test.py will refuse if Q3 TEST was already evaluated")
    path.write_bytes(data)
    log(f"wrote q3_frozen.json: selected {sel}")
    return frozen


# ---------------------------------------------------------------------------------------------
def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    full = sc.load_clean()
    tr, va = sc.get_dev()
    X_tr, y_tr = sc.xy(tr)
    summary["sizes"] = {"train": len(tr), "val": len(va), "features": X_tr.shape[1]}
    pairs = audit(full, tr, va)
    log("audit done")
    split_optimism(X_tr, y_tr, tr["group"].to_numpy())
    searches = tune(X_tr, y_tr, tr["group"])
    fitted, preds, sel, cv_rmse = compare(searches, tr, va)
    complexity(searches, tr, va)
    regularization(searches, tr, pairs)
    residuals(fitted, preds, sel, tr, va)
    summary["frozen"] = freeze(searches, sel, cv_rmse)
    summary["runtime_s"] = round(time.time() - _T0, 1)
    summary["seed"] = SEED
    (RESULTS / "q3_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log("done")


if __name__ == "__main__":
    main()
