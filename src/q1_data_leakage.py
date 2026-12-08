"""Question 1: data audit, splits, leakage-safe preprocessing and a controlled leakage demonstration.

Run: python -m src.q1_data_leakage
Outputs: results/tables/q1_*.{csv,tex}, results/figures/q1_*.{pdf,png}, data/splits/support2_split.csv
"""
from __future__ import annotations

import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src import support2 as s2
from src.config import N_JOBS, RESULTS, SEED, SPLIT_FRACTIONS
from src.data import load_support2
from src.preprocessing import RELEVANCE, build_preprocessor
from src.reporting import C, INK2, save_fig, save_table

SCORING = {"auc": "roc_auc", "f1": "f1_macro"}
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
summary: dict = {}


# --------------------------------------------------------------------------------------------- a
def role_of(col: str) -> str:
    if col == s2.TARGET:
        return "target"
    if col == s2.ID:
        return "identifier"
    if col in s2.POST_OUTCOME:
        return "excluded: post-outcome"
    if col in s2.MODEL_DERIVED:
        return "excluded: model-derived"
    if col in s2.REDUNDANT:
        return "excluded: redundant"
    if col in s2.SENSITIVE:
        return "excluded: sensitive (audit only)"
    return "feature"


def part_a(raw: pd.DataFrame, clean: pd.DataFrame) -> None:
    anomalies = {
        "meanbp": f"{int((raw.meanbp == 0).sum())} zeros -> NaN",
        "hrt": f"{int((raw.hrt == 0).sum())} zeros -> NaN",
        "resp": f"{int((raw.resp == 0).sum())} zeros -> NaN",
        "glucose": f"{int((raw.glucose == 0).sum())} zero -> NaN",
        "alb": f"{int((raw.alb > 10).sum())} values >10 g/dL -> NaN",
        "totmcst": "negative cost values",
        "urine": f"{int((raw.urine == 0).sum())} zeros (anuria, kept)",
        "wblc": f"{int((raw.wblc == 0).sum())} zeros (kept)",
        "edu": "up to 31 years of schooling",
    }
    rows = []
    for col in raw.columns:
        s = raw[col]
        is_num = pd.api.types.is_numeric_dtype(s)
        if is_num and s.nunique() > 2:
            kind = "numeric"
            rng = f"{s.min():.4g} / {s.median():.4g} / {s.max():.4g}"
        elif is_num:
            kind = "binary"
            rng = f"{s.mean() * 100:.1f}% = 1"
        else:
            kind = "categorical"
            top = s.value_counts().head(2)
            rng = "; ".join(f"{k} ({v})" for k, v in top.items())
        note = (s2.POST_OUTCOME.get(col) or s2.MODEL_DERIVED.get(col) or s2.REDUNDANT.get(col)
                or s2.SENSITIVE.get(col) or anomalies.get(col, ""))
        rows.append({"column": col, "role": role_of(col), "type": kind, "unique": s.nunique(),
                     "missing %": round(s.isna().mean() * 100, 1), "min / median / max or top levels": rng,
                     "note": note})
    rows.append({"column": "dnr_at_entry", "role": "feature (derived)", "type": "binary",
                 "unique": 2, "missing %": round(clean.dnr_at_entry.isna().mean() * 100, 1),
                 "min / median / max or top levels": f"{clean.dnr_at_entry.mean() * 100:.1f}% = 1",
                 "note": "DNR already in place at study entry (baseline-safe part of dnr)"})
    audit = pd.DataFrame(rows)
    save_table(audit, "q1_audit", precision=1)
    summary["n_rows"], summary["n_cols_raw"] = raw.shape
    summary["n_duplicates"] = int(raw.drop(columns=[s2.ID]).duplicated().sum())
    summary["role_counts"] = audit.role.value_counts().to_dict()
    summary["n_features"] = len(s2.FEATURES)

    # class balance overall and by disease group
    bal = (raw.groupby("dzgroup")[s2.TARGET].agg(n="size", deaths="sum", rate="mean")
           .sort_values("rate").reset_index())
    overall = raw[s2.TARGET].mean()
    summary["positive_rate"] = round(overall, 4)
    save_table(bal.assign(rate=lambda d: (d.rate * 100).round(1)).rename(columns={"rate": "mortality %"}),
               "q1_mortality_by_group", precision=1)
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    ax.barh(bal.dzgroup, bal.rate * 100, color=C[0], height=0.62)
    ax.axvline(overall * 100, color=INK2, lw=1, ls="--", zorder=1)
    ax.text(overall * 100 + 0.6, -0.95, f"overall {overall * 100:.1f}%", color=INK2, fontsize=7.5)
    for i, r in bal.iterrows():
        ax.text(r.rate * 100 + 0.6, i, f"{r.rate * 100:.0f}%  (n={r.n})", va="center", fontsize=7.5,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5}, zorder=4)
    ax.set_xlabel("in-hospital mortality (%)")
    ax.set_xlim(0, max(bal.rate) * 100 + 18)
    ax.set_ylim(-1.3, len(bal) - 0.5)
    ax.grid(axis="y", visible=False)
    ax.set_title("In-hospital mortality by disease group")
    save_fig(fig, "q1_mortality_by_group")

    # missingness and its relation to the target (informative missingness)
    miss = []
    for col in raw.columns:
        m = raw[col].isna()
        if m.mean() >= 0.005:
            miss.append({"column": col, "role": role_of(col), "missing %": m.mean() * 100,
                         "mortality if missing %": raw[s2.TARGET][m].mean() * 100,
                         "mortality if observed %": raw[s2.TARGET][~m].mean() * 100})
    miss = pd.DataFrame(miss).sort_values("missing %")
    save_table(miss.round(1), "q1_missingness", precision=1)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.8), sharey=True)
    used = miss.role.eq("feature")
    y = np.arange(len(miss))
    axes[0].barh(y[used.values], miss["missing %"][used], color="#666666", height=0.62, label="used as feature")
    axes[0].barh(y[~used.values], miss["missing %"][~used], color="#c2c2c2", height=0.62,
                 label="excluded column (leaky or sensitive)")
    axes[0].set_yticks(y, miss.column)
    axes[0].set_xlabel("missing (%)")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    axes[0].grid(axis="y", visible=False)
    axes[0].set_title("Share of missing values")
    ax = axes[1]
    ax.hlines(y, miss["mortality if observed %"], miss["mortality if missing %"], color="#c2c2c2", lw=1.5)
    ax.scatter(miss["mortality if observed %"], y, color=C[0], s=28, zorder=3, label="value observed")
    ax.scatter(miss["mortality if missing %"], y, color=C[1], s=28, zorder=3, label="value missing")
    ax.axvline(overall * 100, color=INK2, lw=1, ls="--")
    ax.text(overall * 100 + 0.4, len(miss) - 0.4, "overall", color=INK2, fontsize=7.5)
    ax.set_xlabel("in-hospital mortality (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    ax.grid(axis="y", visible=False)
    ax.set_title("Mortality: value missing vs observed")
    fig.tight_layout()
    save_fig(fig, "q1_missingness")


# --------------------------------------------------------------------------------------------- b
def _rates(df: pd.DataFrame, seed: int, key) -> dict:
    """Positive rate and Coma share per partition for one 60/20/20 split (random if key is None)."""
    _, f_val, f_test = SPLIT_FRACTIONS
    rest, test = train_test_split(df.index, test_size=f_test, random_state=seed, stratify=key)
    key_r = None if key is None else key.loc[rest]
    train, val = train_test_split(rest, test_size=f_val / (1 - f_test), random_state=seed, stratify=key_r)
    return {p: (df.loc[i, s2.TARGET].mean(), (df.loc[i, "dzgroup"] == "Coma").mean())
            for p, i in (("train", train), ("val", val), ("test", test))}


def part_b(clean: pd.DataFrame) -> None:
    split = s2.save_split(clean)
    sizes = (split.merge(clean[[s2.ID, s2.TARGET]], on=s2.ID).groupby("part")[s2.TARGET]
             .agg(n="size", positives="sum", rate="mean").reindex(["train", "val", "test"]).reset_index())
    sizes["rate"] = (sizes["rate"] * 100).round(2)
    sizes = sizes.rename(columns={"rate": "positive %"})
    save_table(sizes, "q1_split_sizes", precision=2)
    summary["split_sizes"] = sizes.set_index("part")["n"].to_dict()

    p_all = clean[s2.TARGET].mean()
    coma_all = (clean.dzgroup == "Coma").mean()
    small_rng = np.random.default_rng(SEED)
    keys = {"random": None, "stratified (y)": clean[s2.TARGET].astype(str),
            "stratified (y x dzgroup)": clean[s2.TARGET].astype(str) + "|" + clean["dzgroup"].astype(str)}
    records = []
    for seed in range(1000):
        for method, key in keys.items():
            for p, (rate, coma) in _rates(clean, seed, key).items():
                records.append({"scenario": "full data (n=9,105)", "method": method, "seed": seed,
                                "part": p, "dev_y_pp": abs(rate - p_all) * 100,
                                "dev_coma_pp": abs(coma - coma_all) * 100})
        sub = clean.loc[small_rng.choice(clean.index, 300, replace=False)]
        p_sub = sub[s2.TARGET].mean()
        for method, key in (("random", None), ("stratified (y)", sub[s2.TARGET].astype(str))):
            for p, (rate, _) in _rates(sub, seed, key).items():
                records.append({"scenario": "subsample (n=300)", "method": method, "seed": seed,
                                "part": p, "dev_y_pp": abs(rate - p_sub) * 100, "dev_coma_pp": np.nan})
    # CV folds on the training partition
    X_tr, y_tr, _, _ = s2.get_dev()
    p_tr = y_tr.mean()
    for seed in range(200):
        for method, cv in (("random", KFold(5, shuffle=True, random_state=seed)),
                           ("stratified (y)", StratifiedKFold(5, shuffle=True, random_state=seed))):
            for k, (_, te) in enumerate(cv.split(X_tr, y_tr)):
                records.append({"scenario": "5-fold CV on train", "method": method, "seed": seed,
                                "part": f"fold{k}", "dev_y_pp": abs(y_tr.iloc[te].mean() - p_tr) * 100,
                                "dev_coma_pp": np.nan})
    sim = pd.DataFrame(records)
    sim.to_csv(RESULTS / "tables" / "q1_split_simulation_raw.csv", index=False)
    agg = (sim.groupby(["scenario", "method"], sort=False)
           .agg(mean_dev_y=("dev_y_pp", "mean"), p95_dev_y=("dev_y_pp", lambda v: v.quantile(.95)),
                max_dev_y=("dev_y_pp", "max"), mean_dev_coma=("dev_coma_pp", "mean"),
                p95_dev_coma=("dev_coma_pp", lambda v: v.quantile(.95)))
           .reset_index())
    agg.columns = ["scenario", "method", "mean |dev| y (pp)", "95th pct |dev| y (pp)", "max |dev| y (pp)",
                   "mean |dev| Coma share (pp)", "95th pct |dev| Coma share (pp)"]
    save_table(agg, "q1_split_comparison", precision=2)
    summary["split_comparison"] = agg.round(3).to_dict(orient="records")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
    panels = [("full data (n=9,105)", "dev_y_pp", "Target rate, full data"),
              ("subsample (n=300)", "dev_y_pp", "Target rate, n = 300 subsample"),
              ("full data (n=9,105)", "dev_coma_pp", "Coma-group share, full data")]
    colors = {"random": C[1], "stratified (y)": C[0], "stratified (y x dzgroup)": C[2]}
    for ax, (scen, col, title) in zip(axes, panels):
        d = sim[sim.scenario == scen]
        methods = [m for m in colors if m in d.method.unique()]
        data = [d.loc[d.method == m, col].dropna() for m in methods]
        bp = ax.boxplot(data, vert=False, widths=0.55, patch_artist=True, showfliers=False,
                        medianprops={"color": "#191919", "lw": 1.2})
        for patch, m in zip(bp["boxes"], methods):
            patch.set_facecolor(colors[m])
            patch.set_edgecolor(colors[m])
        for k, vals in enumerate(data, start=1):
            if vals.max() < 1e-9:
                ax.text(ax.get_xlim()[1] * 0.04, k, "exactly 0 in every split", va="center", fontsize=7.5,
                        color=INK2)
        ax.set_yticks(range(1, len(methods) + 1), [m.replace("stratified ", "strat. ") for m in methods])
        ax.set_xlabel("|partition − overall| (percentage points)")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save_fig(fig, "q1_split_deviation")


# --------------------------------------------------------------------------------------------- c
def part_c() -> None:
    save_table(RELEVANCE, "q1_preprocessing_relevance")
    X_tr, _, _, _ = s2.get_dev()
    rows = []
    for fam in ("linear", "knn", "categorical_nb", "tree"):
        pre = build_preprocessor(fam).fit(X_tr)
        rows.append({"family": fam, "input columns": X_tr.shape[1],
                     "output columns": np.asarray(pre.transform(X_tr.head(2))).shape[1]})
    save_table(pd.DataFrame(rows), "q1_preprocessing_dims")


# --------------------------------------------------------------------------------------------- d
def _eval(make_pipe, X_tr, y_tr, X_va, y_va) -> dict:
    """CV on train with the shared folds, then refit on all train rows and score once on VAL."""
    cv = cross_validate(make_pipe(), X_tr, y_tr, cv=CV, scoring=SCORING, n_jobs=N_JOBS)
    model = make_pipe().fit(X_tr, y_tr)
    return _pack(cv, model, X_va, y_va)


def _pack(cv, model, X_va, y_va) -> dict:
    prob = model.predict_proba(X_va)[:, 1]
    return {"CV AUC": cv["test_auc"].mean(), "CV AUC sd": cv["test_auc"].std(),
            "CV Macro-F1": cv["test_f1"].mean(), "CV Macro-F1 sd": cv["test_f1"].std(),
            "VAL AUC": roc_auc_score(y_va, prob), "VAL Macro-F1": f1_score(y_va, model.predict(X_va), average="macro")}


def _lr():
    return LogisticRegression(max_iter=5000)


def _extended_dev(extra_cols):
    """Train/val frames with additional (normally excluded) columns, same split as everywhere."""
    df = s2.load_clean().set_index(s2.ID)
    for c in extra_cols:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(object)
    part = pd.read_csv(s2.SPLIT_FILE).set_index(s2.ID)["part"].reindex(df.index)
    cols = s2.FEATURES + list(extra_cols)
    tr, va = df[part == "train"], df[part == "val"]
    return tr[cols], tr[s2.TARGET], va[cols], va[s2.TARGET]


def part_d() -> None:
    X_tr, y_tr, X_va, y_va = s2.get_dev()
    rows = []

    def add(scenario, procedure, model, res):
        rows.append({"scenario": scenario, "procedure": procedure, "model": model, **res})

    # V0 valid reference
    def valid_lr():
        return Pipeline([("pre", build_preprocessor("linear")), ("clf", _lr())])
    base = _eval(valid_lr, X_tr, y_tr, X_va, y_va)
    add("reference", "VALID: preprocessing inside CV", "LR", base)

    # I0 imputation + scaling fitted on all development rows before CV
    pre_all = build_preprocessor("linear").fit(pd.concat([X_tr, X_va]))
    Z_tr, Z_va = pre_all.transform(X_tr), pre_all.transform(X_va)
    cv = cross_validate(_lr(), Z_tr, y_tr, cv=CV, scoring=SCORING, n_jobs=N_JOBS)
    add("I0 global preprocessing", "INVALID: impute/scale fit on train+val before CV", "LR",
        _pack(cv, _lr().fit(Z_tr, y_tr), Z_va, y_va))

    # I1 feature selection on all rows, in a signal-free setting (pure noise predictors)
    rng = np.random.default_rng(SEED)
    n_noise, k = 2000, 20
    N_tr = rng.standard_normal((len(X_tr), n_noise))
    N_va = rng.standard_normal((len(X_va), n_noise))
    add("I1 selection on pure noise", "VALID: SelectKBest inside CV", "LR",
        _eval(lambda: Pipeline([("sel", SelectKBest(f_classif, k=k)), ("clf", _lr())]), N_tr, y_tr, N_va, y_va))
    sel = SelectKBest(f_classif, k=k).fit(N_tr, y_tr)  # sees every training row, incl. CV validation folds
    cv = cross_validate(_lr(), sel.transform(N_tr), y_tr, cv=CV, scoring=SCORING, n_jobs=N_JOBS)
    add("I1 selection on pure noise", "INVALID: SelectKBest fit on all train rows before CV", "LR",
        _pack(cv, _lr().fit(sel.transform(N_tr), y_tr), sel.transform(N_va), y_va))

    # I2 post-outcome and model-derived columns added back
    groups = {
        "+ slos (length of stay)": ["slos"], "+ d.time": ["d.time"], "+ death": ["death"],
        "+ dnrday": ["dnrday"], "+ raw dnr": ["dnr"], "+ charges, totcst, totmcst": ["charges", "totcst", "totmcst"],
        "+ avtisst": ["avtisst"], "+ sfdm2": ["sfdm2"], "+ surv2m, surv6m, sps": ["surv2m", "surv6m", "sps"],
    }
    # A linear model cannot exploit non-monotonic leaks (e.g. length of stay), so I2 also uses a
    # gradient-boosted tree model; each gain is measured against that model's own valid baseline.
    i2_models = {"LR": ("linear", _lr),
                 "HistGB": ("tree", lambda: HistGradientBoostingClassifier(random_state=SEED))}
    hgb_base = _eval(lambda: Pipeline([("pre", build_preprocessor("tree")),
                                       ("clf", HistGradientBoostingClassifier(random_state=SEED))]),
                     X_tr, y_tr, X_va, y_va)
    add("reference", "VALID: preprocessing inside CV", "HistGB", hgb_base)
    baselines = {"LR": base, "HistGB": hgb_base}
    leak_rows = []
    for label, extra in groups.items():
        Xe_tr, ye_tr, Xe_va, ye_va = _extended_dev(extra)
        num_extra = [c for c in extra if pd.api.types.is_numeric_dtype(Xe_tr[c])]
        cat_extra = [c for c in extra if c not in num_extra]
        for mname, (fam, est) in i2_models.items():
            def mk(num_extra=num_extra, cat_extra=cat_extra, fam=fam, est=est):
                pre = build_preprocessor(fam, numeric=s2.NUMERIC + num_extra,
                                         categorical=s2.CATEGORICAL + cat_extra)
                return Pipeline([("pre", pre), ("clf", est())])
            res = _eval(mk, Xe_tr, ye_tr, Xe_va, ye_va)
            add("I2 " + label, "INVALID: post-outcome / model-derived feature", mname, res)
            leak_rows.append({"added": label, "kind": "model-derived" if "surv" in label else "post-outcome",
                              "model": mname, "CV AUC": res["CV AUC"], "VAL AUC": res["VAL AUC"],
                              "gain VAL AUC": res["VAL AUC"] - baselines[mname]["VAL AUC"]})

    # I3 random oversampling before CV vs inside CV
    models = {"LR": ("linear", _lr), "kNN (k=5)": ("knn", lambda: KNeighborsClassifier(5)),
              "Tree (unpruned)": ("tree", lambda: DecisionTreeClassifier(random_state=SEED))}
    X_os, y_os = RandomOverSampler(random_state=SEED).fit_resample(X_tr, y_tr)
    for name, (fam, est) in models.items():
        add("I3 oversampling", "VALID: oversample inside each training fold", name,
            _eval(lambda fam=fam, est=est: ImbPipeline([("pre", build_preprocessor(fam)),
                                                        ("ros", RandomOverSampler(random_state=SEED)),
                                                        ("clf", est())]), X_tr, y_tr, X_va, y_va))
        mk = lambda fam=fam, est=est: Pipeline([("pre", build_preprocessor(fam)), ("clf", est())])  # noqa: E731
        cv = cross_validate(mk(), X_os, y_os, cv=CV, scoring=SCORING, n_jobs=N_JOBS)
        add("I3 oversampling", "INVALID: oversample all train rows, then CV", name,
            _pack(cv, mk().fit(X_os, y_os), X_va, y_va))

    res = pd.DataFrame(rows)
    res["optimism (CV-VAL AUC)"] = res["CV AUC"] - res["VAL AUC"]
    res["optimism (CV-VAL F1)"] = res["CV Macro-F1"] - res["VAL Macro-F1"]
    save_table(res, "q1_leakage_demo", precision=3)
    save_table(pd.DataFrame(leak_rows), "q1_leakage_features", precision=3)
    summary["leakage"] = res.round(4).to_dict(orient="records")

    # figure: CV vs VAL for the headline scenarios
    show = res[~res.scenario.str.startswith("I2") & ~((res.scenario == "reference") & (res.model == "HistGB"))].copy()
    show["label"] = show.apply(lambda r: f"{r.scenario.split(' ', 1)[-1]} | {r.model} | "
                                         f"{'INVALID' if r.procedure.startswith('INVALID') else 'valid'}", axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), sharey=True)
    y = np.arange(len(show))[::-1]
    for ax, metric in zip(axes, ["AUC", "Macro-F1"]):
        ax.hlines(y, show[f"VAL {metric}"], show[f"CV {metric}"], color="#c2c2c2", lw=1.5)
        ax.scatter(show[f"CV {metric}"], y, color=C[0], s=30, zorder=3, label="5-fold CV on train")
        ax.scatter(show[f"VAL {metric}"], y, color=C[1], s=30, zorder=3, label="held-out validation")
        ax.set_xlabel(metric)
        ax.grid(axis="y", visible=False)
        ax.set_title(metric)
    axes[0].set_yticks(y, show.label, fontsize=7.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.6, -0.04))
    fig.suptitle("What cross-validation reports vs what held-out validation confirms", x=0.02, ha="left",
                 fontweight="bold", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_fig(fig, "q1_leakage_cv_vs_val")

    lf = pd.DataFrame(leak_rows)
    wide = lf.pivot(index="added", columns="model", values="gain VAL AUC")
    wide = wide.loc[wide.max(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    y = np.arange(len(wide))
    ax.hlines(y, wide.min(axis=1), wide.max(axis=1), color="#c2c2c2", lw=1.5)
    for (m, col), lab in zip([("LR", C[0]), ("HistGB", C[1])],
                             [f"logistic regression (valid AUC {base['VAL AUC']:.3f})",
                              f"gradient boosting (valid AUC {hgb_base['VAL AUC']:.3f})"]):
        ax.scatter(wide[m], y, color=col, s=30, zorder=3, label=lab)
    labels = [a + ("  [model-derived]" if "surv" in a else "") for a in wide.index]
    ax.set_yticks(y, labels)
    ax.axvline(0, color="#c2c2c2", lw=1)
    ax.set_xlabel("gain in validation AUC from adding the column(s)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("Leaky columns inflate held-out validation scores too")
    save_fig(fig, "q1_leakage_features")


def sensitive_ablation() -> None:
    """Evidence for excluding race/income: their predictive value, and per-group validation results."""
    models = {"LR": ("linear", _lr),
              "HistGB": ("tree", lambda: HistGradientBoostingClassifier(random_state=SEED))}
    rows, main_probs = [], {}
    for label, extra in [("main model (without)", []), ("+ race", ["race"]), ("+ income", ["income"]),
                         ("+ race + income", ["race", "income"])]:
        Xe_tr, ye_tr, Xe_va, ye_va = _extended_dev(extra)
        for mname, (fam, est) in models.items():
            def mk(fam=fam, est=est, extra=extra):
                return Pipeline([("pre", build_preprocessor(fam, categorical=s2.CATEGORICAL + extra)),
                                 ("clf", est())])
            rows.append({"inputs": label, "model": mname, **_eval(mk, Xe_tr, ye_tr, Xe_va, ye_va)})
            if not extra:
                main_probs[mname] = mk().fit(Xe_tr, ye_tr).predict_proba(Xe_va)[:, 1]
    abl = pd.DataFrame(rows)
    save_table(abl[["inputs", "model", "CV AUC", "CV AUC sd", "VAL AUC", "VAL Macro-F1"]],
               "q1_sensitive_ablation", precision=4)
    summary["sensitive_ablation"] = abl.round(4).to_dict(orient="records")

    _, _, _, y_va = s2.get_dev()
    groups = s2.get_groups("val")
    per = []
    for col in ["race", "income"]:
        for g, idx in groups.groupby(col).groups.items():
            m = y_va.index.isin(idx)
            if m.sum() < 40:
                continue
            p = main_probs["LR"][m]
            per.append({"attribute": col, "group": g, "n (val)": int(m.sum()),
                        "observed mortality %": y_va[m].mean() * 100, "mean predicted %": p.mean() * 100,
                        "AUC": roc_auc_score(y_va[m], p) if y_va[m].nunique() == 2 else np.nan})
    save_table(pd.DataFrame(per), "q1_per_group_val", precision=3)


# --------------------------------------------------------------------------------------------- e
def _box(ax, x, y, w, h, text, edge="#c2c2c2", face="#f7f7f7", lw=1.0, bold_first=True):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                fc=face, ec=edge, lw=lw))
    lines = text.split("\n")
    ax.text(x + w / 2, y + h / 2, lines[0] + ("\n" + "\n".join(lines[1:]) if len(lines) > 1 else ""),
            ha="center", va="center", fontsize=7.6, color="#191919", linespacing=1.35)
    if bold_first:
        pass


def _arrow(ax, x0, y0, x1, y1, dashed=False):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops={"arrowstyle": "-|>", "color": "#666666", "lw": 1.1,
                            "linestyle": "--" if dashed else "-", "shrinkA": 0, "shrinkB": 0})


def protocol_diagram() -> None:
    n_excl = len(s2.POST_OUTCOME) + len(s2.MODEL_DERIVED) + len(s2.REDUNDANT)
    n_feat = len(s2.FEATURES)
    sizes = pd.read_csv(RESULTS / "tables" / "q1_split_sizes.csv").set_index("part")["n"]
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    ax.set_xlim(0, 105)
    ax.set_ylim(0, 44)
    ax.axis("off")
    _box(ax, 0.5, 16.5, 15, 11, "SUPPORT2 (UCI 880)\n9,105 patients\n48 columns\ntarget: hospdead\n25.9% positive")
    _box(ax, 19.5, 11.5, 19, 21, f"Stateless cleaning\n(no fitted statistics)\n• drop id + {n_excl} leaky /\n"
         "  redundant columns\n• race, income: audit only\n• impossible zeros → NaN\n• dnr → dnr_at_entry\n"
         f"→ {n_feat} baseline features")
    _box(ax, 42.5, 16.5, 12, 11, "Stratified split\non hospdead\n60 / 20 / 20\nseed 463")
    _box(ax, 59, 33, 14.5, 9, f"TRAIN\n{sizes['train']:,} patients", edge=C[0], lw=1.6)
    _box(ax, 59, 17.5, 14.5, 9, f"VALIDATION\n{sizes['val']:,} patients", edge=C[2], lw=1.6)
    _box(ax, 59, 2, 14.5, 9, f"TEST (locked)\n{sizes['test']:,} patients", edge="#dc3c3d", lw=1.6)
    _box(ax, 78, 31.5, 26, 12, "5-fold stratified CV inside TRAIN\nimpute · encode · scale · resample ·\n"
         "select fitted on 4 folds, scored on 1\n→ hyperparameters by Macro-F1")
    _box(ax, 78, 16, 26, 12, "Validation (each tuned model once)\nmodel comparison · error analysis\n"
         "robustness · paired bootstrap ·\npermutation importance")
    _box(ax, 78, 0.5, 26, 12, "Q5e only: freeze configs + rule\nrefit on TRAIN+VAL\n"
         "one evaluation on TEST\n(lock file prevents re-runs)")
    _arrow(ax, 16, 22, 19.4, 22)
    _arrow(ax, 39, 22, 42.4, 22)
    for yy in (37.5, 22, 6.5):
        _arrow(ax, 55, 22, 58.9, yy)
    for yy in (37.5, 22, 6.5):
        _arrow(ax, 73.8, yy, 77.9, yy)
    _arrow(ax, 91, 31.3, 91, 28.2)
    _arrow(ax, 91, 15.8, 91, 12.7, dashed=True)
    ax.text(92, 29.6, "tuned models", fontsize=7, color=INK2)
    ax.text(92, 14.1, "frozen selection", fontsize=7, color=INK2)
    save_fig(fig, "q1_protocol")


def part_e() -> None:
    protocol_diagram()
    leak = pd.read_csv(RESULTS / "tables" / "q1_leakage_demo.csv")
    feats = pd.read_csv(RESULTS / "tables" / "q1_leakage_features.csv")
    comp = pd.read_csv(RESULTS / "tables" / "q1_split_comparison.csv")

    def pick(scen, proc_prefix, model):
        r = leak[(leak.scenario == scen) & leak.procedure.str.startswith(proc_prefix) & (leak.model == model)]
        return r.iloc[0]
    noise = pick("I1 selection on pure noise", "INVALID", "LR")
    tree_os = pick("I3 oversampling", "INVALID", "Tree (unpruned)")
    knn_os = pick("I3 oversampling", "INVALID", "kNN (k=5)")
    dtime = feats[(feats.added == "+ d.time") & (feats.model == "HistGB")].iloc[0]
    rnd300 = comp[(comp.scenario == "subsample (n=300)") & (comp.method == "random")].iloc[0]
    coma = comp[(comp.scenario == "full data (n=9,105)") & (comp.method == "stratified (y)")].iloc[0]
    rows = [
        ["Post-outcome feature in the inputs",
         "Information that only exists after the outcome is present in training AND evaluation rows, so "
         "held-out scores are inflated too; the model fails at deployment time.",
         f"Adding d.time raises validation AUC by +{dtime['gain VAL AUC']:.3f} (HistGB); "
         "dnrday is a copy of slos for patients without DNR.",
         f"Column-role audit against the day-3 baseline; "
         f"{len(s2.POST_OUTCOME) + len(s2.MODEL_DERIVED)} leaky columns excluded before any fitting."],
        ["Data-dependent step fitted outside the CV loop",
         "Feature selection (or target encoding) sees the CV validation folds, so CV scores are optimistic "
         "and model selection is biased toward the leak.",
         f"On 2,000 pure-noise columns: CV AUC {noise['CV AUC']:.3f} vs validation AUC {noise['VAL AUC']:.3f}.",
         "All imputation, scaling, encoding, selection inside one Pipeline refit per fold."],
        ["Resampling before splitting",
         "Copies of the same minority patient land in both CV-train and CV-validation folds; memorising "
         "models look excellent, and folds no longer have the real class ratio.",
         f"Unpruned tree: CV Macro-F1 {tree_os['CV Macro-F1']:.3f} vs validation {tree_os['VAL Macro-F1']:.3f}; "
         f"kNN CV AUC {knn_os['CV AUC']:.3f} vs {knn_os['VAL AUC']:.3f}.",
         "Oversampling only inside imblearn pipelines, i.e. inside each training fold."],
        ["Unrepresentative partitions",
         "With few samples, random splits can shift the class ratio or a subgroup's share, so per-split "
         "metrics differ for reasons unrelated to the model.",
         f"Random 60/20/20 split of n=300: class rate off by up to {rnd300['max |dev| y (pp)']:.1f} pp; "
         f"y-stratification leaves Coma share drifting ({coma['95th pct |dev| Coma share (pp)']:.2f} pp, 95th pct).",
         "Stratified split and folds; report fold SD and bootstrap CIs; subgroup error analysis."],
        ["Test-set reuse for decisions",
         "Choosing models, thresholds or weights after seeing test results turns the test set into a second "
         "validation set; the reported score is then a maximum over attempts.",
         "Procedural (no experiment run, to keep the test set untouched).",
         "Test indices readable only by final_test.py; frozen config hashed; lock file blocks re-runs."],
    ]
    save_table(pd.DataFrame(rows, columns=["Failure mode", "Why results become invalid",
                                           "Evidence in this study", "Safeguard used"]),
               "q1_failure_modes")


# --------------------------------------------------------------------------------------------- main
def main() -> None:
    t0 = time.time()
    raw = load_support2()
    clean = s2.clean(raw)
    part_a(raw, clean)
    part_b(clean)
    part_c()
    part_d()
    sensitive_ablation()
    part_e()
    summary["runtime_s"] = round(time.time() - t0, 1)
    (RESULTS / "q1_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
