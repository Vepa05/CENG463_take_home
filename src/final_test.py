"""Q5e: the one-time evaluation of the frozen candidates on the locked TEST partition.

Before TEST is touched the script checks that
  * results/frozen_selection.json is intact (every candidate's sha256 and the combined hash match),
  * the current code still builds every candidate exactly as when it was frozen (structure and parameters),
  * the raw data file and the split file are byte-identical to the ones the selection was made on.
It then takes the test lock: results/test_lock.json records the sha256 of the frozen file. If a lock
exists for a different frozen file the script refuses to run: TEST has already been used, so a changed
selection could no longer be evaluated honestly. Re-running with the identical frozen file is allowed
and reproduces the same numbers (every seed is fixed); each run is appended to the lock.

Nothing here feeds back into the selection: hyperparameters, rules, weights and the selected model are
read from the frozen file and never changed.

Run: python -m src.final_test
Outputs: results/tables/q5_test_*, results/figures/q5_test.*, results/q5_test_summary.json,
         results/test_lock.json
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from matplotlib.lines import Line2D
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, f1_score

from src import support2 as s2
from src.config import DATA_RAW, DATASETS, N_JOBS, RESULTS, SEED, TABLES
from src.data import sha256_of
from src.evaluation import bootstrap_metrics, classification_metrics, wilson
from src.models import candidate_fingerprint, make_candidate
from src.reporting import INK, INK2, MODEL_COLORS, save_fig, save_table

FROZEN = RESULTS / "frozen_selection.json"
LOCK = RESULTS / "test_lock.json"
LABELS = {"LR": "Logistic regression", "CategoricalNB": "Categorical NB", "kNN": "k-NN", "DT": "Decision tree",
          "RF": "Random forest", "AdaBoost": "AdaBoost", "GB": "Gradient boosting"}
SMALL_GROUP = 50  # groups with fewer TEST patients are flagged as too small to read much into
summary: dict = {}
_T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - _T0:6.0f}s] {msg}", flush=True)


def _ci(v, lo, hi, d=3) -> str:
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


# --------------------------------------------------------------------------------------------- guards
def verify_frozen(path=FROZEN, *, data_file=None, split_file=None) -> tuple[dict, str]:
    """Load the frozen selection and refuse if any recorded hash no longer matches."""
    raw = path.read_bytes()
    frozen = json.loads(raw)
    for c in frozen["candidates"]:
        core = {k: c[k] for k in ("model", "params", "rule")}
        if hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest() != c["sha256"]:
            raise RuntimeError(f"candidate {c['model']} was edited after it was frozen")
        if candidate_fingerprint(c) != c["built"]:
            raise RuntimeError(f"the code now builds candidate {c['model']} differently from when it was frozen")
    combined = hashlib.sha256(json.dumps(frozen["candidates"], sort_keys=True).encode()).hexdigest()
    if combined != frozen["hashes"]["candidates"]:
        raise RuntimeError("the candidate list was edited after it was frozen")
    if frozen["selected"] not in [c["model"] for c in frozen["candidates"]]:
        raise RuntimeError("the selected model is not one of the frozen candidates")
    data_file = data_file or DATA_RAW / "support2" / DATASETS["support2"]["filename"]
    split_file = split_file or s2.SPLIT_FILE
    if sha256_of(data_file) != frozen["hashes"]["data"]:
        raise RuntimeError("data file differs from the one the selection was made on")
    if sha256_of(split_file) != frozen["hashes"]["split"]:
        raise RuntimeError("split file differs from the one the selection was made on")
    if frozen["versions"]["scikit-learn"] != sklearn.__version__:
        warnings.warn(f"scikit-learn {sklearn.__version__} differs from {frozen['versions']['scikit-learn']} "
                      "used for the selection; numbers may not reproduce exactly")
    return frozen, hashlib.sha256(raw).hexdigest()  # same as `sha256sum frozen_selection.json`


def take_lock(frozen_sha: str, lock_path=LOCK,
              note: str = "TEST partition unlocked once for Q5e; re-runs only with the identical frozen file") -> dict:
    """First run: create the lock. Later runs: allowed only for the identical frozen file."""
    now = dt.datetime.now().isoformat(timespec="seconds")
    if lock_path.exists():
        lock = json.loads(lock_path.read_text())
        if lock["frozen_sha256"] != frozen_sha:
            raise PermissionError(
                f"TEST was already evaluated on {lock['first_run']} for a different frozen selection "
                f"(sha256 {lock['frozen_sha256'][:12]}...). Refusing: a changed selection can no longer be "
                "evaluated honestly on the same test set.")
        lock["reruns"].append(now)
    else:
        lock = {"frozen_sha256": frozen_sha, "first_run": now, "reruns": [], "note": note}
    lock_path.write_text(json.dumps(lock, indent=2) + "\n")
    return lock


# --------------------------------------------------------------------------------------------- evaluation
def _fit_predict(spec, fit_on, X_fit, y_fit, X_eval: dict):
    m = clone(make_candidate(spec)).fit(X_fit, y_fit)
    out = {k: (m.predict(X), m.predict_proba(X)[:, 1]) for k, X in X_eval.items()}
    return spec["model"], fit_on, float(getattr(m, "threshold_", 0.5)), out


def group_table(y, pred, groups: pd.DataFrame) -> pd.DataFrame:
    """Per race / income group: size, mortality, share flagged, recall (died) and false-positive rate
    with Wilson 95% intervals. Macro-F1 only where both outcomes occur."""
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(bool)
    rows = []
    for col in groups.columns:
        g = groups[col].to_numpy()
        levels = sorted(set(g), key=lambda v: (v == "missing", -(g == v).sum()))
        for v in levels:
            i = g == v
            n, pos = int(i.sum()), int(y[i].sum())
            tp, fp = int((pred[i] & (y[i] == 1)).sum()), int((pred[i] & (y[i] == 0)).sum())
            rl, rh = wilson(tp, pos)
            fl, fh = wilson(fp, n - pos)
            both = 0 < pos < n
            rows.append({"attribute": col, "group": v, "n": n, "died": pos, "% died": 100 * pos / n,
                         "% flagged": 100 * pred[i].mean(),
                         "recall died": tp / pos if pos else np.nan, "recall lo": float(rl), "recall hi": float(rh),
                         "false-positive rate": fp / (n - pos) if n > pos else np.nan,
                         "FPR lo": float(fl), "FPR hi": float(fh),
                         "Macro-F1": f1_score(y[i], pred[i].astype(int), average="macro") if both else np.nan,
                         "small group": n < SMALL_GROUP})
    return pd.DataFrame(rows)


def main() -> None:
    frozen, frozen_sha = verify_frozen()
    lock = take_lock(frozen_sha)
    log(f"frozen selection verified (sha256 {frozen_sha[:12]}...), lock taken; reruns so far: {len(lock['reruns'])}")
    specs = {c["model"]: c for c in frozen["candidates"]}
    sel = frozen["selected"]
    B = frozen["final_protocol"]["intervals"]["B"]

    X_tr, y_tr, X_va, y_va = s2.get_dev()
    X_te, y_te = s2.get_test(i_am_final_test=True)
    groups = s2.get_groups("test", i_am_final_test=True)
    assert groups.index.equals(X_te.index)
    X_full, y_full = pd.concat([X_tr, X_va]), pd.concat([y_tr, y_va])
    yt = y_te.to_numpy()
    summary["sizes"] = {"train+val": len(X_full), "test": len(X_te), "test deaths": int(yt.sum())}

    jobs = [(specs[m], "TRAIN+VAL", X_full, y_full, {"test": X_te}) for m in specs] + \
           [(specs[m], "TRAIN", X_tr, y_tr, {"test": X_te, "val": X_va}) for m in specs]
    jobs.sort(key=lambda j: j[0]["model"] != "AdaBoost")  # slowest first
    out = Parallel(n_jobs=N_JOBS)(delayed(_fit_predict)(*j) for j in jobs)
    res = {(m, fit_on): (thr, preds) for m, fit_on, thr, preds in out}
    log("all candidates refit and scored")

    # ---- primary: TRAIN+VAL refits on TEST, with paired bootstrap intervals (patient unit)
    order = [m for m in json.loads((RESULTS / "q5_summary.json").read_text())["repeated_cv"]["order"]]
    primary = {m: res[(m, "TRAIN+VAL")][1]["test"] for m in order}
    boot = bootstrap_metrics(yt, primary, B=B, seed=frozen["final_protocol"]["intervals"]["seed"])
    rows, raw, per_class = [], [], []
    for m in order:
        pred, prob = primary[m]
        met = classification_metrics(yt, pred, prob)
        f_lo, f_hi = np.percentile(boot[m]["Macro-F1"], [2.5, 97.5])
        a_lo, a_hi = np.percentile(boot[m]["ROC-AUC"], [2.5, 97.5])
        rows.append({"candidate": LABELS[m] + (" (selected)" if m == sel else ""),
                     "threshold": res[(m, "TRAIN+VAL")][0], "Macro-F1 [95% CI]": _ci(met["Macro-F1"], f_lo, f_hi),
                     "ROC-AUC [95% CI]": _ci(met["ROC-AUC"], a_lo, a_hi), "Accuracy": met["Accuracy"],
                     "Balanced acc.": met["Balanced acc."], "PR-AUC": met["PR-AUC"], "Brier": met["Brier"],
                     "Recall died": met["R died"], "Recall survived": met["R survived"],
                     "% predicted died": 100 * pred.mean()})
        raw.append({"model": m, "fit on": "TRAIN+VAL", "threshold": res[(m, "TRAIN+VAL")][0], **met,
                    "Macro-F1 lo": f_lo, "Macro-F1 hi": f_hi, "ROC-AUC lo": a_lo, "ROC-AUC hi": a_hi})
        for k, cls in [(0, "survived"), (1, "died")]:
            per_class.append({"candidate": LABELS[m], "class": cls, "Precision": met[f"P {cls}"],
                              "Recall": met[f"R {cls}"], "F1": met[f"F1 {cls}"], "support": int((yt == k).sum())})
    save_table(pd.DataFrame(rows), "q5_test_metrics", precision=3)
    save_table(pd.DataFrame(per_class), "q5_test_per_class", precision=3)

    # ---- development estimates next to the test result (rank changes are the interesting part)
    folds = pd.read_csv(TABLES / "q5_cv_folds_raw.csv")
    cv = folds.groupby("model")[["Macro-F1", "ROC-AUC"]].agg(["mean", "std"])
    dev_rows = []
    for m in order:
        val = classification_metrics(y_va.to_numpy(), *res[(m, "TRAIN")][1]["val"])
        te_tr = classification_metrics(yt, *res[(m, "TRAIN")][1]["test"])
        te = classification_metrics(yt, *primary[m])
        raw.append({"model": m, "fit on": "TRAIN", "threshold": res[(m, "TRAIN")][0], **te_tr})
        dev_rows.append({"candidate": LABELS[m], "CV Macro-F1 (5x5)": f"{cv.loc[m, ('Macro-F1', 'mean')]:.3f} +/- "
                                                                      f"{cv.loc[m, ('Macro-F1', 'std')]:.3f}",
                         "VAL Macro-F1": val["Macro-F1"], "TEST Macro-F1, TRAIN fit": te_tr["Macro-F1"],
                         "TEST Macro-F1, TRAIN+VAL refit": te["Macro-F1"],
                         "CV ROC-AUC": cv.loc[m, ("ROC-AUC", "mean")], "VAL ROC-AUC": val["ROC-AUC"],
                         "TEST ROC-AUC, refit": te["ROC-AUC"]})
    dev = pd.DataFrame(dev_rows)
    q5_val = {r["model"]: r["VAL Macro-F1 now"]
              for r in json.loads((RESULTS / "q5_summary.json").read_text())["val_reproduction_check"]}
    same = {m: abs(r["VAL Macro-F1"] - q5_val[m]) < 1e-4 for m, r in zip(order, dev_rows)}
    summary["train_fits_reproduce_q5_val"] = same
    log("TRAIN-only refits reproduce the Q5 VAL scores: " + ("yes" if all(same.values()) else f"NO {same}"))
    dev["CV rank"] = np.arange(1, len(dev) + 1)
    dev["TEST rank"] = dev["TEST Macro-F1, TRAIN+VAL refit"].rank(ascending=False, method="min").astype(int)
    save_table(dev, "q5_test_vs_dev", precision=3)
    pd.DataFrame(raw).to_csv(TABLES / "q5_test_metrics_raw.csv", index=False)

    # ---- selected model: confusion matrix, paired differences to the others, per-group results
    pred_s, prob_s = primary[sel]
    cm = confusion_matrix(yt, pred_s, labels=[0, 1])
    save_table(pd.DataFrame(cm, index=["true survived", "true died"], columns=["pred. survived", "pred. died"]),
               "q5_test_confusion", index=True, precision=0)
    paired = []
    for m in order:
        if m == sel:
            continue
        d = boot[sel]["Macro-F1"] - boot[m]["Macro-F1"]
        da = boot[sel]["ROC-AUC"] - boot[m]["ROC-AUC"]
        pt = classification_metrics(yt, *primary[sel])
        po = classification_metrics(yt, *primary[m])
        paired.append({"comparison": f"{LABELS[sel]} - {LABELS[m]}",
                       "diff Macro-F1 [95% CI]": _ci(pt["Macro-F1"] - po["Macro-F1"], *np.percentile(d, [2.5, 97.5])),
                       "share of resamples diff <= 0": float((d <= 0).mean()),
                       "diff ROC-AUC [95% CI]": _ci(pt["ROC-AUC"] - po["ROC-AUC"], *np.percentile(da, [2.5, 97.5]))})
    save_table(pd.DataFrame(paired), "q5_test_paired", precision=3)
    grp = group_table(yt, pred_s.astype(bool), groups)
    shown = grp.assign(**{"recall died [95% CI]": [_ci(r["recall died"], r["recall lo"], r["recall hi"], 2)
                                                   for _, r in grp.iterrows()],
                          "FPR [95% CI]": [_ci(r["false-positive rate"], r["FPR lo"], r["FPR hi"], 2)
                                           for _, r in grp.iterrows()]})
    save_table(shown[["attribute", "group", "n", "died", "% died", "% flagged", "recall died [95% CI]",
                      "FPR [95% CI]", "Macro-F1", "small group"]], "q5_test_groups", precision=2)
    grp.to_csv(TABLES / "q5_test_groups_raw.csv", index=False)

    summary.update({"selected": sel, "frozen_sha256": frozen_sha, "lock": lock, "bootstrap_B": B,
                    "metrics": pd.DataFrame(raw).round(4).to_dict(orient="records"),
                    "vs_dev": dev.round(4).to_dict(orient="records"), "paired": paired,
                    "confusion_selected": cm.tolist(), "groups": grp.round(4).to_dict(orient="records")})
    _figure(order, sel, cv, dev, raw, grp)
    summary["runtime_s"] = round(time.time() - _T0, 1)
    (RESULTS / "q5_test_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log("done")


def _figure(order, sel, cv, dev, raw, grp):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    rawd = pd.DataFrame(raw)
    prim = rawd[rawd["fit on"] == "TRAIN+VAL"].set_index("model")
    ypos = {m: len(order) - 1 - i for i, m in enumerate(order)}
    for m in order:
        y0 = ypos[m]
        ax.errorbar(cv.loc[m, ("Macro-F1", "mean")], y0 + 0.22, xerr=cv.loc[m, ("Macro-F1", "std")], fmt="D",
                    color=INK2, mfc="white", ms=5, capsize=2.5, lw=1.2)
        ax.plot(dev.set_index("candidate").loc[LABELS[m], "VAL Macro-F1"], y0, marker="o", color=INK2, mfc="white",
                ms=5.5, ls="none")
        r = prim.loc[m]
        ax.plot([r["Macro-F1 lo"], r["Macro-F1 hi"]], [y0 - 0.22] * 2, color=MODEL_COLORS[m], lw=2)
        ax.plot(r["Macro-F1"], y0 - 0.22, marker="o", color=MODEL_COLORS[m], ms=6.5, ls="none")
    ax.set_yticks(list(ypos.values()), [LABELS[m] + (" (selected)" if m == sel else "") for m in ypos])
    for t in ax.get_yticklabels():
        if "selected" in t.get_text():
            t.set_fontweight("bold")
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Macro-F1", title="(a) Development estimates vs the one test run")
    handles = [Line2D([], [], marker="D", color=INK2, mfc="white", ms=5, label="5x5 CV on TRAIN (mean +/- sd)"),
               Line2D([], [], marker="o", color=INK2, mfc="white", ms=5.5, ls="none", label="VAL (TRAIN fit)"),
               Line2D([], [], marker="o", color=INK, ms=6.5, lw=2, label="TEST, TRAIN+VAL refit (95% CI)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1)

    ax = axes[1]
    g = grp.reset_index(drop=True)
    ys = np.arange(len(g))[::-1].astype(float)
    # gap between the two attributes
    ys[g["attribute"].to_numpy() == g["attribute"].iloc[-1]] -= 0.6
    for col, color, mk in [("recall died", INK, "o"), ("false-positive rate", INK2, "s")]:
        lo, hi = ("recall lo", "recall hi") if col == "recall died" else ("FPR lo", "FPR hi")
        off = 0.15 if col == "recall died" else -0.15
        for y0, (_, r) in zip(ys, g.iterrows()):
            ax.plot([r[lo], r[hi]], [y0 + off] * 2, color=color, lw=1.4, alpha=0.55 if r["small group"] else 1)
            ax.plot(r[col], y0 + off, marker=mk, color=color, mfc=color if mk == "o" else "white", ms=5.5, ls="none",
                    alpha=0.55 if r["small group"] else 1)
    overall_rec = prim.loc[sel, "R died"]
    overall_fpr = 1 - prim.loc[sel, "R survived"]
    ax.axvline(overall_rec, color=INK, lw=1, ls=":")
    ax.axvline(overall_fpr, color=INK2, lw=1, ls=":")
    ax.set_yticks(ys, [f"{r['attribute']}: {r['group']} (n={r['n']})".replace("$", r"\$") for _, r in g.iterrows()])
    ax.grid(axis="y", visible=False)
    ax.set(xlim=(-0.02, 1.02), xlabel="rate on TEST (Wilson 95% CI)", title="(b) Selected model by race and income")
    handles = [Line2D([], [], marker="o", color=INK, ms=5.5, label="recall (died)"),
               Line2D([], [], marker="s", color=INK2, mfc="white", ms=5.5, label="false-positive rate"),
               Line2D([], [], color=INK2, ls=":", lw=1, label="overall recall / FPR"),
               Line2D([], [], color=INK2, alpha=0.55, lw=1.4, label=f"faded: n < {SMALL_GROUP}")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.tight_layout(w_pad=2.5)
    save_fig(fig, "q5_test")


if __name__ == "__main__":
    main()
