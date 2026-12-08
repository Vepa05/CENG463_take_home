"""Q3: the one-time evaluation of the frozen regression candidates on the locked Superconductivity TEST partition.

Before TEST is read the script checks that results/q3_frozen.json is intact (every candidate's sha256 and the
combined hash), that the current code still builds every candidate exactly as when it was frozen, and that the
raw data and the split file are byte-identical. It then takes results/q3_test_lock.json, bound to the sha256
of the frozen file: a re-run is allowed only with the identical frozen file (every seed is fixed, so it
reproduces the same numbers). Nothing here feeds back into model choice.

Primary result: each candidate refit on TRAIN+VAL with its frozen hyperparameters, scored once on TEST with
cluster-bootstrap intervals (composition group = resampling unit). Secondary: the TRAIN-only fits, which
must reproduce the VAL numbers of src/q3_regression.py and show what the extra VAL rows bought.

Run: python -m src.q3_final_test
Outputs: results/tables/q3_test_*, results/figures/q3_test.*, results/q3_test_summary.json,
         results/q3_test_lock.json
"""
from __future__ import annotations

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

from src import superconductivity as sc
from src.config import DATA_RAW, DATASETS, N_JOBS, RESULTS, TABLES
from src.data import sha256_of
from src.evaluation import bootstrap_regression, regression_metrics
from src.final_test import take_lock
from src.models import pipeline_fingerprint
from src.q3_regression import COLORS, FAM_COLORS, LABELS, MODELS, build, pooled_within_sd
from src.reporting import AXIS, INK, INK2, save_fig, save_table

FROZEN = RESULTS / "q3_frozen.json"
LOCK = RESULTS / "q3_test_lock.json"
T = sc.TARGET
summary: dict = {}
_T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - _T0:6.0f}s] {msg}", flush=True)


def _ci(v, lo, hi, d=2) -> str:
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def spec_hash(c: dict) -> str:
    return hashlib.sha256(json.dumps({"model": c["model"], "params": c["params"]}, sort_keys=True).encode()).hexdigest()


def verify_frozen(path=None, *, data_file=None, split_file=None) -> tuple[dict, str]:
    """Load the frozen candidates and refuse if any recorded hash no longer matches."""
    raw = (path or FROZEN).read_bytes()
    frozen = json.loads(raw)
    for c in frozen["candidates"]:
        if spec_hash(c) != c["sha256"]:
            raise RuntimeError(f"candidate {c['model']} was edited after it was frozen")
        if pipeline_fingerprint(build(c["model"], c["params"]), c["params"].keys()) != c["built"]:
            raise RuntimeError(f"the code now builds candidate {c['model']} differently from when it was frozen")
    if hashlib.sha256(json.dumps(frozen["candidates"], sort_keys=True).encode()).hexdigest() != frozen["hashes"]["candidates"]:
        raise RuntimeError("the candidate list was edited after it was frozen")
    if frozen["selected"] not in [c["model"] for c in frozen["candidates"]]:
        raise RuntimeError("the selected model is not one of the frozen candidates")
    data_file = data_file or DATA_RAW / "superconductivity" / DATASETS["superconductivity"]["filename"]
    split_file = split_file or sc.SPLIT_FILE
    if sha256_of(data_file) != frozen["hashes"]["data"]:
        raise RuntimeError("data file differs from the one the candidates were frozen on")
    if sha256_of(split_file) != frozen["hashes"]["split"]:
        raise RuntimeError("split file differs from the one the candidates were frozen on")
    if frozen["versions"]["scikit-learn"] != sklearn.__version__:
        warnings.warn(f"scikit-learn {sklearn.__version__} differs from {frozen['versions']['scikit-learn']}")
    return frozen, hashlib.sha256(raw).hexdigest()


def _fit_predict(c, fit_on, X, y, X_eval: dict):
    m = build(c["model"], c["params"]).fit(X, y)
    return c["model"], fit_on, {k: m.predict(Xe) for k, Xe in X_eval.items()}


def main() -> None:
    frozen, sha = verify_frozen()
    lock = take_lock(sha, LOCK, note="Q3 TEST partition unlocked once; re-runs only with the identical frozen file")
    log(f"q3_frozen.json verified (sha256 {sha[:12]}...), lock taken; reruns so far: {len(lock['reruns'])}")
    cands = {c["model"]: c for c in frozen["candidates"]}
    sel = frozen["selected"]
    iv = frozen["final_protocol"]["intervals"]

    tr, va = sc.get_dev()
    te = sc.get_test(i_am_final_test=True)
    X_tr, y_tr = sc.xy(tr)
    X_va, _ = sc.xy(va)
    X_te, y_te = sc.xy(te)
    full = pd.concat([tr, va], ignore_index=True)
    X_full, y_full = sc.xy(full)
    yt = y_te.to_numpy()
    summary["sizes"] = {"train+val rows": len(full), "test rows": len(te), "test groups": int(te["group"].nunique())}

    jobs = [(cands[m], "TRAIN+VAL", X_full, y_full, {"test": X_te}) for m in MODELS] + \
           [(cands[m], "TRAIN", X_tr, y_tr, {"test": X_te, "val": X_va}) for m in MODELS]
    jobs.sort(key=lambda j: j[0]["model"] != "RF")  # slowest first
    out = Parallel(n_jobs=N_JOBS)(delayed(_fit_predict)(*j) for j in jobs)
    res = {(m, f): p for m, f, p in out}
    log("all candidates refit and scored")

    # reproduction: TRAIN fits must give the VAL numbers of q3_regression.py
    val_raw = pd.read_csv(TABLES / "q3_val_metrics_raw.csv").set_index("model")
    same = {m: abs(regression_metrics(va[T], res[(m, "TRAIN")]["val"])["RMSE"] - val_raw.loc[m, "RMSE"]) < 1e-6
            for m in MODELS}
    summary["train_fits_reproduce_val"] = same
    log("TRAIN fits reproduce the VAL RMSE of q3_regression: " + ("yes" if all(same.values()) else f"NO {same}"))

    primary = {m: res[(m, "TRAIN+VAL")]["test"] for m in MODELS}
    boot = bootstrap_regression(yt, primary, te["group"], B=iv["B"], seed=iv["seed"])
    cv = {r["model"]: r for r in json.loads((RESULTS / "q3_summary.json").read_text())["val"]["rows"]}
    rows, raw = [], []
    for m in MODELS:
        met = regression_metrics(yt, primary[m])
        met_tr = regression_metrics(yt, res[(m, "TRAIN")]["test"])
        q = {k: np.percentile(boot[m][k], [2.5, 97.5]) for k in ("MAE", "RMSE", "R2")}
        rows.append({"candidate": LABELS[m] + (" (selected)" if m == sel else ""),
                     "CV RMSE (K)": cv[m]["CV RMSE"], "VAL RMSE (K)": cv[m]["RMSE"],
                     "TEST MAE (K) [95% CI]": _ci(met["MAE"], *q["MAE"]),
                     "TEST RMSE (K) [95% CI]": _ci(met["RMSE"], *q["RMSE"]),
                     "TEST R2 [95% CI]": _ci(met["R2"], *q["R2"], 3),
                     "TEST RMSE, TRAIN-only fit (K)": met_tr["RMSE"], "mean residual (K)": met["mean residual"],
                     "predictions < 0 K": int((primary[m] < 0).sum())})
        raw.append({"model": m, **met, **{f"{k} lo": q[k][0] for k in q}, **{f"{k} hi": q[k][1] for k in q},
                    "RMSE TRAIN-only fit": met_tr["RMSE"], "CV RMSE": cv[m]["CV RMSE"], "VAL RMSE": cv[m]["RMSE"]})
    save_table(pd.DataFrame(rows), "q3_test_metrics", precision=2)
    rawdf = pd.DataFrame(raw)
    rawdf.to_csv(TABLES / "q3_test_metrics_raw.csv", index=False)
    rank = lambda col: rawdf.set_index("model")[col].rank(method="min").astype(int).to_dict()  # noqa: E731
    summary["ranks"] = {"CV": rank("CV RMSE"), "VAL": rank("VAL RMSE"), "TEST": rank("RMSE")}

    paired = []
    for m in MODELS:
        if m == sel:
            continue
        d = boot[m]["RMSE"] - boot[sel]["RMSE"]
        paired.append({"comparison": f"{LABELS[m]} - {LABELS[sel]}",
                       "TEST RMSE difference (K) [95% CI]": _ci(raw[MODELS.index(m)]["RMSE"] - raw[MODELS.index(sel)]["RMSE"],
                                                                *np.percentile(d, [2.5, 97.5])),
                       "share of resamples where the selected model is not better": float((d <= 0).mean())})
    save_table(pd.DataFrame(paired), "q3_test_paired", precision=3)

    fam_rows = []
    for fam in sc.FAMILY_ORDER:
        mk = (te["family"] == fam).to_numpy()
        e = yt[mk] - primary[sel][mk]
        fam_rows.append({"family": fam, "rows": int(mk.sum()), "groups": int(te.loc[mk, "group"].nunique()),
                         "mean Tc (K)": yt[mk].mean(), "MAE (K)": np.abs(e).mean(), "RMSE (K)": np.sqrt((e ** 2).mean()),
                         "mean residual (K)": e.mean()})
    save_table(pd.DataFrame(fam_rows), "q3_test_by_family", precision=2)

    floor = pooled_within_sd(te)
    oracle = float(np.sqrt(((te[T] - te.groupby("group")[T].transform("mean")) ** 2).mean()))
    summary.update({"selected": sel, "frozen_sha256": sha, "lock": lock, "bootstrap": iv,
                    "metrics": rawdf.round(4).to_dict(orient="records"), "paired": paired,
                    "by_family": pd.DataFrame(fam_rows).round(3).to_dict(orient="records"),
                    "pooled_within_sd_test": floor, "oracle_rmse_test_composition_means": oracle})
    log(f"TEST: selected {sel} RMSE {raw[MODELS.index(sel)]['RMSE']:.2f} K; within-composition sd {floor:.2f} K")
    _figure(rawdf, sel, primary[sel], yt, te["family"].to_numpy(), floor)
    summary["runtime_s"] = round(time.time() - _T0, 1)
    (RESULTS / "q3_test_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log("done")


def _figure(raw, sel, pred, yt, fam, floor):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    order = list(raw.sort_values("CV RMSE", ascending=False)["model"])
    for i, m in enumerate(order):
        r = raw.set_index("model").loc[m]
        ax.plot([r["RMSE lo"], r["RMSE hi"]], [i, i], color=COLORS[m], lw=2.2, solid_capstyle="round")
        ax.plot(r["RMSE"], i, "o", color=COLORS[m], ms=7, mec="white", mew=1.2)
        ax.plot(r["VAL RMSE"], i + 0.22, "D", ms=5, mfc="white", mec=INK2, mew=1.2)
        ax.plot(r["CV RMSE"], i + 0.22, "|", ms=9, color=INK2, mew=1.6)
        ax.annotate(f"{r['RMSE']:.1f}", (r["RMSE hi"], i), xytext=(6, -3), textcoords="offset points", fontsize=8,
                    color=INK, va="center")
    ax.axvline(floor, color=AXIS, ls=":", lw=1.2)
    ax.set_yticks(range(len(order)), [LABELS[m] + (" *" if m == sel else "") for m in order])
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="RMSE (K)", xlim=(0, None), title="(a) TEST RMSE of the TRAIN+VAL refits, 95% CI")
    handles = [Line2D([], [], marker="o", ls="none", color=INK2, ms=6, label="TEST (cluster bootstrap CI)"),
               Line2D([], [], marker="D", ls="none", mfc="white", mec=INK2, ms=5, label="VAL (TRAIN fit)"),
               Line2D([], [], marker="|", ls="none", color=INK2, ms=9, mew=1.6, label="CV on TRAIN"),
               Line2D([], [], color=AXIS, ls=":", lw=1.2, label="within-composition sd (TEST)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)

    ax = axes[1]
    for f in sc.FAMILY_ORDER:
        mk = fam == f
        ax.scatter(yt[mk], pred[mk], s=5, alpha=0.35, color=FAM_COLORS[f], linewidths=0)
    lim = (min(yt.min(), pred.min()) - 5, max(yt.max(), pred.max()) + 5)
    ax.plot(lim, lim, color=INK, lw=1, ls="--")
    met = regression_metrics(yt, pred)
    ax.text(0.03, 0.97, f"RMSE {met['RMSE']:.2f} K\nMAE {met['MAE']:.2f} K\nR$^2$ {met['R2']:.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8, color=INK)
    ax.set(xlim=lim, ylim=lim, xlabel="actual Tc (K)", ylabel="predicted Tc (K)",
           title=f"(b) {LABELS[sel]} (selected): TEST")
    fh = [Line2D([], [], marker="o", ls="none", color=FAM_COLORS[f], ms=5, label=f) for f in sc.FAMILY_ORDER]
    ax.legend(handles=fh, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    fig.tight_layout(w_pad=2.5)
    save_fig(fig, "q3_test")


if __name__ == "__main__":
    main()
