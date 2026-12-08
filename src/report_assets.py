"""Report assets: every number and table the LaTeX report quotes, read from results/ (none typed by hand).

    python -m src.report_assets

writes
  report/generated/numbers.tex      one \\defR{key}{value} per number the report text quotes
  report/generated/tab_*.tex        compact booktabs tables built from results/tables/*.csv
  report/generated/environment.tex  hardware / software table, also saved as results/environment.json

The report uses \\R{key}; an unknown key stops the LaTeX run, so a number cannot silently go missing.
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RESULTS, ROOT, SEED, TABLES

OUT = ROOT / "report" / "generated"
DEFS: dict[str, str] = {}

# ------------------------------------------------------------------------------------------------ formatting
_TEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
        "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def minus(s: str) -> str:
    """A hyphen in front of a number becomes a typographic minus (ranges such as 30.3-130.0 are kept)."""
    return re.sub(r"(?<![\w.)\]])-(?=\d|\.\d)", r"\\textminus{}", s)


def e(s) -> str:
    """LaTeX-escape a text cell."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return "--"
    return minus("".join(_TEX.get(c, c) for c in str(s)))


def f(x, d: int = 3, *, sign: bool = False) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    s = f"{float(x):{'+' if sign else ''},.{d}f}"
    if float(s.replace(",", "")) == 0:  # no "-0.000"
        s = s.lstrip("+-")
    return minus(s)


def pct(x, d: int = 1, **kw) -> str:
    return f(100 * x, d, **kw)


def n(x) -> str:
    return f"{int(round(float(x))):,}"


def ci(v, lo, hi, d: int = 3) -> str:
    return f"{f(v, d)} [{f(lo, d)}, {f(hi, d)}]"


def slug(s) -> str:
    s = str(s).lower().replace("<", "lt").replace(">", "gt").replace("+", "plus")
    return re.sub(r"[^a-z0-9]", "", s)


def R(key: str, value) -> None:
    assert re.fullmatch(r"[a-z0-9.\-]+", key), key
    assert key not in DEFS, f"duplicate key {key}"
    DEFS[key] = value if isinstance(value, str) else str(value)


def J(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def T(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(TABLES / f"{name}.csv", **kw)


def one(df: pd.DataFrame, **match) -> pd.Series:
    m = np.ones(len(df), bool)
    for k, v in match.items():
        m &= (df[k.replace("__", " ")] == v).to_numpy()
    assert m.sum() == 1, (match, int(m.sum()))
    return df[m].iloc[0]


def pm(s: str) -> tuple[float, float]:
    """'0.780 +/- 0.013' -> (0.780, 0.013)"""
    a, b = s.split("+/-")
    return float(a), float(b)


# ------------------------------------------------------------------------------------------------ table writer
def _head(h: str, c: str) -> str:
    if "\n" not in h:
        return h
    a = "r" if c == "r" else "c" if c == "c" else "l"
    # "\\{}" so that a line starting with "[" (e.g. "[95% CI]") is not read as \\'s optional skip
    return rf"\makecell[{a}b]{{{h.replace(chr(10), r'\\{}')}}}"


def table(name: str, header: list[str], rows: list[list[str]], cols: list[str], *,
          groups: list | None = None, long: bool = False, top: list | None = None) -> None:
    """cols: l, r, c, L (wrapping X column, makes a tabularx) or P{width}. Cells are LaTeX already.
    long=True writes only the header and rows for a longtable that the report wraps itself."""
    assert all(len(r) in (1, len(cols)) for r in rows), name  # a 1-cell row is a heading across all columns
    assert len(header) == len(cols), name
    hdr = " & ".join(_head(h, c) for h, c in zip(header, cols)) + r" \\"
    if top:  # [(label, first column, last column)], 1-based: a spanning header row above the column names
        cells, rules, at = [], [], 1
        for lab, a, b in top:
            cells += [""] * (a - at) + [rf"\multicolumn{{{b - a + 1}}}{{c}}{{{lab}}}"]
            rules.append(rf"\cmidrule(lr){{{a}-{b}}}")
            at = b + 1
        cells += [""] * (len(cols) + 1 - at)
        hdr = " & ".join(cells) + r" \\" + "\n" + "".join(rules) + "\n" + hdr
    body = []
    for k, r in enumerate(rows):
        if groups is not None and k > 0 and groups[k] != groups[k - 1]:
            body.append(r"\midrule")
        if len(r) == 1:
            body.append(rf"\multicolumn{{{len(cols)}}}{{l}}{{{r[0]}}} \\")
            continue
        if groups is not None and k > 0 and groups[k] == groups[k - 1] and r[0] == rows[k - 1][0]:
            r = [""] + list(r[1:])  # a repeated group label is printed once
        if r[0].lstrip().startswith("["):  # else the previous row's \\ reads "[...]" as its optional skip
            r = ["{}" + r[0]] + list(r[1:])
        body.append(" & ".join(r) + r" \\")
    OUT.mkdir(parents=True, exist_ok=True)
    if long:
        (OUT / f"tab_{name}_head.tex").write_text(hdr + "\n", encoding="utf-8")
        (OUT / f"tab_{name}_rows.tex").write_text("\n".join(body) + "\n", encoding="utf-8")
        return
    spec = "".join(cols)
    env, opening = ("tabularx", rf"\begin{{tabularx}}{{\linewidth}}{{{spec}}}") if "L" in cols else \
        ("tabular", rf"\begin{{tabular}}{{{spec}}}")
    lines = [opening, r"\toprule", hdr, r"\midrule", *body, r"\bottomrule", rf"\end{{{env}}}"]
    (OUT / f"tab_{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------ labels
Q2M = {"Dummy": "dummy", "LR": "lr", "CategoricalNB": "cnb", "GaussianNB": "gnb", "kNN": "knn"}
Q2L = {"Dummy (majority)": "dummy", "Logistic regression": "lr", "Categorical NB": "cnb",
       "Gaussian NB (reference)": "gnb", "k-NN": "knn"}
Q3M = {"Dummy": "dummy", "OLS": "ols", "Ridge": "ridge", "Lasso": "lasso", "DT": "dt", "RF": "rf",
       "Ridge-log": "ridgelog"}
Q3L = {"Dummy (mean)": "dummy", "OLS": "ols", "Ridge": "ridge", "Lasso": "lasso", "Decision tree": "dt",
       "Random forest": "rf", "Random forest (selected)": "rf"}
TREE = {"DT": "dt", "RF": "rf", "AdaBoost": "ada", "GB": "gb", "LR": "lr", "DT3": "dt3"}
CAND = {"LR": "lr", "CategoricalNB": "cnb", "kNN": "knn", "DT": "dt", "RF": "rf", "AdaBoost": "ada", "GB": "gb"}
NAME = {"Logistic regression": "lr", "Categorical NB": "cnb", "k-NN": "knn", "Decision tree": "dt",
        "Random forest": "rf", "AdaBoost": "ada", "Gradient boosting": "gb", "Logistic regression (Q2 ref.)": "lr",
        "Logistic regression (selected)": "lr"}
LONG = {"lr": "Logistic regression", "cnb": "Categorical NB", "gnb": "Gaussian NB (reference)", "knn": "k-NN",
        "dt": "Decision tree", "rf": "Random forest", "ada": "AdaBoost", "gb": "Gradient boosting",
        "dummy": "Dummy", "dt3": "Decision tree, depth 3"}


def cat_slug(c: str) -> str:
    first = c.split(" (")[0].split()[0].lower()
    return {"stable-looking": "stable", "low-mortality": "lowmort", "high-acuity": "acuity"}.get(first, first)


def short_cat(c: str) -> str:
    return c.split(" (")[0]


# ================================================================================================ Q1
def q1() -> None:
    s = J("q1_summary")
    R("q1.rows", n(s["n_rows"]))
    R("q1.cols", s["n_cols_raw"])
    R("q1.dups", s["n_duplicates"])
    R("q1.features", s["n_features"])
    rc = s["role_counts"]
    R("q1.excl.post", rc["excluded: post-outcome"])
    R("q1.excl.model", rc["excluded: model-derived"])
    R("q1.excl.redundant", rc["excluded: redundant"])
    R("q1.excl.leaky", rc["excluded: post-outcome"] + rc["excluded: model-derived"] + rc["excluded: redundant"])
    R("q1.sensitive", rc["excluded: sensitive (audit only)"])
    R("q1.posrate", pct(s["positive_rate"]))
    R("q1.runtime", f(s["runtime_s"], 0))

    sizes = T("q1_split_sizes")
    for _, r in sizes.iterrows():
        R(f"q1.n.{r['part']}", n(r["n"]))
        R(f"q1.pos.{r['part']}", n(r["positives"]))
        R(f"q1.posrate.{r['part']}", f(r["positive %"], 2))
    R("q1.n.trainval", n(sizes["n"][sizes["part"] != "test"].sum()))

    audit = T("q1_audit")
    feats = audit[audit["role"].str.startswith("feature")]
    for t, k in feats["type"].value_counts().items():
        R(f"q1.ftype.{t}", k)
    for col in ["meanbp", "hrt", "resp", "glucose", "wblc", "urine"]:
        note = one(audit, column=col)["note"]
        R(f"q1.zeros.{col}", re.search(r"(\d+) zeros?", note).group(1))
    R("q1.alb.gt10", re.search(r"(\d+) values", one(audit, column="alb")["note"]).group(1))
    table("q1_audit", ["column", "role", "type", "unique", "missing\n\\%", "min / median / max or top levels", "note"],
          [[rf"\texttt{{{e(r['column'])}}}", e(r["role"]), e(r["type"]), n(r["unique"]), f(r["missing %"], 1),
            e(r["min / median / max or top levels"]), e(r["note"]) if isinstance(r["note"], str) else ""]
           for _, r in audit.iterrows()],
          ["P{1.8cm}", "P{2.25cm}", "P{1.45cm}", "r", "r", "P{3.0cm}", "P{4.2cm}"], long=True)

    miss = T("q1_missingness")
    for _, r in miss.iterrows():
        c = slug(r["column"])
        R(f"q1.miss.{c}", f(r["missing %"], 1))
        R(f"q1.mortmiss.{c}", f(r["mortality if missing %"], 1))
        R(f"q1.mortobs.{c}", f(r["mortality if observed %"], 1))
    mort = T("q1_mortality_by_group")
    for _, r in mort.iterrows():
        R(f"q1.mort.{slug(r['dzgroup'])}", f(r["mortality %"], 1))
        R(f"q1.mortn.{slug(r['dzgroup'])}", n(r["n"]))

    sim = T("q1_split_simulation_raw")
    R("q1.sim.seeds", n(sim["seed"].nunique()))
    R("q1.sub.n", re.search(r"subsample \(n=(\d+)\)", " ".join(sim["scenario"].unique())).group(1))
    src = (ROOT / "src" / "q1_data_leakage.py").read_text(encoding="utf-8")
    noise, k = re.search(r"n_noise, k = (\d+), (\d+)", src).groups()
    R("q1.noise.cols", n(noise))
    R("q1.noise.k", k)
    from src.support2 import NORMAL_FILL
    R("q1.normalfill.n", len(NORMAL_FILL))
    sc = {"full data (n=9,105)": "full", "subsample (n=300)": "sub", "5-fold CV on train": "cv"}
    me = {"random": "random", "stratified (y)": "strat", "stratified (y x dzgroup)": "stratdz"}
    sp = T("q1_split_comparison")
    cols = {"mean |dev| y (pp)": "mean", "95th pct |dev| y (pp)": "p95", "max |dev| y (pp)": "max",
            "mean |dev| Coma share (pp)": "comamean", "95th pct |dev| Coma share (pp)": "comap95"}
    rows = []
    for _, r in sp.iterrows():
        for c, k in cols.items():
            if not np.isnan(r[c]):
                R(f"q1.split.{sc[r['scenario']]}.{me[r['method']]}.{k}", f(r[c], 2 if r[c] >= 0.1 or r[c] == 0 else 3))
        rows.append([e(r["scenario"]), e(r["method"]).replace(" x ", r" $\times$ ")]
                    + [f(r[c], 2) for c in cols])
    table("q1_split", ["setting", "method", "mean", "95th pct", "max", "mean", "95th pct"], rows,
          ["l", "l", "r", "r", "r", "r", "r"], groups=list(sp["scenario"]))

    ld = T("q1_leakage_demo")
    rows, grp = [], []
    for _, r in ld.iterrows():
        sc_ = r["scenario"]
        if sc_.startswith("I2"):
            continue
        key = "ref" if sc_ == "reference" else sc_.split()[0].lower()
        valid = "valid" if r["procedure"].startswith("VALID") else "invalid"
        m = {"LR": "lr", "HistGB": "hgb", "kNN (k=5)": "knn", "Tree (unpruned)": "tree"}[r["model"]]
        for c, k in [("CV AUC", "cvauc"), ("VAL AUC", "valauc"), ("CV Macro-F1", "cvf1"), ("VAL Macro-F1", "valf1")]:
            R(f"q1.leak.{key}.{valid}.{m}.{k}", f(r[c]))
        R(f"q1.leak.{key}.{valid}.{m}.gapauc", f(r["optimism (CV-VAL AUC)"], sign=True))
        R(f"q1.leak.{key}.{valid}.{m}.gapf1", f(r["optimism (CV-VAL F1)"], sign=True))
        proc = r["procedure"].split(": ", 1)
        label = r"\textbf{INVALID}" if valid == "invalid" else "valid"
        rows.append([e(sc_), f"{label}: {e(proc[1])}", e(r["model"]), f(r["CV AUC"]), f(r["VAL AUC"]),
                     f(r["CV Macro-F1"]), f(r["VAL Macro-F1"]), f(r["optimism (CV-VAL F1)"], sign=True)])
        grp.append(sc_)
    table("q1_leak", ["experiment", "procedure", "model", "CV\nAUC", "VAL\nAUC", "CV\nMacro-F1", "VAL\nMacro-F1",
                      "CV $-$ VAL\nMacro-F1"], rows, ["P{2.1cm}", "L", "l", "r", "r", "r", "r", "r"], groups=grp)
    R("q1.i0.absdiff", f(abs(one(ld, scenario="reference", model="LR")["CV AUC"]
                             - one(ld, scenario="I0 global preprocessing", model="LR")["CV AUC"]), 4))

    lf = T("q1_leakage_features")
    base = {m: one(ld, scenario="reference", model=m)["VAL AUC"] for m in ["LR", "HistGB"]}
    rows = [["none (valid baseline)", "", f(base["LR"]), "", f(base["HistGB"]), ""]]
    for added, g in lf.groupby("added", sort=False):
        k = re.sub(r"[^a-z0-9]", "", added.split(",")[0].split("(")[0].replace("raw", "").replace("+", ""))
        lr, hg = one(g, model="LR"), one(g, model="HistGB")
        R(f"q1.gain.{k}.lr", f(lr["gain VAL AUC"], sign=True))
        R(f"q1.gain.{k}.hgb", f(hg["gain VAL AUC"], sign=True))
        rows.append([rf"\textbf{{INVALID}}: {e(added)}", e(lr["kind"]), f(lr["VAL AUC"]),
                     f(lr["gain VAL AUC"], sign=True), f(hg["VAL AUC"]), f(hg["gain VAL AUC"], sign=True)])
    table("q1_leakfeat", ["columns added", "kind", "LR\nVAL AUC", "LR\ngain", "HistGB\nVAL AUC", "HistGB\ngain"],
          rows, ["l", "l", "r", "r", "r", "r"])

    sa = T("q1_sensitive_ablation")
    worst_auc = worst_f1 = 0.0
    for m in ["LR", "HistGB"]:
        b = one(sa, inputs="main model (without)", model=m)
        for _, r in sa[(sa["model"] == m) & (sa["inputs"] != "main model (without)")].iterrows():
            worst_auc = max(worst_auc, abs(r["VAL AUC"] - b["VAL AUC"]))
            worst_f1 = max(worst_f1, abs(r["VAL Macro-F1"] - b["VAL Macro-F1"]))
    R("q1.sens.maxdauc", f(worst_auc))
    R("q1.sens.maxdf1", f(worst_f1))

    fm = T("q1_failure_modes")
    table("q1_failure", ["failure mode", "why the result becomes invalid", "evidence in this study", "safeguard used"],
          [[e(v) for v in r] for r in fm.itertuples(index=False)], ["P{2.4cm}", "L", "L", "L"])
    pr = T("q1_preprocessing_relevance")
    table("q1_preproc", [e(c) for c in pr.columns], [[e(v) for v in r] for r in pr.itertuples(index=False)],
          ["P{2.6cm}", "L", "L", "L", "L"])
    for _, r in T("q1_preprocessing_dims").iterrows():
        R(f"q1.dims.{slug(r['family'])}.in", r["input columns"])
        R(f"q1.dims.{slug(r['family'])}.out", r["output columns"])


# ================================================================================================ Q2
def q2() -> None:
    s = J("q2_summary")
    R("q2.runtime", f(s["runtime_s"], 0))
    bp = T("q2_best_params")
    rows = []
    for _, r in bp.iterrows():
        m = Q2L[r["model"]]
        R(f"q2.{m}.configs", n(r["configs"]))
        R(f"q2.{m}.cvf1", f(r["CV Macro-F1"]))
        R(f"q2.{m}.cvsd", f(r["sd"]))
        R(f"q2.{m}.trainf1", f(r["train Macro-F1"]))
        R(f"q2.{m}.cvauc", f(r["CV ROC-AUC"]))
        for kv in r["best configuration"].split(", "):
            k, v = kv.split("=")
            R(f"q2.{m}.p.{slug(k)}", e(v))
        rows.append([e(r["model"]), n(r["configs"]), e(r["best configuration"]),
                     f"{f(r['CV Macro-F1'])} $\\pm$ {f(r['sd'])}", f(r["train Macro-F1"]), f(r["CV ROC-AUC"]),
                     f(r["search time (s)"], 1)])
    table("q2_best", ["model", "configs", "best configuration (5-fold CV, Macro-F1)", "CV Macro-F1", "train\nMacro-F1",
                      "CV\nROC-AUC", "search\ntime (s)"], rows, ["l", "r", "L", "r", "r", "r", "r"])

    vm = T("q2_val_metrics_raw")
    rows, rows2 = [], []
    cw = T("q2_classwise_errors")
    for _, r in vm.iterrows():
        m = Q2M[r["model"]]
        for c, k in [("Accuracy", "acc"), ("Balanced acc.", "balacc"), ("Macro-F1", "f1"), ("ROC-AUC", "auc"),
                     ("PR-AUC", "prauc"), ("Brier", "brier"), ("Log-loss", "logloss"), ("R died", "rdied"),
                     ("P died", "pdied"), ("F1 died", "f1died"), ("R survived", "rsurv"), ("P survived", "psurv")]:
            R(f"q2.{m}.{k}", f(r[c]))
        R(f"q2.{m}.f1ci", ci(r["Macro-F1"], r["Macro-F1 lo"], r["Macro-F1 hi"]))
        R(f"q2.{m}.aucci", ci(r["ROC-AUC"], r["ROC-AUC lo"], r["ROC-AUC hi"]))
        lab = LONG[m] if m != "dummy" else "Dummy (majority)"
        rows.append([e(lab), f(r["Accuracy"]), f(r["Balanced acc."]), ci(r["Macro-F1"], r["Macro-F1 lo"], r["Macro-F1 hi"]),
                     ci(r["ROC-AUC"], r["ROC-AUC lo"], r["ROC-AUC hi"]), f(r["PR-AUC"]), f(r["Brier"])])
        c = one(cw, model=lab)
        R(f"q2.{m}.fn", n(c["missed deaths (FN)"]))
        R(f"q2.{m}.fp", n(c["false alarms (FP)"]))
        R(f"q2.{m}.fnr", pct(c["FN rate (died)"]))
        R(f"q2.{m}.fpr", pct(c["FP rate (survived)"]))
        rows2.append([e(lab), f(r["P survived"]), f(r["R survived"]), f(r["F1 survived"]), f(r["P died"]),
                      f(r["R died"]), f(r["F1 died"]), n(c["missed deaths (FN)"]), n(c["false alarms (FP)"])])
    table("q2_val", ["model", "Accuracy", "Balanced\naccuracy", "Macro-F1 [95\\% CI]", "ROC-AUC [95\\% CI]", "PR-AUC",
                     "Brier"], rows, ["l", "r", "r", "r", "r", "r", "r"])
    table("q2_class", ["model", "P", "R", "F1", "P", "R", "F1", "missed\ndeaths (FN)", "false\nalarms (FP)"], rows2,
          ["l", "r", "r", "r", "r", "r", "r", "r", "r"], top=[("survived", 2, 4), ("died", 5, 7)])

    nb = s["nb_variant_evidence"]
    R("q2.nb.numeric", nb["numeric_features"])
    R("q2.nb.skewed", nb["numeric_abs_skew_gt_1"])
    R("q2.nb.gnbcols", nb["gaussian_nb_input_columns"])
    R("q2.nb.gnbbinary", nb["gaussian_nb_binary_columns"])
    R("q2.nb.skew.hday", f(nb["most_skewed"]["hday"], 1))
    nv = T("q2_nb_variant")
    for _, r in nv.iterrows():
        m = "cnb" if r["variant"].startswith("Categorical") else "gnb"
        R(f"q2.nbv.{m}.extreme", f(r["% probs <0.01 or >0.99"], 1))
        R(f"q2.nbv.{m}.logloss", f(r["Log-loss"]))
    th = s["threshold"]
    R("q2.thr", f(th["threshold"], 2))
    R("q2.thr.oof", f(th["oof_macro_f1_at_t"]))
    R("q2.thr.oof05", f(th["oof_macro_f1_at_0.5"]))
    R("q2.final.cvf1", f(s["finalized"]["cv_macro_f1"]))

    im = T("q2_imbalance")
    iv = {"none (tuned, no rebalancing)": "none", "class weights": "cw", "random oversampling (in-fold)": "over",
          "random undersampling (in-fold)": "under", "threshold moving (OOF-chosen)": "thr",
          "uniform class prior (fit_prior=False)": "prior"}
    rows = []
    for _, r in im.iterrows():
        m, k = Q2L[r["model"]], iv[r["intervention"]]
        for c, kk in [("CV Macro-F1", "cvf1"), ("VAL Macro-F1", "valf1"), ("Recall died", "rdied"),
                      ("Recall survived", "rsurv"), ("VAL Accuracy", "acc"), ("Precision died", "pdied")]:
            R(f"q2.imb.{m}.{k}.{kk}", f(r[c]))
        R(f"q2.imb.{m}.{k}.thr", f(r["threshold"], 2))
        R(f"q2.imb.{m}.{k}.flagged", f(r["% predicted died"], 1))
        rows.append([e(r["model"]), e(r["intervention"]), f"{f(r['CV Macro-F1'])} $\\pm$ {f(r['CV sd'])}",
                     f(r["threshold"], 2), f(r["VAL Accuracy"]), f(r["VAL Macro-F1"]), f(r["Recall died"]),
                     f(r["Recall survived"]), f(r["% predicted died"], 1)])
    table("q2_imb", ["model", "intervention (inside the CV folds)", "CV Macro-F1", "thresh-\nold", "VAL\naccuracy",
                     "VAL\nMacro-F1", "recall\ndied", "recall\nsurvived", "\\% flagged\nas died"], rows,
          ["l", "l", "r", "r", "r", "r", "r", "r", "r"], groups=list(im["model"]))

    ea = s["error_analysis"]
    R("q2.err.n", n(ea["n_errors"]))
    R("q2.err.fn", n(ea["n_FN"]))
    R("q2.err.fp", n(ea["n_FP"]))
    R("q2.err.rate", f(ea["overall"]["error %"], 1))
    R("q2.err.fnr", f(ea["overall"]["FNR"], 1))
    R("q2.err.fpr", f(ea["overall"]["FPR"], 1))
    R("q2.err.thr", f(ea["threshold"], 2))
    R("q2.aps.surv", f(ea["aps_median_train_survivors"], 0))
    R("q2.aps.died", f(ea["aps_median_train_deaths"], 0))

    ec = T("q2_error_categories")
    rows = []
    for _, r in ec.iterrows():
        k = f"q2.cat.{r['error'].lower()}.{cat_slug(r['category'])}"
        R(f"{k}.n", n(r["n"]))
        R(f"{k}.share", f(r["share of this error type, %"], 1))
        R(f"{k}.p", f(r["median P(died)"], 2))
        R(f"{k}.dnr", f(r["[diag.] DNR after entry, %"], 1))
        R(f"{k}.stay", f(r["[diag.] median stay (days)"], 0))
        rows.append([e(r["error"]), e(r["category"]), n(r["n"]), f(r["share of this error type, %"], 1),
                     f(r["median P(died)"], 2), f(r["[diag.] DNR after entry, %"], 0),
                     f(r["[diag.] median stay (days)"], 0), e(r["proposed fix"])])
    table("q2_errcat", ["", "category (rules use model inputs only)", "n", "\\% of\ntype", "median\nP(died)",
                        "[diag.]\nDNR\nlater \\%", "[diag.]\nstay\n(days)", "proposed improvement"], rows,
          ["l", "P{3.6cm}", "r", "r", "r", "r", "r", "L"], groups=list(ec["error"]))

    pf = T("q2_error_profiles")
    pc = {"died, predicted died (TP)": "tp", "died, missed (FN)": "fn", "survived, correct (TN)": "tn",
          "survived, false alarm (FP)": "fp"}
    fmt = {"n patients": (0, "n"), "mean P(died)": (3, "p"), "age, mean": (1, "age"),
           "APS (acute physiology), median": (0, "aps"), "coma score > 0, %": (1, "coma"),
           "metastatic cancer, %": (1, "meta"), "physician 2-month survival estimate, median": (2, "prg2m"),
           "DNR at study entry, %": (1, "dnrentry"), "labs/vitals missing, mean count": (1, "missing"),
           "[diagnostic] DNR placed after entry, %": (1, "dnrlater"),
           "[diagnostic] length of stay, median days": (0, "stay")}
    rows = []
    for _, r in pf.iterrows():
        d, k = fmt[r["characteristic"]]
        for c, kk in pc.items():
            R(f"q2.prof.{kk}.{k}", f(r[c], d))
        rows.append([e(r["characteristic"])] + [f(r[c], d) for c in pc])
    table("q2_profiles", ["characteristic (VAL)", "died,\npredicted died", "died,\nmissed (FN)",
                          "survived,\ncorrect", "survived, false\nalarm (FP)"], rows, ["l", "r", "r", "r", "r"])

    mc = T("q2_misclassified")
    rows = []
    for _, r in mc.iterrows():
        rows.append([str(int(r["id"])), e(r["error"]), f(r["P(died)"], 3), f(r["age"], 0), e(r["disease group"]),
                     e(r["cancer"]), f(r["APS"], 0), f(r["coma"], 0), f(r["prg2m"], 2), n(r["missing labs"]),
                     e(short_cat(r["category"])), e(r["[diag.] DNR"]), n(r["[diag.] stay"])])
    table("q2_miscl", ["id", "", "P(died)", "age", "disease group", "cancer", "APS", "coma", "prg2m",
                       "labs\nmissing", "category", "[diag.]\nDNR", "[diag.]\nstay"], rows,
          ["r", "l", "r", "r", "l", "l", "r", "r", "r", "r", "l", "l", "r"], groups=list(mc["error"]))

    sg = T("q2_error_by_subgroup")
    at = {"disease group": "dz", "age band": "age", "cancer": "ca", "DNR at entry": "dnr",
          "missing labs/vitals": "miss", "race (audit only)": "race", "income (audit only)": "income"}
    for _, r in sg.iterrows():
        k = f"q2.sub.{at[r['attribute']]}.{slug(r['group'])}"
        R(f"{k}.n", n(r["n"]))
        R(f"{k}.fnr", f(r["missed deaths % (FNR)"], 1))
        R(f"{k}.fpr", f(r["false alarms % (FPR)"], 1))
        R(f"{k}.acc", f(r["accuracy %"], 1))
        R(f"{k}.mort", f(r["mortality %"], 1))


# ================================================================================================ Q3
def q3() -> None:
    s = J("q3_summary")
    a = s["audit"]
    R("q3.runtime", f(s["runtime_s"], 0))
    R("q3.rows", a["rows (measurements)"])
    R("q3.features", a["features (numeric, computed from the formula)"])
    R("q3.formulas", a["distinct formula strings"])
    R("q3.groups", a["composition groups (distinct feature vectors)"])
    R("q3.merged", a["groups that merge several formula strings"])
    R("q3.shared", a["rows whose feature vector occurs more than once"])
    R("q3.dupes", a["exact duplicate rows (features and Tc)"])
    lg = re.match(r"(\S+): (\d+) rows, ([\d.]+)-([\d.]+)", a["largest group: rows, Tc range (K)"])
    R("q3.largest", lg.group(1))
    R("q3.largest.n", lg.group(2))
    R("q3.largest.lo", lg.group(3))
    R("q3.largest.hi", lg.group(4))
    tc = [v.strip() for v in a["Tc min / median / mean / max (K)"].split("/")]
    for k, v in zip(["min", "median", "mean", "max"], tc):
        R(f"q3.tc.{k}", v)
    sd, sk = [v.strip() for v in a["Tc sd (K) / skewness"].split("/")]
    R("q3.tc.sd", sd)
    R("q3.tc.skew", sk)
    R("q3.tc.below1", a["rows with Tc < 1 K"])
    R("q3.tc.nonpos", a["rows with Tc <= 0 K (impossible)"])
    R("q3.skewedfeatures", a["features with |skewness| > 1"])
    R("q3.floor.train", f(s["noise_floor_train_K"], 2))
    R("q3.floor.val", f(s["val"]["pooled_within_sd_val"], 2))
    R("q3.oracle.val", f(s["val"]["oracle_rmse_val_composition_means"], 2))
    t = J("q3_test_summary")
    R("q3.floor.test", f(t["pooled_within_sd_test"], 2))
    R("q3.oracle.test", f(t["oracle_rmse_test_composition_means"], 2))
    table("q3_audit", ["scope", "item", "value"], [[e(r["scope"]), e(r["item"]), e(r["value"])]
                                                     for _, r in T("q3_audit").iterrows()],
          ["l", "L", "l"], groups=list(T("q3_audit")["scope"]))

    sp = T("q3_split")
    rows = []
    for _, r in sp.iterrows():
        p = r["partition"].lower()
        R(f"q3.n.{p}", n(r["rows"]))
        R(f"q3.g.{p}", n(r["composition groups"]))
        R(f"q3.cuprate.{p}", f(r["% cuprate (Cu-O)"], 1))
        rows.append([e(r["partition"]), n(r["rows"]), pct(r["share of rows"], 1), n(r["composition groups"]),
                     f(r["% cuprate (Cu-O)"], 1)] + [f(r[c], 1) if not np.isnan(r[c]) else "not inspected"
                                                       for c in ["Tc mean (K)", "Tc median (K)", "Tc sd (K)"]])
    table("q3_split", ["partition", "rows", "\\% of\nrows", "composition\ngroups", "\\% cuprate\n(Cu--O)",
                       "Tc mean\n(K)", "Tc median\n(K)", "Tc sd\n(K)"], rows, ["l", "r", "r", "r", "r", "r", "r", "r"])
    R("q3.n.trainval", n(t["sizes"]["train+val rows"]))

    c = s["corr"]
    R("q3.corr.09", c["pairs_gt_0.9"])
    R("q3.corr.099", c["pairs_gt_0.99"])
    R("q3.corr.08", c["pairs_gt_0.8"])
    R("q3.cond", f(c["condition_number_standardised_train"], 0))
    hc = T("q3_high_corr")
    R("q3.topcorr.a", e(hc.iloc[0]["feature A"]))
    R("q3.topcorr.b", e(hc.iloc[0]["feature B"]))
    R("q3.topcorr.r", f(hc.iloc[0]["r"]))
    o = s["outliers"]
    R("q3.out.rows", n(o["rows_with_any_feature_robust_z_gt_5"]))
    R("q3.out.fence", f(o["tc_upper_fence_K"], 1))
    R("q3.out.above", o["rows_above_fence"])
    susp = T("q3_suspicious")
    R("q3.susp.n", len(susp))

    op = s["split_optimism"]
    R("q3.opt.share", pct(op["heldout_rows_with_composition_in_training_folds_random_kfold"]))
    rows = []
    for r in op["table"]:
        m = {"OLS": "ols", "Decision tree (unpruned)": "dt", "Random forest": "rf"}[r["model"]]
        R(f"q3.opt.{m}.random", f(r["RMSE, random KFold (K)"], 2))
        R(f"q3.opt.{m}.group", f(r["RMSE, GroupKFold (K)"], 2))
        R(f"q3.opt.{m}.pct", f(r["RMSE understated by (%)"], 1))
        rows.append([e(r["model"]), f(r["RMSE, random KFold (K)"], 2), f(r["RMSE, GroupKFold (K)"], 2),
                     f(r["R2, random"]), f(r["R2, group"]), f(r["RMSE understated by (%)"], 1)])
    table("q3_optimism", ["model (5-fold CV on TRAIN)", "RMSE (K)\nrandom KFold", "RMSE (K)\nGroupKFold",
                          "$R^2$\nrandom", "$R^2$\ngroup", "RMSE under-\nstated by \\%"], rows,
          ["l", "r", "r", "r", "r", "r"])

    tu = T("q3_tuning")
    rows = []
    for _, r in tu.iterrows():
        m = Q3L[r["model"]]
        R(f"q3.cv.{m}.rmse", f(r["CV RMSE (K)"], 2))
        R(f"q3.cv.{m}.sd", f(r["CV sd"], 2))
        R(f"q3.cv.{m}.mae", f(r["CV MAE (K)"], 2))
        R(f"q3.cv.{m}.r2", f(r["CV R2"]))
        R(f"q3.cv.{m}.train", f(r["train RMSE (K)"], 2))
        R(f"q3.cv.{m}.configs", n(r["configs"]))
        best = r["best"] if r["best"] != "-" else "--"
        rows.append([e(r["model"]), n(r["configs"]), e(best), f"{f(r['CV RMSE (K)'], 2)} $\\pm$ {f(r['CV sd'], 2)}",
                     f(r["CV MAE (K)"], 2), f(r["CV R2"]), f(r["train RMSE (K)"], 2),
                     e(r["at grid edge"]) if r["at grid edge"] != "-" else ""])
    table("q3_tuning", ["model", "configs", "best (GroupKFold CV)", "CV RMSE\n(K)", "CV MAE\n(K)", "CV $R^2$",
                        "train\nRMSE (K)", "best value at a grid edge?"], rows,
          ["l", "r", "P{2.95cm}", "r", "r", "r", "r", "L"])
    gap = abs(tu["CV RMSE (K)"][tu["model"].isin(["Ridge", "Lasso"])] - one(tu, model="OLS")["CV RMSE (K)"]).max()
    R("q3.linear.gap", f(max(gap, 0.001), 3))
    lc = s["lasso_convergence"]
    R("q3.lasso.fits", lc["fits"])
    R("q3.lasso.maxiter", n(lc["max_iter"]))
    R("q3.lasso.reached", lc["fits_reaching_max_iter"])
    R("q3.lasso.most", n(lc["most_iterations_used"]))

    vr = T("q3_val_metrics_raw")
    rows = []
    for _, r in vr.iterrows():
        m = Q3M[r["model"]]
        for c, k in [("MAE", "mae"), ("RMSE", "rmse"), ("mean residual", "meanres"), ("max |error|", "maxerr"),
                     ("train RMSE", "train"), ("inference ms per 1000", "inf"), ("refit s", "fit")]:
            R(f"q3.val.{m}.{k}", f(r[c], 2))
        R(f"q3.val.{m}.r2", f(r["R2"]))
        R(f"q3.val.{m}.neg", n(r["negative predictions"]))
        R(f"q3.val.{m}.rmseci", ci(r["RMSE"], r["RMSE lo"], r["RMSE hi"], 2))
        R(f"q3.val.{m}.maeci", ci(r["MAE"], r["MAE lo"], r["MAE hi"], 2))
        R(f"q3.val.{m}.r2ci", ci(r["R2"], r["R2 lo"], r["R2 hi"], 3))
        lab = {"dummy": "Dummy (mean)", "ols": "OLS", "ridge": "Ridge", "lasso": "Lasso", "dt": "Decision tree",
               "rf": "Random forest", "ridgelog": "Ridge on log(1+Tc) (diagnostic)"}[m]
        rows.append([e(lab), f(r["CV RMSE"], 2), f(r["train RMSE"], 2), ci(r["MAE"], r["MAE lo"], r["MAE hi"], 2),
                     ci(r["RMSE"], r["RMSE lo"], r["RMSE hi"], 2), ci(r["R2"], r["R2 lo"], r["R2 hi"], 3),
                     f(r["mean residual"], 2), n(r["negative predictions"])])
    table("q3_val", ["model", "CV RMSE\n(K)", "train\nRMSE (K)", "VAL MAE (K)\n[95\\% CI]", "VAL RMSE (K)\n[95\\% CI]",
                     "VAL $R^2$\n[95\\% CI]", "mean\nresidual (K)", "predictions\n$<0$ K"], rows,
          ["l", "r", "r", "r", "r", "r", "r", "r"])
    for _, r in T("q3_val_paired").iterrows():
        m = Q3L[r["comparison"].split(" - ")[0]]
        R(f"q3.valpair.{m}", minus(r["RMSE difference (K) [95% CI]"]))
    R("q3.ridgelog.alpha", f(s["val"]["ridge_log_alpha"], 2))

    cx = s["complexity"]
    dep = pd.DataFrame(cx["depth"])
    R("q3.depth.best", cx["best_cv_depth"])
    R("q3.depth.full", cx["fully_grown_depth"])
    b = one(dep, depth=cx["best_cv_depth"])
    R("q3.depth.best.cv", f(b["CV RMSE"], 2))
    R("q3.depth.best.train", f(b["train RMSE"], 2))
    R("q3.depth.best.val", f(b["VAL RMSE"], 2))
    last = dep.iloc[-1]
    R("q3.depth.max", int(last["depth"]))
    R("q3.depth.max.train", f(last["train RMSE"], 2))
    R("q3.depth.max.cv", f(last["CV RMSE"], 2))
    R("q3.depth.1.cv", f(dep.iloc[0]["CV RMSE"], 2))
    R("q3.depth.1.train", f(dep.iloc[0]["train RMSE"], 2))
    bv = T("q3_bias_variance")
    rows = []
    for _, r in bv.iterrows():
        k = "rf" if r["model"].startswith("random") else "d" + r["model"].split()[-1]
        R(f"q3.bv.{k}.mse", f(r["MSE (K^2)"], 0))
        R(f"q3.bv.{k}.bias", f(r["bias^2 + noise (K^2)"], 0))
        R(f"q3.bv.{k}.var", f(r["variance (K^2)"], 1 if r["variance (K^2)"] < 10 else 0))
        rows.append([e(r["model"]), f(r["MSE (K^2)"], 1), f(r["bias^2 + noise (K^2)"], 1), f(r["variance (K^2)"], 1),
                     n(r["training sets"])])
    table("q3_bv", ["model", "expected MSE\n(K$^2$)", "bias$^2$ + noise\n(K$^2$)", "variance\n(K$^2$)",
                    "training\nsets"], rows, ["l", "r", "r", "r", "r"])
    mse_t = bv[bv["model"].str.startswith("tree")]
    R("q3.bv.bestdepth", mse_t.loc[mse_t["MSE (K^2)"].idxmin(), "model"].split()[-1])
    R("q3.floor.train.sq", f(s["noise_floor_train_K"] ** 2, 0))
    po = T("q3_polynomial")
    rows = []
    for _, r in po.iterrows():
        k = f"q3.poly.k{int(r['top-k features'])}.d{int(r['degree'])}"
        R(f"{k}.cv", f(r["CV RMSE"], 2))
        R(f"{k}.sd", f(r["CV sd"], 2))
        R(f"{k}.train", f(r["train RMSE"], 2))
        R(f"{k}.terms", n(r["terms"]))
        R(f"{k}.worst", f(r["worst fold CV RMSE"], 2))
        rows.append([str(int(r["top-k features"])), str(int(r["degree"])), n(r["terms"]), f(r["train RMSE"], 2),
                     f"{f(r['CV RMSE'], 2)} $\\pm$ {f(r['CV sd'], 2)}", f(r["worst fold CV RMSE"], 2)])
    table("q3_poly", ["top-$k$\nfeatures", "degree", "terms", "train\nRMSE (K)", "CV RMSE (K)", "worst fold\nRMSE (K)"],
          rows, ["r", "r", "r", "r", "r", "r"], groups=list(po["top-k features"]))
    nf = pd.DataFrame(cx["n_features"])
    R("q3.nf.first.cv", f(nf.iloc[0]["CV RMSE"], 2))
    R("q3.nf.last.cv", f(nf.iloc[-1]["CV RMSE"], 2))
    R("q3.nf.maxgap", f((nf["CV RMSE"] - nf["train RMSE"]).max(), 2))
    lcv = pd.DataFrame(cx["learning_curves"])
    for m, g in lcv.groupby("model"):
        g = g.sort_values("train size")
        mm = slug(m)
        R(f"q3.lc.{mm}.first.n", n(g.iloc[0]["train size"]))
        R(f"q3.lc.{mm}.last.n", n(g.iloc[-1]["train size"]))
        for pos, nm in [(0, "first"), (-1, "last")]:
            R(f"q3.lc.{mm}.{nm}.cv", f(g.iloc[pos]["CV RMSE"], 2))
            R(f"q3.lc.{mm}.{nm}.train", f(g.iloc[pos]["train RMSE"], 2))
        R(f"q3.lc.{mm}.gain.last", f(g.iloc[-2]["CV RMSE"] - g.iloc[-1]["CV RMSE"], 2))

    rg = s["regularization"]
    R("q3.alpha.ridge", f(rg["ridge_alpha"], 3))
    R("q3.alpha.ridge1se", f(rg["ridge_alpha_1se"], 1))
    R("q3.alpha.lasso", f(rg["lasso_alpha"], 4))
    R("q3.alpha.lasso1se", f(rg["lasso_alpha_1se"], 4))
    R("q3.stability.b", rg["stability_B"])
    lv = T("q3_linear_variants")
    vk = {"OLS": "ols", "Ridge (": "ridge", "Ridge 1-SE": "ridge1se", "Lasso (": "lasso", "Lasso 1-SE": "lasso1se"}
    rows = []
    ols_cv = one(lv, model="OLS")["CV RMSE (K)"]
    for _, r in lv.iterrows():
        k = next(v for p, v in vk.items() if r["model"].startswith(p))
        R(f"q3.var.{k}.cv", f(r["CV RMSE (K)"], 2))
        R(f"q3.var.{k}.cost", f(r["CV RMSE (K)"] - ols_cv, 2))
        R(f"q3.var.{k}.nz", n(r["non-zero coefficients"]))
        R(f"q3.var.{k}.norm", f(r["||coef|| / ||coef OLS||"], 2))
        R(f"q3.var.{k}.dist", f(r["||coef - coef OLS|| / ||coef OLS||"], 3))
        R(f"q3.var.{k}.maxcoef", f(r["largest |coef| (K per sd)"], 1))
        rows.append([e(r["model"]), f"{f(r['CV RMSE (K)'], 3)} $\\pm$ {f(r['CV sd'], 2)}", n(r["non-zero coefficients"]),
                     f(r["||coef|| / ||coef OLS||"], 3), f(r["||coef - coef OLS|| / ||coef OLS||"], 3),
                     f(r["largest |coef| (K per sd)"], 1)])
    table("q3_linear", ["model (fit on TRAIN)", "CV RMSE (K)", "non-zero\ncoefficients",
                        "$\\lVert\\beta\\rVert / \\lVert\\beta_{\\mathrm{OLS}}\\rVert$",
                        "$\\lVert\\beta-\\beta_{\\mathrm{OLS}}\\rVert / \\lVert\\beta_{\\mathrm{OLS}}\\rVert$",
                        "largest $|\\beta|$\n(K per sd)"], rows, ["l", "r", "r", "r", "r", "r"])
    st = T("q3_coef_stability")
    rows = []
    for _, r in st.iterrows():
        k = next(v for p, v in vk.items() if r["method"].startswith(p))
        R(f"q3.stab.{k}.median", f(r["median coefficient sd"], 2))
        R(f"q3.stab.{k}.max", f(r["max coefficient sd"], 1))
        R(f"q3.stab.{k}.flip", n(r["features changing sign in >10% of bootstraps"]))
        R(f"q3.stab.{k}.nz", f(r["non-zero coefficients (mean)"], 1))
        rows.append([e(r["method"]), f(r["median coefficient sd"], 2), f(r["max coefficient sd"], 1),
                     f(r["mean |coef|"], 1), n(r["features changing sign in >10% of bootstraps"]),
                     f(r["non-zero coefficients (mean)"], 1)])
    table("q3_stab", ["model", "median\ncoef. sd", "max\ncoef. sd", "mean\n$|\\beta|$", "features flipping\nsign in $>$10\\%",
                      "non-zero\ncoef. (mean)"], rows, ["l", "r", "r", "r", "r", "r"])
    pa = T("q3_coef_stability_pairs")
    pk = {"entropy_fie / entropy_atomic_radius": "entropy", "wtd_mean_Valence / wtd_gmean_Valence": "valence",
          "entropy_fie / entropy_Valence": "fievalence", "wtd_mean_fie / wtd_gmean_fie": "wtdfie"}
    rows, grp = [], []
    for _, r in pa.iterrows():
        p = pk[r["pair"]]
        k = next(v for q, v in vk.items() if r["method"].startswith(q))
        if f"q3.pair.{p}.r" not in DEFS:
            R(f"q3.pair.{p}.r", f(r["r"]))
        R(f"q3.pair.{p}.{k}.a", minus(r["coef A mean (sd)"]))
        R(f"q3.pair.{p}.{k}.b", minus(r["coef B mean (sd)"]))
        R(f"q3.pair.{p}.{k}.sum", minus(r["A + B mean (sd)"]))
        R(f"q3.pair.{p}.{k}.corr", f(r["corr(A, B) over bootstraps"], 2))
        for c, kk in [("% both kept", "both"), ("% only A", "onlya"), ("% only B", "onlyb"), ("% neither", "neither")]:
            if not np.isnan(r[c]):
                R(f"q3.pair.{p}.{k}.{kk}", f(r[c], 1))
        if p in ("entropy", "valence"):
            keep = "" if np.isnan(r["% both kept"]) else \
                f"{f(r['% both kept'], 1)} / {f(r['% only A'], 1)} / {f(r['% only B'], 1)} / {f(r['% neither'], 1)}"
            if not grp or grp[-1] != p:  # a heading row naming the pair
                a_, b_ = r["pair"].split(" / ")
                rows.append([rf"\textit{{A = \texttt{{{e(a_)}}}, B = \texttt{{{e(b_)}}}, "
                             rf"correlation on TRAIN $r = {f(r['r'])}$}}"])
                grp.append(p)
            rows.append([e(r["method"]), minus(r["coef A mean (sd)"]), minus(r["coef B mean (sd)"]),
                         minus(r["A + B mean (sd)"]), f(r["corr(A, B) over bootstraps"], 2), keep])
            grp.append(p)
    R("q3.pair.entropy.names", r"\texttt{entropy\_fie} / \texttt{entropy\_atomic\_radius}")
    R("q3.pair.valence.names", r"\texttt{wtd\_mean\_Valence} / \texttt{wtd\_gmean\_Valence}")
    table("q3_pairs", ["model", "coef.\\ A\nmean (sd)", "coef.\\ B\nmean (sd)", "A + B\nmean (sd)",
                       "corr(A, B)\nover refits", "\\% kept: both / only A /\nonly B / neither"], rows,
          ["l", "r", "r", "r", "r", "r"], groups=grp)
    R("q3.olsnorm", f(rg["ols_coef_norm"], 1))

    tr = T("q3_top_residuals")
    rows = []
    for k, (_, r) in enumerate(tr.iterrows(), 1):
        R(f"q3.top.{k}.material", e(r["material"]))
        R(f"q3.top.{k}.tc", f(r["Tc (K)"], 2 if r["Tc (K)"] < 1 else 1))
        R(f"q3.top.{k}.rf", f(r["Random forest (K)"], 1))
        R(f"q3.top.{k}.res", f(r["residual (K)"], 1, sign=True))
        R(f"q3.top.{k}.ridge", f(r["Ridge (K)"], 1))
        R(f"q3.top.{k}.nval", n(r["VAL rows of this composition"]))
        R(f"q3.top.{k}.range", e(r["their Tc range (K)"]).replace("-", "--"))
        R(f"q3.top.{k}.nearest", e(r["nearest TRAIN composition"]))
        R(f"q3.top.{k}.nearesttc", f(r["its mean Tc (K)"], 1))
        R(f"q3.top.{k}.dist", f(r["distance (sd units)"], 2))
        rows.append([e(r["material"]), e(r["family"]), f(r["Tc (K)"], 2 if r["Tc (K)"] < 1 else 1),
                     f(r["Random forest (K)"], 1), f(r["residual (K)"], 1, sign=True), f(r["Ridge (K)"], 1),
                     f"{n(r['VAL rows of this composition'])} ({e(r['their Tc range (K)']).replace('-', '--')})",
                     e(r["nearest TRAIN composition"]), f(r["its mean Tc (K)"], 1), f(r["distance (sd units)"], 2)])
    table("q3_top", ["material (VAL)", "family", "Tc\n(K)", "RF\n(K)", "residual\n(K)", "Ridge\n(K)",
                     "VAL rows\n(Tc range)", "nearest TRAIN\ncomposition", "its Tc\n(K)", "distance\n(sd)"], rows,
          ["l", "l", "r", "r", "r", "r", "r", "l", "r", "r"])
    bf = T("q3_residuals_by_family")
    rows = []
    for fam, g in bf.groupby("family", sort=False):
        rf_, ri = one(g, model="Random forest"), one(g, model="Ridge")
        fk = slug(fam.split(" (")[0])
        for m, rr in [("rf", rf_), ("ridge", ri)]:
            R(f"q3.fam.{fk}.{m}.rmse", f(rr["RMSE (K)"], 1))
            R(f"q3.fam.{fk}.{m}.mae", f(rr["MAE (K)"], 1))
            R(f"q3.fam.{fk}.{m}.meanres", f(rr["mean residual (K)"], 1, sign=True))
        R(f"q3.fam.{fk}.rows", n(rf_["rows"]))
        rows.append([e(fam), n(rf_["rows"]), f(rf_["mean Tc (K)"], 1), f(rf_["MAE (K)"], 1), f(rf_["RMSE (K)"], 1),
                     f(rf_["mean residual (K)"], 1, sign=True), f(ri["MAE (K)"], 1), f(ri["RMSE (K)"], 1),
                     f(ri["mean residual (K)"], 1, sign=True)])
    table("q3_family", ["family (VAL)", "rows", "mean Tc\n(K)", "RF\nMAE", "RF\nRMSE", "RF mean\nresidual",
                        "Ridge\nMAE", "Ridge\nRMSE", "Ridge mean\nresidual"], rows,
          ["l", "r", "r", "r", "r", "r", "r", "r", "r"])
    bt = T("q3_residuals_by_tc")
    bands = list(dict.fromkeys(bt["true Tc band (K)"]))
    mk = {"Random forest": "rf", "Ridge": "ridge", "Ridge, log(1+Tc) target (diagnostic)": "ridgelog"}
    rows = []
    for band in bands:
        g = bt[bt["true Tc band (K)"] == band]
        bk = "b" + re.match(r"\[(\d+)", band).group(1)
        row = [e(band), n(g.iloc[0]["rows"])]
        for lab, m in mk.items():
            rr = one(g, model=lab)
            R(f"q3.tc.{bk}.{m}.meanres", f(rr["mean residual (K)"], 1, sign=True))
            R(f"q3.tc.{bk}.{m}.rmse", f(rr["RMSE (K)"], 1))
            row += [f(rr["mean residual (K)"], 1, sign=True), f(rr["RMSE (K)"], 1)]
        rows.append(row)
    table("q3_tcband", ["true Tc (K)", "rows", "RF mean\nresidual", "RF\nRMSE", "Ridge mean\nresidual", "Ridge\nRMSE",
                        "log-Ridge\nmean res.", "log-Ridge\nRMSE"], rows, ["l", "r", "r", "r", "r", "r", "r", "r"])

    # TEST
    R("q3.test.rows", n(t["sizes"]["test rows"]))
    R("q3.test.groups", n(t["sizes"]["test groups"]))
    R("q3.test.lock", t["lock"]["first_run"].replace("T", " "))
    R("q3.test.sha", t["frozen_sha256"][:12])
    R("q3.test.runtime", f(t["runtime_s"], 0))
    R("q3.test.b", n(t["bootstrap"]["B"]))
    R("q3.test.reproduced", "all" if all(str(v) == "True" for v in t["train_fits_reproduce_val"].values()) else "NOT all")
    tm = T("q3_test_metrics_raw")
    rows = []
    for _, r in tm.iterrows():
        m = Q3M[r["model"]]
        R(f"q3.test.{m}.mae", f(r["MAE"], 2))
        R(f"q3.test.{m}.rmse", f(r["RMSE"], 2))
        R(f"q3.test.{m}.r2", f(r["R2"]))
        R(f"q3.test.{m}.rmseci", ci(r["RMSE"], r["RMSE lo"], r["RMSE hi"], 2))
        R(f"q3.test.{m}.maeci", ci(r["MAE"], r["MAE lo"], r["MAE hi"], 2))
        R(f"q3.test.{m}.r2ci", ci(r["R2"], r["R2 lo"], r["R2 hi"], 3))
        R(f"q3.test.{m}.trainonly", f(r["RMSE TRAIN-only fit"], 2))
        R(f"q3.test.{m}.meanres", f(r["mean residual"], 2))
    tmf = T("q3_test_metrics")
    for _, r in tmf.iterrows():
        m = Q3L[r["candidate"]]
        R(f"q3.test.{m}.neg", n(r["predictions < 0 K"]))
        lab = r["candidate"]
        rows.append([e(lab), f(r["CV RMSE (K)"], 2), f(r["VAL RMSE (K)"], 2), minus(r["TEST MAE (K) [95% CI]"]),
                     minus(r["TEST RMSE (K) [95% CI]"]), minus(r["TEST R2 [95% CI]"]),
                     f(r["TEST RMSE, TRAIN-only fit (K)"], 2), n(r["predictions < 0 K"])])
    table("q3_test", ["candidate (refit on\nTRAIN+VAL)", "CV RMSE\n(K)", "VAL RMSE\n(K)", "TEST MAE (K)\n[95\\% CI]",
                      "TEST RMSE (K)\n[95\\% CI]", "TEST $R^2$\n[95\\% CI]", "TEST RMSE,\nTRAIN-only fit",
                      "predictions\n$<0$ K"], rows, ["l", "r", "r", "r", "r", "r", "r", "r"])
    for _, r in T("q3_test_paired").iterrows():
        m = Q3L[r["comparison"].split(" - ")[0]]
        R(f"q3.testpair.{m}", minus(r["TEST RMSE difference (K) [95% CI]"]))
    rows = []
    for _, r in T("q3_test_by_family").iterrows():
        fk = slug(r["family"].split(" (")[0])
        R(f"q3.testfam.{fk}.rmse", f(r["RMSE (K)"], 1))
        R(f"q3.testfam.{fk}.rows", n(r["rows"]))
        rows.append([e(r["family"]), n(r["rows"]), n(r["groups"]), f(r["mean Tc (K)"], 1), f(r["MAE (K)"], 1),
                     f(r["RMSE (K)"], 1), f(r["mean residual (K)"], 1, sign=True)])
    table("q3_testfam", ["family (TEST)", "rows", "groups", "mean Tc (K)", "MAE (K)", "RMSE (K)", "mean residual (K)"],
          rows, ["l", "r", "r", "r", "r", "r", "r"])
    R("q3.test.rf.gain", f(float(one(tm, model="RF")["RMSE TRAIN-only fit"]) - float(one(tm, model="RF")["RMSE"]), 2))


# ================================================================================================ Q4
def q4() -> None:
    s = J("q4_summary")
    R("q4.runtime", f(s["runtime_s"] / 60, 1))
    bp = T("q4_best_params")
    rows = []
    for _, r in bp.iterrows():
        m = NAME[r["model"]]
        R(f"q4.grid.{m}.configs", n(r["configs"]))
        R(f"q4.grid.{m}.cvf1", f(r["CV Macro-F1"]))
        R(f"q4.grid.{m}.trainf1", f(r["train Macro-F1"]))
        R(f"q4.grid.{m}.time", f(r["search time (s)"], 0))
        rows.append([e(r["model"]), n(r["configs"]), e(r["best configuration"]),
                     f"{f(r['CV Macro-F1'])} $\\pm$ {f(r['sd'])}", f(r["train Macro-F1"]), f(r["CV ROC-AUC"]),
                     f(r["search time (s)"], 0)])
    table("q4_best", ["model", "configs", "best configuration (5-fold CV, Macro-F1, threshold 0.5)", "CV Macro-F1",
                      "train\nMacro-F1", "CV\nROC-AUC", "search\ntime (s)"], rows, ["l", "r", "L", "r", "r", "r", "r"])
    fz = s["finalized"]["models"]
    R("q4.rf.p.depth", fz["RF"]["params"]["clf__max_depth"])
    R("q4.rf.p.mf", fz["RF"]["params"]["clf__max_features"])
    R("q4.rf.p.leaf", fz["RF"]["params"]["clf__min_samples_leaf"])
    R("q4.rf.p.cw", e(fz["RF"]["params"]["clf__class_weight"]))
    R("q4.dt.p.depth", fz["DT"]["params"]["clf__max_depth"])
    R("q4.dt.p.leaf", fz["DT"]["params"]["clf__min_samples_leaf"])
    R("q4.dt.p.ccp", f(fz["DT"]["params"]["clf__ccp_alpha"], 1))
    R("q4.ada.p.depth", fz["AdaBoost"]["params"]["clf__estimator__max_depth"])
    R("q4.ada.p.lr", fz["AdaBoost"]["params"]["clf__learning_rate"])
    R("q4.ada.p.n", fz["AdaBoost"]["params"]["clf__n_estimators"])
    R("q4.gb.p.depth", fz["GB"]["params"]["clf__max_depth"])
    R("q4.gb.p.lr", fz["GB"]["params"]["clf__learning_rate"])
    R("q4.gb.p.n", fz["GB"]["params"]["clf__n_estimators"])
    R("q4.gb.p.sub", fz["GB"]["params"]["clf__subsample"])

    dc = s["dt_criteria"]
    R("q4.crit.meandiff", f(dc["gini_vs_entropy_mean_abs_cv_diff"], 4))
    R("q4.crit.maxdiff", f(dc["gini_vs_entropy_max_abs_cv_diff"], 3))
    R("q4.crit.identical", dc["log_loss_vs_entropy_identical_trees"])
    R("q4.crit.logloss.maxdiff", f(dc["log_loss_vs_entropy_max_abs_cv_diff"], 1))
    rows = []
    for r in dc["table"]:
        k = slug(r["criterion"])
        R(f"q4.crit.{k}.cvf1", f(r["CV Macro-F1"], 4))
        R(f"q4.crit.{k}.leaves", r["leaves"])
        R(f"q4.crit.{k}.cvauc", f(r["CV ROC-AUC"]))
        rows.append([e(r["criterion"]), e(r["best configuration"]), f"{f(r['CV Macro-F1'], 4)} $\\pm$ {f(r['sd'])}",
                     f(r["train Macro-F1"]), f(r["CV ROC-AUC"]), n(r["leaves"]), n(r["depth"])])
    table("q4_crit", ["criterion", "best configuration", "CV Macro-F1", "train\nMacro-F1", "CV\nROC-AUC", "leaves",
                      "depth"], rows, ["l", "L", "r", "r", "r", "r", "r"])
    for a, leaves in s["dt_pruning_leaves"].items():
        R(f"q4.prune.{slug(a)}", leaves)

    tp = T("q4_tree_paths")
    rows = []
    for _, r in tp.iterrows():
        k = f"q4.path.{r['leaf'].lower()}"
        R(f"{k}.ntrain", n(r["n train"]))
        R(f"{k}.ptrain", f(r["% died train"], 1))
        R(f"{k}.nval", n(r["n val"]))
        R(f"{k}.pval", f(r["% died val"], 1))
        rule = e(r["rule"]).replace(" AND ", r" $\wedge$ ").replace("<=", r"$\le$").replace(">", "$>$")
        rows.append([e(r["leaf"]), rule, n(r["n train"]), f(r["% died train"], 1), n(r["n val"]),
                     f(r["% died val"], 1), e(r["predicts"])])
    table("q4_paths", ["leaf", "decision path (numeric splits on median-imputed values)", "n\nTRAIN",
                       "\\% died\nTRAIN", "n\nVAL", "\\% died\nVAL", "predicts"], rows,
          ["l", "L", "r", "r", "r", "r", "l"])

    rt = s["rf_trees"]
    oob = pd.DataFrame(rt["table"])
    rows = []
    for _, r in oob.iterrows():
        k = f"q4.oob.t{int(r['trees'])}"
        R(f"{k}.oobf1", f(r["OOB Macro-F1"]))
        R(f"{k}.oobauc", f(r["OOB ROC-AUC"]))
        R(f"{k}.valf1", f(r["VAL Macro-F1"]))
        R(f"{k}.trainf1", f(r["train Macro-F1"]))
        rows.append([n(r["trees"]), f(r["OOB Macro-F1"]), f(r["OOB ROC-AUC"]), f(r["train Macro-F1"]),
                     f(r["VAL Macro-F1"]), f(r["VAL ROC-AUC"])])
    table("q4_oob", ["trees", "OOB\nMacro-F1", "OOB\nROC-AUC", "train\nMacro-F1", "VAL\nMacro-F1", "VAL\nROC-AUC"],
          rows, ["r", "r", "r", "r", "r", "r"])
    rc = pd.DataFrame(s["rf_correlation"])
    rows = []
    for _, r in rc.iterrows():
        k = f"q4.rfc.k{int(r['features per split'])}"
        R(f"{k}.corr", f(r["corr. of tree P(died)"], 2))
        R(f"{k}.margin", f(r["corr. of tree margins"], 2))
        R(f"{k}.strength", f(r["strength s"], 2))
        R(f"{k}.single", f(r["single tree VAL Macro-F1"]))
        R(f"{k}.forest", f(r["forest VAL Macro-F1"]))
        R(f"{k}.foresttrain", f(r["forest train Macro-F1"]))
        rows.append([e(r["max_features"]), n(r["features per split"]), f(r["corr. of tree P(died)"], 3),
                     f(r["corr. of tree margins"], 3), f(r["strength s"], 3),
                     f"{f(r['single tree VAL Macro-F1'])} $\\pm$ {f(r['single tree sd'])}",
                     f(r["forest VAL Macro-F1"]), f(r["forest VAL ROC-AUC"]), f(r["forest train Macro-F1"])])
    table("q4_rfcorr", ["max\\_features", "features\nper split", "corr.\\ of tree\nP(died)", "corr.\\ of tree\nmargins",
                        "strength\n$s$", "single tree\nVAL Macro-F1", "forest VAL\nMacro-F1", "forest VAL\nROC-AUC",
                        "forest train\nMacro-F1"], rows, ["l", "r", "r", "r", "r", "r", "r", "r", "r"])

    bs = pd.DataFrame(s["boosting_stages"])
    rows = []
    for _, r in bs.iterrows():
        m = "ada" if r["model"] == "AdaBoost" else "gb"
        k = f"q4.stage.{m}.lr{slug(r['learning_rate'])}"
        R(f"{k}.best", n(r["best stage (CV Macro-F1)"]))
        R(f"{k}.f1best", f(r["CV Macro-F1 at best stage"]))
        R(f"{k}.f11000", f(r["CV Macro-F1 at 1000"]))
        R(f"{k}.aucbest", n(r["best stage (CV ROC-AUC)"]))
        R(f"{k}.aucmax", f(r["CV ROC-AUC max"]))
        R(f"{k}.auc1000", f(r["CV ROC-AUC at 1000"]))
        rows.append([e(r["model"]), f(r["learning_rate"], 2), n(r["best stage (CV Macro-F1)"]),
                     f(r["CV Macro-F1 at best stage"]), f(r["CV Macro-F1 at 1000"]), n(r["best stage (CV ROC-AUC)"]),
                     f(r["CV ROC-AUC max"]), f(r["CV ROC-AUC at 1000"])])
    table("q4_stages", ["model", "learning\nrate", "best stage\n(Macro-F1)", "CV Macro-F1\nat best",
                        "CV Macro-F1\nat 1000", "best stage\n(ROC-AUC)", "CV ROC-AUC\nmax", "CV ROC-AUC\nat 1000"],
          rows, ["l", "r", "r", "r", "r", "r", "r", "r"], groups=list(bs["model"]))
    for m, d in s["individual_learners"].items():
        k = f"q4.ind.{TREE[m]}"
        R(f"{k}.first", f(d["first_10_mean_auc"]))
        R(f"{k}.last", f(d["last_10_mean_auc"]))
        R(f"{k}.all", f(d["all_mean_auc"]))
        R(f"{k}.ens", f(d["ensemble_auc"]))
        if "weighted_error_first_10" in d:
            R(f"{k}.werrfirst", f(d["weighted_error_first_10"]))
            R(f"{k}.werrlast", f(d["weighted_error_last_10"]))

    cp = T("q4_comparison_raw")
    rows = []
    rule = {"oof threshold": "OOF threshold", "grid best": "threshold 0.5"}
    for _, r in cp.iterrows():
        m = TREE[r["model"]]
        k = f"q4.cmp.{m}"
        R(f"{k}.rule", rule[r["rule"]])
        R(f"{k}.thr", f(r["threshold"], 2))
        R(f"{k}.cvf1", f(r["cv_f1"]))
        R(f"{k}.acc", f(r["Accuracy"]))
        R(f"{k}.f1", f(r["Macro-F1"]))
        R(f"{k}.f1ci", ci(r["Macro-F1"], r["Macro-F1 lo"], r["Macro-F1 hi"]))
        R(f"{k}.auc", f(r["ROC-AUC"]))
        R(f"{k}.rdied", f(r["R died"]))
        R(f"{k}.fit", f(r["fit_s"], 2))
        R(f"{k}.fitall", f(r["fit_all_s"], 2))
        R(f"{k}.inf", f(r["inference_ms_per_1000"], 1))
        R(f"{k}.size", n(r["size"]))
        lab = LONG[m] + (" (Q2 reference)" if m == "lr" else "")
        rows.append([e(lab), rule[r["rule"]] + ("" if r["rule"] == "grid best" else f" ({f(r['threshold'], 2)})"),
                     f"{f(r['cv_f1'])} $\\pm$ {f(r['cv_sd'])}", f(r["Accuracy"]),
                     ci(r["Macro-F1"], r["Macro-F1 lo"], r["Macro-F1 hi"]), f(r["ROC-AUC"]), f(r["R died"]),
                     f(r["fit_s"], 2), f(r["fit_all_s"], 2), f(r["inference_ms_per_1000"], 1), n(r["size"])])
    table("q4_cmp", ["model", "decision rule", "CV Macro-F1", "VAL\naccuracy", "VAL Macro-F1\n[95\\% CI]", "VAL\nROC-AUC",
                     "recall\ndied", "fit\n(s)", "fit + thr.\nsearch (s)", "inference\n(ms/1000)", "size\n(leaves/coef.)"],
          rows, ["l", "l", "r", "r", "r", "r", "r", "r", "r", "r", "r"])
    va = T("q4_val_all_variants")
    for _, r in va.iterrows():
        if r["model"] not in NAME:
            continue
        k = f"q4.var.{NAME[r['model']]}.{'oof' if r['decision rule'].startswith('OOF') else 'grid'}"
        R(f"{k}.cvf1", f(r["CV Macro-F1"], 4))
        R(f"{k}.valf1", f(r["VAL Macro-F1"]))
        R(f"{k}.thr", f(r["threshold"], 2))
        R(f"{k}.rdied", f(r["Recall died"]))

    ag = T("q4_importance_agreement")
    rows = []
    for _, r in ag.iterrows():
        m = NAME[r["model"]]
        R(f"q4.agree.{m}.rho", f(r["Spearman (impurity vs permutation)"], 2))
        R(f"q4.agree.{m}.overlap", r["top-5 overlap"])
        R(f"q4.agree.{m}.list", e(r["impurity top-10 but permutation ~0"]))
        rows.append([e(r["model"]), f(r["Spearman (impurity vs permutation)"], 2), str(r["top-5 overlap"]),
                     r"\texttt{" + e(r["impurity top-10 but permutation ~0"]) + "}"])
    table("q4_agree", ["model", "Spearman $\\rho$\n(impurity vs perm.)", "top-5\noverlap",
                       "in impurity top 10, permutation $\\approx 0$"], rows, ["l", "r", "r", "l"])
    im = T("q4_importance")
    for _, r in im.iterrows():
        for m, lab in [("dt", "Decision tree"), ("rf", "Random forest"), ("ada", "AdaBoost"), ("gb", "Gradient boosting")]:
            R(f"q4.imp.{slug(r['feature'])}.{m}.imp", f(r[f"{lab}: impurity %"], 1))
            R(f"q4.imp.{slug(r['feature'])}.{m}.perm", f(r[f"{lab}: dAUC x100"], 2))
        R(f"q4.imp.{slug(r['feature'])}.lr.perm", f(r["LR: dAUC x100"], 2))
    nz = T("q4_importance_noise")
    mk = {"Random forest, sklearn defaults (fully grown)": "rfdef", "Random forest (tuned)": "rf",
          "Gradient boosting (tuned)": "gb", "AdaBoost (tuned)": "ada", "Decision tree (tuned)": "dt"}
    rows = []
    for _, r in nz.iterrows():
        k = f"q4.noise.{mk[r['model']]}.{r['noise column'].split('_')[1]}"
        R(f"{k}.share", f(r["impurity share %"], 2))
        R(f"{k}.rank", f(r["impurity rank"], 0))
        R(f"{k}.permval", f(r["perm. VAL dAUC x100"], 3))
        R(f"{k}.permtrain", f(r["perm. TRAIN dAUC x100"], 3))
        R(f"{k}.used", n(r["features used (impurity > 0)"]))
        if r["noise column"] == "noise_cont":
            rows.append([e(r["model"]), f(r["impurity share %"], 2), f"{f(r['impurity rank'], 0)} of {n(r['features used (impurity > 0)'])}",
                         f"{f(r['perm. VAL dAUC x100'], 3)} $\\pm$ {f(r['VAL sd'], 3)}", f(r["perm. TRAIN dAUC x100"], 3)])
    table("q4_noise", ["model (refit with a pure-noise column)", "impurity\nshare \\%", "impurity\nrank",
                       "permutation VAL\n$\\Delta$AUC$\\times$100", "permutation TRAIN\n$\\Delta$AUC$\\times$100"], rows,
          ["l", "r", "r", "r", "r"])
    s_c = s["importance_correlated"]
    R("q4.corr.r", f(s_c["prg2m_prg6m_r_train"], 2))
    co = T("q4_importance_correlated")
    pk = {"prg2m alone": "prg2m", "prg6m alone": "prg6m", "both jointly": "both",
          "aps (model without copy)": "without", "aps alone (copy present)": "alone", "copy alone": "copy",
          "aps + copy jointly": "joint"}
    rows = []
    for m, g in co[co["experiment"].str.startswith("natural")].groupby("model", sort=False):
        mm = NAME[m]
        vals = {pk[r["permuted"]]: r for _, r in g.iterrows()}
        for k, r in vals.items():
            R(f"q4.cp.{mm}.{k}", f(r["dAUC x100"], 2))
        R(f"q4.cp.{mm}.sumalone", f(vals["prg2m"]["dAUC x100"] + vals["prg6m"]["dAUC x100"], 2))
        rows.append([e(LONG[mm])] + [f"{f(vals[k]['dAUC x100'], 2)} $\\pm$ {f(vals[k]['sd'], 2)}"
                                     for k in ["prg2m", "prg6m", "both"]]
                    + [f(vals["prg2m"]["dAUC x100"] + vals["prg6m"]["dAUC x100"], 2)])
    table("q4_corrpair", ["model", "\\texttt{prg2m} alone", "\\texttt{prg6m} alone", "both jointly", "sum of\nsingles"],
          rows, ["l", "r", "r", "r", "r"])
    for m, g in co[co["experiment"].str.startswith("exact")].groupby("model", sort=False):
        for _, r in g.iterrows():
            R(f"q4.copy.{NAME[m]}.{pk[r['permuted']]}", f(r["dAUC x100"], 2))
    for _, r in T("q4_importance_duplicate").iterrows():
        k = f"q4.dup.{NAME[r['model']]}"
        R(f"{k}.nocopy", f(r["aps impurity % (no copy)"], 1))
        R(f"{k}.with", f(r["aps impurity % (with copy)"], 1))
        R(f"{k}.copy", f(r["copy impurity % (with copy)"], 1))
        R(f"{k}.sum", f(r["aps + copy %"], 1))

    fu = T("q4_q2_error_followup")
    rows = []
    for _, r in fu.iterrows():
        k = f"q4.fu.{r['LR error'].lower()}.{cat_slug(r['category']) if r['LR error'] in ('FN', 'FP') else r['LR error']}"
        R(f"{k}.n", n(r["n"]))
        for m, lab in [("dt", "Decision tree"), ("rf", "Random forest"), ("ada", "AdaBoost"), ("gb", "Gradient boosting")]:
            R(f"{k}.{m}", f(r[lab], 1))
        cat = "LR correct: \\% newly misclassified" if r["LR error"] == "none" else e(short_cat(r["category"]))
        rows.append([e(r["LR error"]) if r["LR error"] != "none" else "--", cat, n(r["n"])]
                    + [f(r[lab], 1) for lab in ["Decision tree", "Random forest", "AdaBoost", "Gradient boosting"]])
    table("q4_followup", ["LR\nerror", "Q2 error category (VAL)", "n", "DT", "RF", "AdaBoost", "GB"], rows,
          ["l", "l", "r", "r", "r", "r", "r"], groups=list(fu["LR error"]))
    R("q4.fu.reproduced", "yes" if s["q2_followup"]["lr_errors_reproduced"] else "no")


# ================================================================================================ Q5
def q5() -> None:
    s = J("q5_summary")
    R("q5.runtime", f(s["runtime_s"] / 60, 1))
    cd = T("q5_candidates")
    # The hyperparameters each candidate is actually built with (its frozen fingerprint), not the grid
    # winner: a rule can override a tuned value (the OOF threshold switches LR's class weights off).
    eff = [c["built"]["effective_params"] for c in J("frozen_selection")["candidates"]]
    assert len(eff) == len(cd)

    def pname(k):
        for pre, rep in (("pre__num__impute__", "impute."), ("clf__estimator__", "base."), ("clf__", ""),
                         ("pre__", "bins.")):
            if k.startswith(pre):
                return rep + k[len(pre):]
        return k
    table("q5_cand", ["candidate", "decision rule", "hyperparameters as built", "from", "CV Macro-F1\nat selection"],
          [[e(r["model"]), e(r["rule"]),
            r"\footnotesize " + e(", ".join(f"{pname(k)}={v}" for k, v in eff[i].items())),
            e(r["selected in"]), f(r["CV Macro-F1 at selection"])] for i, (_, r) in enumerate(cd.iterrows())],
          ["l", "l", "L", "l", "r"])
    rc = s["repeated_cv"]
    R("q5.cv.ntrain", n(rc["n_train_per_fold"]))
    R("q5.cv.ntest", n(rc["n_test_per_fold"]))
    folds = T("q5_cv_folds_raw")
    for m, g in folds.groupby("model"):
        k = f"q5.cv.{CAND[m]}"
        R(f"{k}.f1", f(g["Macro-F1"].mean()))
        R(f"{k}.sd", f(g["Macro-F1"].std(ddof=1)))
        R(f"{k}.min", f(g["Macro-F1"].min()))
        R(f"{k}.max", f(g["Macro-F1"].max()))
        R(f"{k}.auc", f(g["ROC-AUC"].mean()))
        R(f"{k}.rdied", f(g["Recall died"].mean()))
        R(f"{k}.n", len(g))
    cvt = T("q5_cv")
    rows = []
    for _, r in cvt.iterrows():
        m = NAME[r["candidate"].split(" (")[0]]
        R(f"q5.cv.{m}.rank", r["rank"])
        R(f"q5.cv.{m}.sel", f(r["CV Macro-F1 at selection"]))
        rows.append([str(r["rank"]), e(r["candidate"]), minus(r["Macro-F1"]).replace("+/-", "$\\pm$"),
                     minus(r["min-max over folds"]).replace("-", "--"), f(r["sd of the 5 repeat means"], 4),
                     minus(r["ROC-AUC"]).replace("+/-", "$\\pm$"), minus(r["Recall died"]).replace("+/-", "$\\pm$"),
                     f(r["CV Macro-F1 at selection"])])
    table("q5_cv", ["rank", "candidate", "Macro-F1\nmean $\\pm$ sd", "min--max\nover folds", "sd of 5\nrepeat means",
                    "ROC-AUC\nmean $\\pm$ sd", "recall died\nmean $\\pm$ sd", "CV Macro-F1\nat selection"], rows,
          ["r", "l", "r", "r", "r", "r", "r", "r"])
    tt = T("q5_cv_ttest")
    rows = []
    for _, r in tt.iterrows():
        m = NAME[r["comparison"].split(" - ")[1]]
        k = f"q5.tt.{m}"
        R(f"{k}.diff", f(r["mean diff"], 4, sign=True))
        R(f"{k}.pc", f(r["p (corrected)"], 3) if r["p (corrected)"] >= 0.001 else "$<$0.001")
        R(f"{k}.pn", f(r["p (naive)"], 3) if r["p (naive)"] >= 0.001 else "$<$0.001")
        R(f"{k}.tc", f(r["t (corrected)"], 2))
        R(f"{k}.tn", f(r["t (naive)"], 2))
        rows.append([e(r["comparison"]), f(r["mean diff"], 4, sign=True), f(r["sd of fold diffs"], 4),
                     f(r["t (corrected)"], 2), f(r["p (corrected)"], 4), f(r["t (naive)"], 2), f(r["p (naive)"], 4)])
    table("q5_ttest", ["comparison (25 paired folds)", "mean\ndifference", "sd of fold\ndifferences",
                       "$t$\ncorrected", "$p$\ncorrected", "$t$\nnaive", "$p$\nnaive"], rows,
          ["l", "r", "r", "r", "r", "r", "r"])

    rb = s["robustness"]
    R("q5.rob.repeats", rb["repeats"])
    for sev, share in rb["missing_share_by_severity"].items():
        R(f"q5.missshare.{slug(sev)}", pct(share, 1))
    R("q5.lrnoind.cv", f(rb["diagnostic_lr_cv_macro_f1"][0]))
    R("q5.lrnoind.cvsd", f(rb["diagnostic_lr_cv_macro_f1"][1]))
    raw = T("q5_robustness_raw")
    sk = {"missing labs": "miss", "missing labs + aps": "aps", "noise": "noise"}
    agg = raw.groupby(["scenario", "severity", "model"]).agg(f1=("Macro-F1", "mean"), rd=("Recall died", "mean"),
                                                            pdied=("% predicted died", "mean")).reset_index()
    for _, r in agg.iterrows():
        m = CAND.get(r["model"], "lrnoind")
        sv = slug(f"{r['severity']:g}") if sk[r["scenario"]] == "noise" else str(int(round(100 * r["severity"])))
        k = f"q5.rob.{sk[r['scenario']]}.{m}.s{sv}"
        R(f"{k}.f1", f(r["f1"]))
        R(f"{k}.rdied", f(r["rd"], 2))
        R(f"{k}.pdied", f(r["pdied"], 1))
    for sc, d in rb["mean_drop"].items():
        for lab, v in d.items():
            m = CAND.get(lab, "lrnoind")
            R(f"q5.drop.{sk[sc]}.{m}", f(v, 3))
    for name, key in [("q5_robustness", "miss"), ("q5_robustness_aps", "aps"), ("q5_robustness_noise", "noise")]:
        tb = T(name)
        sev = [c for c in tb.columns if c.endswith("%") or c.endswith(" sd")]
        rows = []
        for _, r in tb.iterrows():
            lab = r["model"].replace("Logistic regression without missing indicators (diagnostic, not a candidate)",
                                     "LR without missing indicators (diagnostic)")
            rows.append([e(lab)] + [minus(str(r[c])).replace("+/-", "$\\pm$") if isinstance(r[c], str) else f(r[c])
                                    for c in sev] + [f(r["mean drop"], 3), f(r["recall died clean"], 2),
                                                     f(r["recall died at max."], 2)])
        table(f"q5_rob_{key}", ["model"] + [e(c) for c in sev] + ["mean\ndrop", "recall died\nclean",
                                                                  "recall died\nat max."],
              rows, ["l"] + ["r"] * (len(sev) + 3), groups=[0] * (len(rows) - 1) + [1],
              top=[({"miss": "VAL Macro-F1, share of laboratory values removed",
                     "aps": "VAL Macro-F1, share of APS scores removed",
                     "noise": r"VAL Macro-F1, Gaussian noise (in TRAIN sd)"}[key], 2, len(sev) + 1)])
    me = T("q5_robustness_mechanism")
    rows = []
    for _, r in me.iterrows():
        m = NAME.get(r["model"], CAND.get(r["model"]))
        for c, kk in [("clean", "clean"), ("imputed values only (60%)", "values"),
                      ("indicators only (60%)", "ind"), ("both (60%)", "both")]:
            R(f"q5.mech.{m}.{kk}", f(r[c]))
        rows.append([e(LONG[m])] + [f(r[c]) for c in ["clean", "imputed values only (60%)", "indicators only (60%)",
                                                      "both (60%)"]])
    table("q5_mech", ["model", "clean", "imputed values\nchanged only", "missing indicators\nchanged only",
                      "both\n(the real scenario)"], rows, ["l", "r", "r", "r", "r"])
    sh = T("q5_lr_indicator_shift")
    rows = []
    for _, r in sh.iterrows():
        lab = r["lab/vital"]
        if lab.startswith("all"):
            R("q5.shift.sum", f(r["log-odds change when blanked"], 2))
            rows.append([e(lab), "", "", "", "", f(r["log-odds change when blanked"], 2)])
            continue
        k = f"q5.shift.{slug(lab)}"
        R(f"{k}.miss", f(r["missing in TRAIN (%)"], 2))
        R(f"{k}.z", f(r["indicator z, missing"], 1))
        R(f"{k}.coef", f(r["coefficient"], 4))
        R(f"{k}.lo", f(r["log-odds change when blanked"], 2))
        rows.append([rf"\texttt{{{e(lab)}}}", f(r["missing in TRAIN (%)"], 2), f(r["indicator z, observed"], 2),
                     f(r["indicator z, missing"], 1), f(r["coefficient"], 4), f(r["log-odds change when blanked"], 2)])
    table("q5_shift", ["lab / vital", "missing in\nTRAIN \\%", "indicator $z$\nif observed", "indicator $z$\nif missing",
                       "LR\ncoefficient", "log-odds change\nwhen blanked"], rows, ["l", "r", "r", "r", "r", "r"],
          groups=[0] * (len(rows) - 1) + [1])

    bt = s["bootstrap"]
    R("q5.boot.b", n(bt["B"]))
    br = T("q5_bootstrap_raw")
    rows = []
    for _, r in br.iterrows():
        st = "val" if r["set"] == "VAL" else "oof"
        m = NAME.get(r["other"]) or CAND[r["other"]]
        k = f"q5.boot.{st}.{m}"
        R(f"{k}.diff", f(r["diff Macro-F1"], 3, sign=True))
        R(f"{k}.ci", f"[{f(r['95% CI lo'])}, {f(r['95% CI hi'])}]")
        R(f"{k}.bci", f"[{f(r['Bonferroni CI lo'])}, {f(r['Bonferroni CI hi'])}]")
        R(f"{k}.share", f(r["share of resamples diff <= 0"], 3))
        R(f"{k}.dauc", f(r["diff ROC-AUC"], 3, sign=True))
        R(f"{k}.daucci", f"[{f(r['ROC-AUC CI lo'])}, {f(r['ROC-AUC CI hi'])}]")
        if f"q5.boot.{st}.n" not in DEFS:
            R(f"q5.boot.{st}.n", n(r["n patients"]))
        rows.append([e(r["set"]), e(r["comparison"]), f(r["diff Macro-F1"], 3, sign=True),
                     f"[{f(r['95% CI lo'])}, {f(r['95% CI hi'])}]", f"[{f(r['Bonferroni CI lo'])}, {f(r['Bonferroni CI hi'])}]",
                     f(r["share of resamples diff <= 0"], 4), f(r["diff ROC-AUC"], 3, sign=True),
                     f"[{f(r['ROC-AUC CI lo'])}, {f(r['ROC-AUC CI hi'])}]"])
    table("q5_boot", ["predictions", "comparison", "$\\Delta$ Macro-F1", "95\\% CI", "Bonferroni CI\n(6 comparisons)",
                      "share of\nresamples $\\le 0$", "$\\Delta$ ROC-AUC", "95\\% CI"], rows,
          ["l", "l", "r", "r", "r", "r", "r", "r"], groups=list(br["set"]))

    mc = s["mcda"]
    wk = {"performance": "perf", "interpretability": "interp", "robustness": "robust",
          "implementation complexity": "compl", "inference cost": "infer", "training cost": "train"}
    for c, w in mc["weights"].items():
        R(f"q5.w.{wk[c]}", f(w, 2))
    R("q5.mcda.selected", LONG[CAND[mc["selected"]]])
    for m, v in mc["score"].items():
        R(f"q5.mcda.{CAND[m]}.score", f(v, 3))
    for m, v in mc["costs"]["fit s"].items():
        R(f"q5.cost.{CAND[m]}.fit", f(v, 2))
    for m, v in mc["costs"]["inference ms per 1000"].items():
        R(f"q5.cost.{CAND[m]}.inf", f(v, 1))
    for m, v in mc["costs"]["pickle KB"].items():
        R(f"q5.cost.{CAND[m]}.kb", n(v))
    for m, v in mc["raw"]["interpretability"].items():
        R(f"q5.interp.{CAND[m]}", v)
    for m, v in mc["raw"]["implementation complexity"].items():
        R(f"q5.compl.{CAND[m]}", v)
    sc_ = sorted(mc["score"].items(), key=lambda kv: -kv[1])
    R("q5.mcda.margin", f(sc_[0][1] - sc_[1][1], 3))
    R("q5.mcda.second", LONG[CAND[sc_[1][0]]])
    wt = T("q5_mcda_weights")
    table("q5_weights", ["criterion", "weight", "better", "measured as", "why this weight"],
          [[e(r["criterion"]), f(r["weight"], 2), e(r["direction"]), e(r["measured as"]), e(r["why this weight"])]
           for _, r in wt.iterrows()], ["l", "r", "l", "P{3.6cm}", "L"])
    ru = T("q5_mcda_rubric")
    table("q5_rubric", ["model", "interp.\n(1--5)", "why", "complexity\npoints", "components", "fitted size"],
          [[e(r["model"]), str(r["interpretability (1-5)"]), e(r["why"]), str(r["complexity points"]), e(r["components"]),
            e(r["fitted size"])] for _, r in ru.iterrows()], ["l", "r", "L", "r", "P{3.2cm}", "P{2.2cm}"])
    md = T("q5_mcda")
    table("q5_mcda", ["model", "CV\nMacro-F1", "Macro-F1\ndrop", "interp.\n(1--5)", "fit\n(s)", "inference\n(ms/1000)",
                      "compl.\npoints", "perf.", "interp.", "robust.", "compl.", "infer.", "train", "score"],
          [[e(r["model"]), f(r["CV Macro-F1"]), f(r["Macro-F1 drop (missing labs)"], 4), str(r["interpret. (1-5)"]),
            f(r["fit (s)"], 2), f(r["inference (ms/1000)"], 1), str(r["complexity points"])]
           + [f(r[c], 2) for c in ["n. perf.", "n. interp.", "n. robust.", "n. compl.", "n. infer.", "n. train"]]
           + [r"\textbf{" + f(r["score"]) + "}"] for _, r in md.iterrows()],
          ["l"] + ["r"] * 13, top=[("raw criterion values", 2, 7), ("normalised (1 = best of the seven)", 8, 13)])
    oat = T("q5_mcda_oat")
    rows = []
    for _, r in oat.iterrows():
        k = f"q5.oat.{wk[r['criterion']]}.{'down' if r['change'] == 'x0.5' else 'up'}"
        R(f"{k}.winner", e(r["winner"]))
        R(f"{k}.margin", f(r["margin"], 3))
        R(f"{k}.w", f(r["weight after renorm."], 3))
        rows.append([e(r["criterion"]), e(r["change"]).replace("x", r"$\times$"), f(r["weight after renorm."], 3),
                     e(r["winner"]) if r["selected still wins"] else r"\textbf{" + e(r["winner"]) + "}",
                     e(r["runner-up"]), f(r["margin"], 4)])
    R("q5.oat.flips", int((~oat["selected still wins"]).sum()))
    R("q5.oat.total", len(oat))
    table("q5_oat", ["criterion", "change", "weight after\nrenormalising", "winner", "runner-up", "margin"], rows,
          ["l", "l", "r", "l", "l", "r"])
    sw = T("q5_mcda_sweep")
    rows = []
    for _, r in sw.iterrows():
        rng = re.findall(r"[\d.]+", r["Logistic regression wins for weight in"])
        k = f"q5.sweep.{wk[r['criterion']]}"
        R(f"{k}.lo", rng[0])
        R(f"{k}.hi", rng[1])
        rows.append([e(r["criterion"]), f(r["base weight"], 2), f"[{rng[0]}, {rng[1]}]", e(r["winner changes to"])])
    table("q5_sweep", ["criterion swept 0 $\\to$ 1\n(others rescaled)", "base\nweight", "LR wins for\nweight in",
                       "winner changes to"], rows, ["l", "r", "r", "L"])
    dr = T("q5_mcda_dirichlet")
    for _, r in dr.iterrows():
        m = NAME[r["model"]]
        R(f"q5.dir.uni.{m}", pct(r["uniform Dirichlet(1,...,1)"], 1))
        R(f"q5.dir.cen.{m}", pct(r["centred Dirichlet(20 x base)"], 1))
    al = T("q5_mcda_alternatives")
    ak = ["base", "rank", "aps", "noise", "val", "linear", "perf"]
    for k, (_, r) in zip(ak, al.iterrows()):
        R(f"q5.alt.{k}", e(r["winner"]))
    table("q5_alt", ["variant of the decision table", "winner"], [[e(r["variant"]), e(r["winner"])]
                                                                  for _, r in al.iterrows()], ["l", "l"])
    table("q5_dir", ["model", "uniform\nDirichlet(1, \\dots, 1)", "centred\nDirichlet(20 $\\times$ base)"],
          [[e(r["model"]), pct(r["uniform Dirichlet(1,...,1)"], 1), pct(r["centred Dirichlet(20 x base)"], 1)]
           for _, r in dr.iterrows()], ["l", "r", "r"])

    # TEST
    t = J("q5_test_summary")
    R("q5.test.ntv", n(t["sizes"]["train+val"]))
    R("q5.test.n", n(t["sizes"]["test"]))
    R("q5.test.deaths", n(t["sizes"]["test deaths"]))
    R("q5.test.sha", t["frozen_sha256"][:12])
    R("q5.test.lock", t["lock"]["first_run"].replace("T", " "))
    R("q5.test.reproduced", "all" if all(t["train_fits_reproduce_q5_val"].values()) else "NOT all")
    R("q5.test.runtime", f(t["runtime_s"], 0))
    R("q5.selected", LONG[CAND[t["selected"]]])
    tm = T("q5_test_metrics_raw")
    for _, r in tm.iterrows():
        k = f"q5.test.{CAND[r['model']]}" + ("" if r["fit on"] == "TRAIN+VAL" else ".trainfit")
        R(f"{k}.f1", f(r["Macro-F1"]))
        R(f"{k}.f1ci", ci(r["Macro-F1"], r["Macro-F1 lo"], r["Macro-F1 hi"]))
        R(f"{k}.auc", f(r["ROC-AUC"]))
        R(f"{k}.aucci", ci(r["ROC-AUC"], r["ROC-AUC lo"], r["ROC-AUC hi"]))
        R(f"{k}.acc", f(r["Accuracy"]))
        R(f"{k}.balacc", f(r["Balanced acc."]))
        R(f"{k}.prauc", f(r["PR-AUC"]))
        R(f"{k}.brier", f(r["Brier"]))
        R(f"{k}.rdied", f(r["R died"]))
        R(f"{k}.pdied", f(r["P died"]))
        R(f"{k}.rsurv", f(r["R survived"]))
        R(f"{k}.thr", f(r["threshold"], 2))
    mt = T("q5_test_metrics")
    table("q5_test", ["candidate (refit on TRAIN+VAL)", "thresh-\nold", "Macro-F1 [95\\% CI]", "ROC-AUC [95\\% CI]",
                      "accuracy", "balanced\naccuracy", "PR-AUC", "Brier", "recall\ndied", "recall\nsurvived"],
          [[e(r["candidate"]), f(r["threshold"], 2), minus(r["Macro-F1 [95% CI]"]), minus(r["ROC-AUC [95% CI]"]),
            f(r["Accuracy"]), f(r["Balanced acc."]), f(r["PR-AUC"]), f(r["Brier"]), f(r["Recall died"]),
            f(r["Recall survived"])] for _, r in mt.iterrows()], ["l"] + ["r"] * 9)
    vd = T("q5_test_vs_dev")
    rows = []
    for _, r in vd.iterrows():
        m = NAME[r["candidate"]]
        R(f"q5.vd.{m}.val", f(r["VAL Macro-F1"]))
        R(f"q5.vd.{m}.drop", f(r["VAL Macro-F1"] - r["TEST Macro-F1, TRAIN+VAL refit"], 3))
        R(f"q5.vd.{m}.cvrank", r["CV rank"])
        R(f"q5.vd.{m}.testrank", r["TEST rank"])
        rows.append([e(r["candidate"]), minus(r["CV Macro-F1 (5x5)"]).replace("+/-", "$\\pm$"), f(r["VAL Macro-F1"]),
                     f(r["TEST Macro-F1, TRAIN fit"]), f(r["TEST Macro-F1, TRAIN+VAL refit"]), f(r["CV ROC-AUC"]),
                     f(r["VAL ROC-AUC"]), f(r["TEST ROC-AUC, refit"]), str(r["CV rank"]), str(r["TEST rank"])])
    R("q5.vd.alldrop", "yes" if (vd["TEST Macro-F1, TRAIN+VAL refit"] < vd["VAL Macro-F1"]).all() else "no")
    R("q5.vd.maxdrop.model", LONG[NAME[vd.loc[(vd["VAL Macro-F1"] - vd["TEST Macro-F1, TRAIN+VAL refit"]).idxmax(),
                                              "candidate"]]])
    table("q5_vsdev", ["candidate", "CV Macro-F1\n(5$\\times$5)", "VAL\nMacro-F1", "TEST Macro-F1\nTRAIN fit",
                       "TEST Macro-F1\nrefit", "CV\nROC-AUC", "VAL\nROC-AUC", "TEST ROC-AUC\nrefit", "CV\nrank",
                       "TEST\nrank"], rows, ["l"] + ["r"] * 9)
    tp = T("q5_test_paired")
    rows = []
    for _, r in tp.iterrows():
        m = NAME[r["comparison"].split(" - ")[1]]
        R(f"q5.tp.{m}.f1", minus(r["diff Macro-F1 [95% CI]"]))
        R(f"q5.tp.{m}.share", f(r["share of resamples diff <= 0"], 3))
        R(f"q5.tp.{m}.auc", minus(r["diff ROC-AUC [95% CI]"]))
        rows.append([e(r["comparison"]), minus(r["diff Macro-F1 [95% CI]"]), f(r["share of resamples diff <= 0"], 4),
                     minus(r["diff ROC-AUC [95% CI]"])])
    table("q5_testpair", ["comparison (TEST, B = 10,000 paired resamples)", "$\\Delta$ Macro-F1 [95\\% CI]",
                          "share of\nresamples $\\le 0$", "$\\Delta$ ROC-AUC [95\\% CI]"], rows, ["l", "r", "r", "r"])
    gr = T("q5_test_groups_raw")
    rows = []
    for _, r in gr.iterrows():
        k = f"q5.grp.{r['attribute']}.{slug(r['group'])}"
        R(f"{k}.n", n(r["n"]))
        R(f"{k}.died", n(r["died"]))
        R(f"{k}.recall", f(r["recall died"], 2))
        R(f"{k}.recallci", f"[{f(r['recall lo'], 2)}, {f(r['recall hi'], 2)}]")
        R(f"{k}.fpr", f(r["false-positive rate"], 2))
        R(f"{k}.fprci", f"[{f(r['FPR lo'], 2)}, {f(r['FPR hi'], 2)}]")
        R(f"{k}.f1", f(r["Macro-F1"]))
        rows.append([e(r["attribute"]), e(r["group"]) + (r"$^{*}$" if r["small group"] else ""), n(r["n"]),
                     n(r["died"]), f(r["% flagged"], 1),
                     f"{f(r['recall died'], 2)} [{f(r['recall lo'], 2)}, {f(r['recall hi'], 2)}]",
                     f"{f(r['false-positive rate'], 2)} [{f(r['FPR lo'], 2)}, {f(r['FPR hi'], 2)}]", f(r["Macro-F1"])])
    table("q5_groups", ["attribute", "group", "n", "died", "\\% flagged", "recall died [95\\% CI]", "FPR [95\\% CI]",
                        "Macro-F1"], rows, ["l", "l", "r", "r", "r", "r", "r", "r"], groups=list(gr["attribute"]))
    small = gr[gr["attribute"] == "race"]
    small = small[small["small group"]]
    R("q5.grp.small.min", n(small["n"].min()))
    R("q5.grp.small.max", n(gr[(gr["attribute"] == "race") & (gr["group"] == "hispanic")]["n"].iloc[0]))
    inc = gr[(gr["attribute"] == "income")]
    R("q5.grp.income.rmin", f(inc["recall died"].min(), 2))
    R("q5.grp.income.rmax", f(inc["recall died"].max(), 2))
    cf = t["confusion_selected"]
    R("q5.conf.tn", n(cf[0][0]))
    R("q5.conf.fp", n(cf[0][1]))
    R("q5.conf.fn", n(cf[1][0]))
    R("q5.conf.tp", n(cf[1][1]))
    R("q5.frozen.rule", e(s["frozen"]["selection_rule"]))


# ================================================================================================ environment
def _cim(prop: str, cls: str) -> str | None:
    if sys.platform != "win32":
        return None
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", f"(Get-CimInstance {cls}).{prop}"],
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip().splitlines()[0] if out.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        return None


def environment() -> None:
    cpu = _cim("Name", "Win32_Processor") or platform.processor()
    cores = _cim("NumberOfCores", "Win32_Processor")
    ram = _cim("TotalPhysicalMemory", "Win32_ComputerSystem")
    os_name = _cim("Caption", "Win32_OperatingSystem") or platform.system()
    pkgs = ["scikit-learn", "imbalanced-learn", "numpy", "pandas", "scipy", "matplotlib", "pytest"]
    tectonic = shutil.which("tectonic") or str(Path.home() / "AppData/Local/Programs/tectonic/tectonic.exe")
    try:
        tec = subprocess.run([tectonic, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        tec = "not found"
    env = {"cpu": cpu, "physical_cores": cores, "logical_cpus": os.cpu_count(),
           "ram_gb": round(int(ram) / 2 ** 30, 1) if ram else None, "os": f"{os_name} ({platform.version()})",
           "python": platform.python_version(), "packages": {p: metadata.version(p) for p in pkgs},
           "latex": tec, "gpu": "none used (all models run on the CPU)", "seed": SEED}
    (RESULTS / "environment.json").write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8")
    runtimes = [("q1", "q1\\_data\\_leakage", J("q1_summary")["runtime_s"]),
                ("q2", "q2\\_classifiers", J("q2_summary")["runtime_s"]),
                ("q3", "q3\\_regression", J("q3_summary")["runtime_s"]),
                ("q3test", "q3\\_final\\_test", J("q3_test_summary")["runtime_s"]),
                ("q4", "q4\\_trees\\_ensembles", J("q4_summary")["runtime_s"]),
                ("q5", "q5\\_selection", J("q5_summary")["runtime_s"]),
                ("q5test", "final\\_test", J("q5_test_summary")["runtime_s"])]
    rows = [["CPU", e(cpu)], ["cores", f"{cores or '?'} physical, {os.cpu_count()} logical (scikit-learn \\texttt{{n\\_jobs=-1}})"],
            ["memory", f"{env['ram_gb']} GiB"], ["GPU", e(env["gpu"])], ["operating system", e(env["os"])],
            ["Python", env["python"]]]
    rows += [[e(p), v] for p, v in env["packages"].items()]
    rows += [["LaTeX engine", e(tec)], ["random seed", str(SEED)]]
    table("env", ["item", "value"], rows, ["l", "L"])
    total = 0.0
    rrows = []
    for k, mod, sec in runtimes:
        R(f"rt.{k}", f(sec / 60, 1))
        total += sec
        rrows.append([rf"\texttt{{python -m src.{mod}}}", f(sec / 60, 1)])
    rrows.append(["total", f(total / 60, 1)])
    R("rt.total", f(total / 60, 0))
    table("runtimes", ["command (in this order)", "wall time\n(min)"], rrows, ["l", "r"],
          groups=[0] * (len(rrows) - 1) + [1])
    R("env.cpu", e(cpu))
    R("env.cores", str(cores or "?"))
    R("env.threads", str(os.cpu_count()))
    R("env.ram", str(env["ram_gb"]))
    R("env.python", env["python"])
    R("env.sklearn", env["packages"]["scikit-learn"])
    R("seed", str(SEED))


def grids() -> None:
    rows, grp = [], []
    for name, q in [("q2_search_spaces", "Q2"), ("q4_search_spaces", "Q4")]:
        for _, r in T(name).iterrows():
            rows.append([q, e(r["model"]), r"\texttt{" + e(r["hyperparameter"]) + "}", e(r["values"])])
            grp.append(r["model"])
    table("grids_cls", ["", "model", "hyperparameter", "values searched"], rows, ["l", "l", "l", "L"], groups=grp)
    rows = [[e(r["model"]), e(r["searched"]), e(r["fixed"])] for _, r in T("q3_search_spaces").iterrows()]
    table("grids_reg", ["model", "searched (GroupKFold CV, RMSE)", "fixed"], rows, ["l", "L", "P{4.2cm}"])


def methods() -> None:
    """Settings of the experimental protocol, read from the code that used them."""
    import inspect

    from src import config as cf
    from src import evaluation as ev
    from src import q3_regression as q3m
    from src import q4_trees_ensembles as q4m
    from src import q5_selection as q5m
    from src import final_test as ft

    R("m.folds", cf.CV_FOLDS)
    R("m.split", "/".join(str(round(100 * x)) for x in cf.SPLIT_FRACTIONS))
    R("m.thr.lo", f(ev.THRESHOLDS.min(), 2))
    R("m.thr.hi", f(ev.THRESHOLDS.max(), 2))
    R("m.thr.step", f(np.diff(ev.THRESHOLDS).min(), 2))
    R("m.boot.val", n(inspect.signature(ev.bootstrap_ci).parameters["B"].default))
    R("m.q5.splits", q5m.N_SPLITS)
    R("m.q5.repeats", q5m.N_REPEATS)
    R("m.q5.folds", q5m.N_SPLITS * q5m.N_REPEATS)
    R("m.q5.b", n(q5m.B_BOOT))
    R("m.q5.robrep", q5m.ROBUST_REPEATS)
    R("m.q5.fitrep", q5m.FIT_REPEATS)
    R("m.q5.missing", ", ".join(f"{round(100 * v)}" for v in q5m.MISSING_LEVELS))
    R("m.q5.noise", ", ".join(f"{v:g}" for v in q5m.NOISE_LEVELS))
    R("m.q5.small", ft.SMALL_GROUP)
    R("m.q3.bv", q3m.BV_REPEATS)
    R("m.q3.bvrf", q3m.BV_RF_REPEATS)
    R("m.q3.stab", q3m.STABILITY_B)
    R("m.q3.lassoiter", n(q3m.LASSO_MAX_ITER))
    R("m.q3.depthmax", max(q3m.DEPTHS))
    R("m.q4.nmax", n(q4m.N_MAX))
    R("m.q4.perm", q4m.PERM_REPEATS)


def q5_posthoc() -> None:
    """Post-hoc diagnostic (src/q5_posthoc_indicators.py): LR with unscaled indicators, TRAIN CV and VAL only."""
    s = J("q5_posthoc_summary")
    for name, k in (("frozen", "frozen"), ("unscaled", "unsc")):
        c = s["cv"][name]
        R(f"q5.ph.{k}.cv", f(c["cv5_mean"]))
        R(f"q5.ph.{k}.cvsd", f(c["cv5_sd"]))
        R(f"q5.ph.{k}.rcv", f(c["rcv_mean"]))
        R(f"q5.ph.{k}.rcvsd", f(c["rcv_sd"]))
    R("q5.ph.cvdiff", f(s["cv"]["frozen"]["cv5_mean"] - s["cv"]["unscaled"]["cv5_mean"]))
    R("q5.ph.rcvdiff", f(s["cv"]["frozen"]["rcv_mean"] - s["cv"]["unscaled"]["rcv_mean"]))
    R("q5.ph.sum", f(s["indicator_logodds_sum"], 2))
    R("q5.ph.temp.lo", f(s["indicator_logodds_temp"], 3))
    tb = T("q5_posthoc_indicators")
    sev = [c for c in tb.columns if re.fullmatch(r"\d+%", c)]
    labels = {"LR": ("frozen", "Logistic regression, frozen (indicators scaled)"),
              "LR unscaled": ("unsc", "Logistic regression, indicators unscaled (post-hoc)")}
    rows = []
    for _, r in tb.iterrows():
        k, lab = labels[r["model"]]
        for c in sev:
            R(f"q5.ph.{k}.s{c.rstrip('%')}.f1", f(r[c]))
        R(f"q5.ph.{k}.drop", f(r["mean drop"], 3))
        R(f"q5.ph.{k}.dropaps", f(r["mean drop, aps also blanked"], 3))
        R(f"q5.ph.{k}.rdied60", f(r["recall died at 60%"], 2))
        c = s["cv"]["frozen" if k == "frozen" else "unscaled"]
        rows.append([e(lab)] + [f(r[c_]) for c_ in sev] + [f(r["mean drop"], 3), f(r["mean drop, aps also blanked"], 3),
                                                           f(r["recall died at 60%"], 2),
                                                           f"{f(c['cv5_mean'])} $\\pm$ {f(c['cv5_sd'])}"])
    table("q5_posthoc", ["model"] + [e(c) for c in sev] + ["mean\ndrop", "mean drop,\nAPS blanked",
                                                           "recall died\nat 60\\%", "CV Macro-F1\n(TRAIN, 5 folds)"],
          rows, ["l"] + ["r"] * (len(sev) + 4),
          top=[("VAL Macro-F1, share of laboratory values removed", 2, len(sev) + 1)])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("tab_*.tex"):
        old.unlink()
    for part in (q1, q2, q3, q4, q5, q5_posthoc, grids, methods, environment):
        part()
    lines = ["% Generated by src/report_assets.py from results/ -- do not edit by hand."]
    lines += [rf"\defR{{{k}}}{{{v}}}" for k, v in sorted(DEFS.items())]
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(DEFS)} numbers, {len(list(OUT.glob('tab_*.tex')))} table files -> {OUT}")


if __name__ == "__main__":
    main()
