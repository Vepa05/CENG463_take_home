"""Shared evaluation utilities for the SUPPORT2 classification questions (Q2, Q4, Q5).

One CV object, one metric definition and one threshold rule, so every model is judged the same way.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, f1_score, log_loss, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.config import CV_FOLDS, SEED

CV = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
CLASS_NAMES = {0: "survived", 1: "died"}
GRID_SCORING = {"f1_macro": "f1_macro", "roc_auc": "roc_auc", "average_precision": "average_precision",
                "accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy"}
SELECTION_METRIC = "f1_macro"
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


def classification_metrics(y, pred, prob) -> dict:
    """Headline + per-class metrics for a binary problem (class 1 = in-hospital death)."""
    y, pred, prob = np.asarray(y), np.asarray(pred), np.asarray(prob, dtype=float)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    return {
        "Accuracy": accuracy_score(y, pred),
        "Balanced acc.": balanced_accuracy_score(y, pred),
        "Macro-F1": f1_score(y, pred, average="macro", zero_division=0),
        "ROC-AUC": roc_auc_score(y, prob),
        "PR-AUC": average_precision_score(y, prob),
        "Brier": brier_score_loss(y, prob),
        "Log-loss": log_loss(y, np.clip(prob, 1e-6, 1 - 1e-6), labels=[0, 1]),
        "P survived": p[0], "R survived": r[0], "F1 survived": f[0],
        "P died": p[1], "R died": r[1], "F1 died": f[1],
    }


def macro_f1_counts(tp, fp, fn, tn):
    """Vectorised binary Macro-F1 from confusion counts (zero_division -> 0)."""
    tp, fp, fn, tn = (np.asarray(a, dtype=float) for a in (tp, fp, fn, tn))
    d1, d0 = 2 * tp + fp + fn, 2 * tn + fn + fp
    f1 = np.divide(2 * tp, d1, out=np.zeros_like(d1), where=d1 > 0)
    f0 = np.divide(2 * tn, d0, out=np.zeros_like(d0), where=d0 > 0)
    return (f0 + f1) / 2


def threshold_curve(y, prob, thresholds=THRESHOLDS) -> pd.DataFrame:
    """Macro-F1, accuracy, and per-class recall/precision at each candidate threshold."""
    y = np.asarray(y).astype(bool)
    prob = np.asarray(prob, dtype=float)
    pred = prob[None, :] >= np.asarray(thresholds)[:, None]
    tp = (pred & y).sum(1)
    fp = (pred & ~y).sum(1)
    fn = (~pred & y).sum(1)
    tn = (~pred & ~y).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.DataFrame({
            "threshold": thresholds, "Macro-F1": macro_f1_counts(tp, fp, fn, tn),
            "Accuracy": (tp + tn) / len(y), "R died": tp / (tp + fn),
            "P died": np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), np.nan),
            "R survived": tn / (tn + fp)})


def best_threshold(y, prob, thresholds=THRESHOLDS) -> float:
    """Threshold maximising Macro-F1 (ties -> the lowest threshold)."""
    curve = threshold_curve(y, prob, thresholds)
    return float(curve["threshold"].iloc[int(np.argmax(curve["Macro-F1"].to_numpy()))])


class OOFThresholdClassifier(ClassifierMixin, BaseEstimator):
    """Threshold moving without peeking: the cut-off is chosen on out-of-fold probabilities of the
    rows it is fit on (inner stratified CV), then the base model is refit on all of them.

    Inside an outer cross_validate this is a nested estimate, so its CV score is honest.
    """

    def __init__(self, estimator, inner_folds: int = CV_FOLDS, thresholds=None):
        self.estimator = estimator
        self.inner_folds = inner_folds
        self.thresholds = thresholds

    def fit(self, X, y):
        grid = THRESHOLDS if self.thresholds is None else self.thresholds
        inner = StratifiedKFold(self.inner_folds, shuffle=True, random_state=SEED)
        self.oof_prob_ = cross_val_predict(clone(self.estimator), X, y, cv=inner,
                                           method="predict_proba")[:, 1]
        self.threshold_ = best_threshold(y, self.oof_prob_, grid)
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold_).astype(int)


def bootstrap_ci(y, pred, prob, *, B: int = 2000, seed: int = SEED, alpha: float = 0.05) -> dict:
    """Percentile bootstrap CIs for Macro-F1 and ROC-AUC (sampling unit: one patient)."""
    y, pred, prob = np.asarray(y), np.asarray(pred), np.asarray(prob, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(B, len(y)))
    yb, pb = y[idx].astype(bool), pred[idx].astype(bool)
    f1 = macro_f1_counts((pb & yb).sum(1), (pb & ~yb).sum(1), (~pb & yb).sum(1), (~pb & ~yb).sum(1))
    auc = np.array([roc_auc_score(y[i], prob[i]) for i in idx if 0 < y[i].sum() < len(i)])
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {"Macro-F1 CI": tuple(np.percentile(f1, q)), "ROC-AUC CI": tuple(np.percentile(auc, q))}


def bootstrap_weights(n: int, B: int, *, seed: int = SEED, chunk: int = 500):
    """Yield (m x n) count matrices, m <= chunk, B rows in total: entry [b, i] is how often patient i is
    drawn in resample b (resampling n patients with replacement). Reusing the same matrices for every
    model is what makes the bootstrap paired."""
    rng = np.random.default_rng(seed)
    done = 0
    while done < B:
        m = min(chunk, B - done)
        idx = rng.integers(0, n, size=(m, n)) + n * np.arange(m)[:, None]
        yield np.bincount(idx.ravel(), minlength=m * n).reshape(m, n).astype(float)
        done += m


def weighted_macro_f1(W, y, pred):
    """Macro-F1 under each row of a weight matrix W (B x n)."""
    yb, pb = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    return macro_f1_counts(W @ (pb & yb), W @ (pb & ~yb), W @ (~pb & yb), W @ (~pb & ~yb))


def weighted_auc(W, y, score):
    """ROC-AUC under each row of a weight matrix W (B x n); tied scores count 1/2 (Mann-Whitney).
    Equal to roc_auc_score(y, score, sample_weight=W[b]) for every row b."""
    W = np.atleast_2d(np.asarray(W, dtype=float))
    score = np.asarray(score, dtype=float)
    order = np.argsort(score, kind="mergesort")
    s, pos = score[order], np.asarray(y)[order].astype(bool)
    Ws = W[:, order]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]          # one block per distinct score
    P = np.add.reduceat(Ws * pos, starts, axis=1)              # positive weight per distinct score
    N = np.add.reduceat(Ws * ~pos, starts, axis=1)             # negative weight per distinct score
    below = np.cumsum(N, axis=1) - N                           # negative weight strictly below
    den = P.sum(1) * N.sum(1)
    num = (P * (below + 0.5 * N)).sum(1)
    return np.divide(num, den, out=np.full(len(W), np.nan), where=den > 0)


def bootstrap_metrics(y, preds: dict, *, B: int = 10_000, seed: int = SEED) -> dict:
    """Paired bootstrap: Macro-F1 and ROC-AUC of every model on the SAME B resamples of patients.

    preds maps name -> (hard predictions, P(class 1)). Returns name -> {"Macro-F1": (B,), "ROC-AUC": (B,)}.
    A difference between two models is then computed resample by resample (paired by construction).
    """
    y = np.asarray(y)
    out = {k: {"Macro-F1": [], "ROC-AUC": []} for k in preds}
    for W in bootstrap_weights(len(y), B, seed=seed):
        for k, (pred, prob) in preds.items():
            out[k]["Macro-F1"].append(weighted_macro_f1(W, y, pred))
            out[k]["ROC-AUC"].append(weighted_auc(W, y, prob))
    return {k: {m: np.concatenate(v) for m, v in d.items()} for k, d in out.items()}


def corrected_ttest(diffs, n_train: int, n_test: int) -> dict:
    """Nadeau & Bengio (2003) corrected resampled t-test for paired per-fold differences from (repeated)
    k-fold CV. The training sets overlap, so fold scores are correlated; the naive t-test ignores this and
    is far too confident. Variance inflation: 1/J + n_test/n_train, df = J - 1."""
    from scipy import stats

    d = np.asarray(diffs, dtype=float)
    J, mean, var = len(d), d.mean(), d.var(ddof=1)
    out = {"mean diff": mean, "sd diff": np.sqrt(var), "folds": J}
    for key, factor in (("corrected", 1 / J + n_test / n_train), ("naive", 1 / J)):
        se = np.sqrt(factor * var)
        t = mean / se if se > 0 else np.copysign(np.inf, mean)
        out[f"t {key}"] = t
        out[f"p {key}"] = float(2 * stats.t.sf(abs(t), df=J - 1))
    return out


def regression_metrics(y, pred) -> dict:
    """MAE, RMSE (same unit as y), R2, mean residual (y - pred) and the largest absolute error."""
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    e = y - pred
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "R2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)), "mean residual": float(e.mean()),
            "max |error|": float(np.max(np.abs(e)))}


def bootstrap_regression(y, preds: dict, groups, *, B: int = 2000, seed: int = SEED) -> dict:
    """Cluster bootstrap for regression: whole groups (e.g. one composition and all its repeated
    measurements) are resampled with replacement, because rows within a group are not independent.
    Paired across models (same resamples). Returns name -> {"MAE", "RMSE", "R2": arrays of length B}."""
    y = np.asarray(y, dtype=float)
    g = pd.factorize(np.asarray(groups))[0]
    out = {k: {"MAE": [], "RMSE": [], "R2": []} for k in preds}
    errs = {k: y - np.asarray(p, dtype=float) for k, p in preds.items()}
    for Wg in bootstrap_weights(int(g.max()) + 1, B, seed=seed):
        W = Wg[:, g]                                  # every row inherits its group's draw count
        sw = W.sum(1)
        ybar = (W @ y) / sw
        sst = (W * (y[None, :] - ybar[:, None]) ** 2).sum(1)
        for k, e in errs.items():
            sse = W @ e ** 2
            out[k]["MAE"].append((W @ np.abs(e)) / sw)
            out[k]["RMSE"].append(np.sqrt(sse / sw))
            out[k]["R2"].append(1 - sse / sst)
    return {k: {m: np.concatenate(v) for m, v in d.items()} for k, d in out.items()}


def wilson(k, n, z: float = 1.96):
    """Wilson score interval for a binomial proportion k/n."""
    k, n = np.asarray(k, dtype=float), np.asarray(n, dtype=float)
    p = np.divide(k, n, out=np.zeros_like(k), where=n > 0)
    den = 1 + z ** 2 / n
    mid = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return mid - half, mid + half
