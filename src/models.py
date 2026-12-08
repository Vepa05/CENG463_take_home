"""Model factories and search spaces shared by Q2, Q4 and Q5.

Every model is a Pipeline whose first step is the family-specific preprocessor (src.preprocessing),
so tuning, cross-validation and the final refit all relearn preprocessing on training rows only.
A tuned configuration is stored as a plain params dict and rebuilt with `build(name, params)`.
"""
from __future__ import annotations

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import SEED
from src.preprocessing import build_preprocessor


def dummy():
    return Pipeline([("clf", DummyClassifier(strategy="most_frequent"))])


def logistic():
    return Pipeline([("pre", build_preprocessor("linear")), ("clf", LogisticRegression(max_iter=5000))])


def categorical_nb():
    return Pipeline([("pre", build_preprocessor("categorical_nb")), ("clf", CategoricalNB())])


def gaussian_nb():
    return Pipeline([("pre", build_preprocessor("gaussian_nb")), ("clf", GaussianNB())])


def knn():
    return Pipeline([("pre", build_preprocessor("knn")), ("clf", KNeighborsClassifier())])


# Q4 tree family: median imputation + missing indicators, ordinal categories, no scaling.
def decision_tree():
    return Pipeline([("pre", build_preprocessor("tree")), ("clf", DecisionTreeClassifier(random_state=SEED))])


def random_forest():
    # n_jobs=1: GridSearchCV already runs folds in parallel; also keeps timing comparisons fair
    return Pipeline([("pre", build_preprocessor("tree")),
                     ("clf", RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1))])


def adaboost():
    stump = DecisionTreeClassifier(max_depth=1, random_state=SEED)
    return Pipeline([("pre", build_preprocessor("tree")),
                     ("clf", AdaBoostClassifier(estimator=stump, random_state=SEED))])


def gradient_boosting():
    return Pipeline([("pre", build_preprocessor("tree")), ("clf", GradientBoostingClassifier(random_state=SEED))])


FACTORIES = {"Dummy": dummy, "LR": logistic, "CategoricalNB": categorical_nb,
             "GaussianNB": gaussian_nb, "kNN": knn,
             "DT": decision_tree, "RF": random_forest, "AdaBoost": adaboost, "GB": gradient_boosting}

# Q2 search spaces (GridSearchCV, 5-fold stratified CV on TRAIN, refit on Macro-F1).
SEARCH_SPACES = {
    "LR": {
        "clf__C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        "clf__class_weight": [None, "balanced"],
        "pre__num__impute__strategy": ["median", "normal"],
    },
    "CategoricalNB": {
        "clf__alpha": [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0],
        "pre__n_bins": [2, 3, 5, 8, 12, 20],
        "pre__strategy": ["quantile", "uniform"],
    },
    "GaussianNB": {
        "clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-2, 0.03, 0.1, 0.3, 1.0],
        "pre__num__impute__strategy": ["median", "normal"],
    },
    "kNN": {
        "clf__n_neighbors": [1, 3, 5, 9, 15, 25, 41, 61, 101],
        "clf__weights": ["uniform", "distance"],
        "clf__p": [1, 2],
        "pre__num__impute__add_indicator": [True, False],
    },
    # Q4 search spaces (same CV folds, scoring and refit metric as Q2).
    # ccp_alpha range from the cost-complexity pruning path of a fully grown tree on TRAIN
    # (alpha 2e-4 keeps ~600 leaves, 1e-2 leaves 3-5). criterion="log_loss" is scikit-learn's alias of
    # the Shannon-entropy impurity; q4 checks the equivalence with paired runs instead of a third grid slice.
    "DT": {
        "clf__criterion": ["gini", "entropy"],
        "clf__max_depth": [2, 3, 4, 5, 6, 8, 10, 15, None],
        "clf__min_samples_leaf": [1, 5, 10, 25, 50, 100],
        "clf__ccp_alpha": [0.0, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2],
        "clf__class_weight": [None, "balanced"],
    },
    "RF": {
        "clf__max_depth": [4, 6, 8, 12, 20, None],
        "clf__max_features": ["sqrt", 0.33, 0.5, 1.0],
        "clf__min_samples_leaf": [1, 5, 20],
        "clf__class_weight": [None, "balanced_subsample"],
    },
    "AdaBoost": {
        "clf__n_estimators": [50, 100, 200, 400, 800],
        "clf__learning_rate": [0.05, 0.1, 0.3, 0.5, 1.0],
        "clf__estimator__max_depth": [1, 2, 3],
    },
    "GB": {
        "clf__n_estimators": [50, 100, 200, 400, 800],
        "clf__learning_rate": [0.01, 0.05, 0.1, 0.3],
        "clf__max_depth": [1, 2, 3, 4],  # depth 1 added after depth 2 won at the lower edge
        "clf__subsample": [0.8, 1.0],
    },
}

# Settings held fixed during the search (reported next to the search spaces).
FIXED_SETTINGS = {
    "DT": "splitter=best, random_state=463",
    "RF": "n_estimators=200 (studied separately with OOB and staged curves), bootstrap=True",
    "AdaBoost": "base learner: decision tree, SAMME, random_state=463",
    "GB": "loss=log_loss, criterion=friedman_mse, random_state=463",
}


def build(name: str, params: dict | None = None):
    """Fresh, unfitted pipeline for `name` with the given (tuned) parameters."""
    pipe = FACTORIES[name]()
    return pipe.set_params(**(params or {}))


def grid_size(name: str) -> int:
    return int(np.prod([len(v) for v in SEARCH_SPACES[name].values()]))


# ------------------------------------------------------------------ class-imbalance interventions (Q2d)
INTERVENTIONS = ("none", "class weights", "oversample", "undersample", "oof threshold")


def make_variant(name: str, params: dict, intervention: str):
    """Tuned model with exactly one imbalance intervention applied (all others switched off).

    * class weights: LR class_weight='balanced'; CategoricalNB uniform class prior (fit_prior=False)
    * oversample / undersample: imblearn sampler between preprocessing and classifier, so it only
      ever resamples the training rows of the current fold
    * oof threshold: decision threshold chosen on inner out-of-fold probabilities (Macro-F1)
    """
    from imblearn.over_sampling import RandomOverSampler
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.under_sampling import RandomUnderSampler

    from src.config import SEED
    from src.evaluation import OOFThresholdClassifier

    p = dict(params)
    if name == "LR":
        p["clf__class_weight"] = None
    if name == "CategoricalNB":
        p["clf__fit_prior"] = True
    if intervention == "class weights":
        if name == "LR":
            p["clf__class_weight"] = "balanced"
        elif name == "CategoricalNB":
            p["clf__fit_prior"] = False
        else:
            raise ValueError(f"{name} has no class-weight option")
    base = build(name, p)
    if intervention in ("none", "class weights"):
        return base
    if intervention in ("oversample", "undersample"):
        sampler = (RandomOverSampler if intervention == "oversample" else RandomUnderSampler)(random_state=SEED)
        return ImbPipeline([base.steps[0], ("sample", sampler), base.steps[-1]])
    if intervention == "oof threshold":
        return OOFThresholdClassifier(base)
    raise ValueError(intervention)


def make_candidate(spec: dict):
    """Unfitted estimator for one frozen Q5 candidate: tuned params plus its finalized rule.

    spec = {"model": name, "params": {...}, "rule": r}; r is "grid best" (the GridSearchCV winner as is,
    threshold 0.5) or one of INTERVENTIONS (Q2 imbalance variants; "oof threshold" for the Q4 trees).
    """
    rule = spec["rule"]
    if rule == "grid best":
        return build(spec["model"], spec["params"])
    if rule not in INTERVENTIONS:
        raise ValueError(f"unknown rule {rule!r}")
    return make_variant(spec["model"], spec["params"], rule)


def candidate_fingerprint(spec: dict) -> dict:
    """What make_candidate actually builds from a spec: the estimator structure, the effective value of every
    tuned parameter (a rule can override a tuned value: 'oof threshold' switches LR's class weights off), and
    a hash of all simple-valued parameters. Frozen next to the spec, so a later change to the code that
    interprets a spec (or to library defaults) cannot silently alter a frozen candidate."""
    import hashlib
    import json

    from src.evaluation import OOFThresholdClassifier

    est = make_candidate(spec)
    wrapped = isinstance(est, OOFThresholdClassifier)
    pipe = est.estimator if wrapped else est
    structure = " -> ".join(f"{n}: {type(s).__name__}" for n, s in pipe.steps)
    if wrapped:
        structure = f"OOFThresholdClassifier[inner_folds={est.inner_folds}]({structure})"
    full = simple_params(pipe)
    keys = sorted(set(spec["params"]) | {"clf__class_weight", "clf__fit_prior"})
    return {"structure": structure, "effective_params": {k: full[k] for k in keys if k in full},
            "all_params_sha256": hashlib.sha256(json.dumps({"s": structure, "p": full}, sort_keys=True)
                                                .encode()).hexdigest()}


def simple_params(est) -> dict:
    """Every parameter of an estimator (deep) whose value is None, bool, int, float or str, sorted by name;
    NaN becomes "nan" so the dict survives a JSON round trip and compares equal."""
    full = {}
    for k, v in sorted(est.get_params(deep=True).items()):
        if isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, float) and np.isnan(v):
            v = "nan"
        if v is None or isinstance(v, (bool, int, float, str)):
            full[k] = v
    return full


def pipeline_fingerprint(pipe, keys) -> dict:
    """Structure, effective values of `keys` and a hash of all simple parameters of a plain Pipeline
    (used to freeze the Q3 regression candidates)."""
    import hashlib
    import json

    structure = " -> ".join(f"{n}: {type(s).__name__}" for n, s in pipe.steps)
    full = simple_params(pipe)
    return {"structure": structure, "effective_params": {k: full[k] for k in sorted(keys) if k in full},
            "all_params_sha256": hashlib.sha256(json.dumps({"s": structure, "p": full}, sort_keys=True)
                                                .encode()).hexdigest()}


def has_intervention(name: str, intervention: str) -> bool:
    return not (intervention == "class weights" and name not in ("LR", "CategoricalNB"))
