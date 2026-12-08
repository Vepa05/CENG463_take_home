# CENG 463 Take-Home Midterm

Leakage-safe prediction of in-hospital death (SUPPORT2, Questions 1, 2, 4 and 5) and of
superconducting critical temperature (Superconductivity, Question 3). The report is
`report/main.pdf`; its source is `report/main.tex` and `report/sections/`.

## Data

Both datasets come from the UCI Machine Learning Repository and are not stored in this repository:

| question | dataset | UCI id | target |
|---|---|---|---|
| Q1, Q2, Q4, Q5 | SUPPORT2 | 880 | `hospdead` (binary) |
| Q3 | Superconductivity | 464 | `critical_temp` in K |

`python -m src.data` downloads them into `data/raw/` and stops if a file's sha256 differs from
the value pinned in `src/config.py`. The fixed train/validation/test assignment of every row
(60/20/20, seed 463) is saved in `data/splits/`.

## Reproducing the results

Python 3.12 on Windows (PowerShell); on Linux or macOS activate the venv with
`source .venv/bin/activate`. Run everything from the repository root, in this order:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.data                 # optional: download and hash-check both datasets
python -m src.q1_data_leakage      # audit and leakage study; writes data/splits/*.csv
python -m src.q2_classifiers
python -m src.q3_regression        # writes results/q3_frozen.json
python -m src.q3_final_test        # the single Superconductivity TEST evaluation
python -m src.q4_trees_ensembles
python -m src.q5_selection         # writes results/frozen_selection.json
python -m src.final_test           # the single SUPPORT2 TEST evaluation
python -m src.q5_posthoc_indicators  # post-hoc LR diagnostic (TRAIN/VAL only, not used for selection)

python -m pytest                   # leakage, lock and metric tests
python -m src.report_assets        # writes report/generated/ (every number and table)
cd report
tectonic -X compile main.tex       # or: pdflatex main.tex, twice
```

The whole pipeline runs on a laptop CPU; Section 4 of the report lists the hardware and the wall
time of each script.

### Test-set locks

`results/test_lock.json` and `results/q3_test_lock.json` record the sha256 of the frozen
selection that each test set was first evaluated for. A final-test script reruns only if the
frozen file is byte-identical, and then must reproduce the same TEST numbers. If a rerun of
`q5_selection` or `q3_regression` produces a different frozen file, the final-test script
refuses to run, because the selection would no longer be the one fixed before TEST was read.

Times measured on the clock (fit, inference and run times, and the cost criteria of the Q5
decision table built on them) vary between runs; every metric, interval and TEST result is
deterministic given the seed and the package versions in `requirements.txt`.

## Layout

| path | contents |
|---|---|
| `src/config.py`, `src/data.py` | seed, paths, split fractions, dataset URLs and hashes; download and hash check |
| `src/support2.py`, `src/superconductivity.py` | cleaning, the saved splits, and the only loaders of TEST |
| `src/preprocessing.py`, `src/models.py` | per-family preprocessing pipelines and model factories |
| `src/evaluation.py`, `src/reporting.py` | CV object, metrics, threshold rule; figure and table writers |
| `src/q1_*.py` … `src/q5_*.py` | one script per question |
| `src/q3_final_test.py`, `src/final_test.py` | the single TEST evaluations |
| `src/q5_posthoc_indicators.py` | post-hoc diagnostic: logistic regression with unscaled missing-value indicators (TRAIN/VAL only, not used for selection) |
| `src/report_assets.py` | writes `report/generated/` from the saved results |
| `tests/` | unit tests (pytest) |
| `results/` | `*_summary.json`, `tables/` (CSV and LaTeX), `figures/` (PDF and PNG), run logs, frozen files, test locks, `environment.json` |
| `report/` | LaTeX source, generated tables and numbers, compiled PDF |

