# Predicting Loan Default in Peer-to-Peer Lending: Does the Lender's Grade Capture All the Risk?

CSE558 Data Science, Monsoon 2026 (IIIT-Delhi): course project.

**Goal.** Predict whether a Lending Club loan will be repaid or will default (credit-risk scoring),
and understand which loan and borrower characteristics drive that risk.

- **Midterm (this code):** statistical inference with hypothesis tests.
- **End-sem:** scalable classifiers that predict default.

**Angle.** Lending Club grades each loan A–G, and the grade sets the interest rate. We compare
borrowers inside one grade (grade C), so any difference we find is risk the grade did not already
capture.

## Data

Kaggle, "Lending Club" by wordsforthewise, version 3:
<https://www.kaggle.com/datasets/wordsforthewise/lending-club>, downloaded 25 Oct 2026. We use
`accepted_2007_to_2018Q4.csv`: 2,260,701 loans × 151 columns. The data (about 1.7 GB) is not in
this repository; `src/download.py` fetches it.

## How to reproduce

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./run_all.sh     # downloads the data if missing, then runs every step (~1 min, ~3 GB RAM)
```

Every random step uses seed **558**. Two runs give byte-identical `outputs/test_results.json`.

## Pipeline

| Script | Does |
|---|---|
| `src/download.py` | downloads the Kaggle file |
| `src/profile_raw.py` | type, % missing and examples for all 151 raw columns |
| `src/prepare.py` | cleaning, outlier detection, 70/30 exploration/confirmation split, imputation, encoding |
| `src/data_dictionary.py` | type, unit, range and missingness of every kept column |
| `src/eda.py` | descriptive statistics, figures, missing-value checks (**exploration split only**) |
| `src/tests.py` | the hypothesis tests (**confirmation split only**) |

Outputs: `outputs/prep_log.csv` (every cleaning step with its counts and reason),
`outputs/data_dictionary.csv`, `outputs/descriptive_stats.csv`, `outputs/eda_numbers.json`,
`outputs/test_results.json`. The figures and the LaTeX report are in `report/`.

## Results (grade C, confirmation split)

| Problem | Test | Result | Matters? |
|---|---|---|---|
| P1 (primary): do 60-month loans default more than 36-month ones? | two-proportion z-test | +6.0 pp (95% CI 4.6 to 7.4), z = 8.88 | yes (> 2 pp) |
| P2: is default independent of income verification? | χ² test of independence | χ² = 74.7 (2 d.f.); verified +3.6 pp (2.8 to 4.5) | yes (> 2 pp) |
| P3: do defaulters have a higher mean DTI? | F-test, then pooled t-test (Tests 3 and 4) | F = 0.98 (p = 0.31), pool; +1.39 DTI points (1.21 to 1.58), t = 14.6 | no (< 2 points) |
| P4: is default independent of home ownership? | χ² test of independence | χ² = 107.5 (2 d.f.); renters +3.7 pp over mortgage holders (3.0 to 4.4) | yes (> 2 pp) |

These are associations, not causes: borrowers choose the term and where they live, and Lending
Club chose whom to verify.

## End-term: scalable training (`src/endterm/`)

```bash
./run_endterm.sh   # split, models, row summaries, plots (~3 min, ~4 GB RAM); needs data/processed/ from run_all.sh
```

| Script | Does |
|---|---|
| `src/endterm/split.py` | 80/20 train/test split stratified by default (seed 558); 10% of train set aside only to pick the threshold; drops collinear columns (one-hot reference levels, levels with < 10 loans, duplicate "was missing" flags): 143 features + intercept, full rank |
| `src/endterm/models.py` | full least-squares model x* (threshold chosen for F1 on the slice) vs logistic regression, sub-grade-only least squares and "always repaid" |
| `src/endterm/summaries.py` | leverage-score, row-norm, coreset (sensitivity) and uniform row sampling; 7 sizes (500 to 50k) × 5 seeds; weighted least squares on each sample |
| `src/endterm/plots.py` | Plots 1-5, sensitivity histogram, speed-up table, `summary.json` |
| `src/endterm/justify.py` | data checks behind each result (`justify.json`) |

Training set P = 456,141 loans, test = 126,705. Every metric is the median of 5 repetitions;
metrics are identical across re-runs, while timings depend on machine load.

| Model (full training set) | Test accuracy | Test F1 |
|---|---|---|
| least squares, all features | 0.661 | 0.350 |
| logistic regression | 0.670 | 0.350 |
| least squares, sub-grade only | 0.672 | 0.326 |
| always "repaid" | 0.851 | 0 |

At 50,000 rows (11% of P) the coreset keeps test F1 at 0.348 (full: 0.350), its training-loss
gap is about half of uniform sampling's (0.14% vs 0.30%), and its build+train time is several
times below full training. Exact leverage scores need a QR of all of P, which is slower than fitting
the full model.

## Layout

```
src/            analysis scripts (run in the order above, or via run_all.sh)
src/endterm/    end-term scripts (run via run_endterm.sh)
outputs/        logs, data dictionary, descriptive statistics, test results
outputs/endterm/ end-term numbers (runs.csv, summary.json, ...) and figures
report/         LaTeX report (report.tex, report.pdf) and figures
```
