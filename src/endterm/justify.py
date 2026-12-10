"""End-term step 5: data checks behind each result (for the slides' "why").

Reads the split, x*, runs.csv and coreset.json; writes outputs/endterm/justify.json.
Uses the training set P for every sampling-related check; the test set only for scoring.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import (DATA, ENCODED, OUT, ROUGH_SIZE, SEED, SIZES, coreset_sensitivities, draw,
                    fit_ls, leverage_probs, load_split, row_norm_probs, save_json)

d = load_split()
A, b, At, bt = d["A_fit"], d["b_fit"], d["A_test"], d["b_test"]
names = list(d["names"])
n, cols = A.shape
x_star = np.load(DATA / "x_star.npy")
runs = pd.read_csv(OUT / "runs.csv")
med = runs.groupby(["method", "m"]).median(numeric_only=True)
J = {}

# --- slide 1: why not a time split ----------------------------------------------------------
raw = pd.read_parquet(ENCODED, columns=["term", "issue_year", "default"])
J["term_by_issue_year"] = {int(y): {str(int(t)): int(c) for t, c in g["term"].value_counts().items()}
                           for y, g in raw.groupby("issue_year")}

# --- slide 2: how good is the full model, and is the ceiling the data or the model? ----------
def auc(s, y):
    r = rankdata(s)
    n1 = y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


s_test = At @ x_star
g = int(d["sub_grade_col"])
edges = np.quantile(s_test, np.linspace(0, 1, 11))
dec = np.clip(np.searchsorted(edges, s_test, side="right") - 1, 0, 9)
J["model"] = {
    "base_rate_test": float(bt.mean()),
    "auc_least_squares": auc(s_test, bt), "auc_sub_grade_only": auc(At[:, g], bt),
    "default_rate_by_risk_decile": [float(bt[dec == k].mean()) for k in range(10)],
    "corr_pairs_above_0.9": [],
}
C = np.corrcoef(A[::5, 1:], rowvar=False)
iu = np.triu_indices_from(C, 1)
for i, j in zip(*iu):
    if abs(C[i, j]) > 0.9:
        J["model"]["corr_pairs_above_0.9"].append([names[i + 1], names[j + 1], round(float(C[i, j]), 3)])
sv = np.linalg.svd(A[::5], compute_uv=False)
J["model"]["condition_number_of_A"] = float(sv[0] / sv[-1])

# --- slides 3, 5: what each sampling distribution looks like on P -------------------------
r = A @ x_star - b
opt = float(r @ r)
lev = leverage_probs(A, b)
rn = row_norm_probs(A)
rng = np.random.default_rng([SEED, 0])
s, rough = coreset_sensitivities(A, b, rng)
cs = s / s.sum()


def describe(p):
    srt = np.sort(p)[::-1]
    return {"max_over_uniform": float(p.max() * n), "min_over_uniform": float(p.min() * n),
            "share_of_rows_above_2x_uniform": float(np.mean(p > 2 / n)),
            "mass_in_top_1pct_rows": float(srt[: n // 100].sum()),
            "mass_on_defaulters": float(p[b == 1].sum()),
            "expected_defaulters_in_m_5000": float(5000 * p[b == 1].sum())}


J["sampling"] = {"n_P": n, "columns": cols, "uniform": {"mass_on_defaulters": float(b.mean())},
                 "leverage": describe(lev), "row_norm": describe(rn), "coreset": describe(cs)}
J["sampling"]["defaulters_share_of_opt"] = float(np.sum(r[b == 1] ** 2) / opt)
J["sampling"]["mean_sq_residual"] = {"defaulters": float(np.mean(r[b == 1] ** 2)),
                                     "repayers": float(np.mean(r[b == 0] ** 2))}
J["sampling"]["coreset_median_s_over_S"] = {"defaulters": float(np.median(cs[b == 1])),
                                            "repayers": float(np.median(cs[b == 0]))}
# where the row-norm mass goes: rare one-hot columns have huge scaled values
top = np.argsort(rn)[::-1][: n // 100]
big_col = np.argmax(np.abs(A[top, 1:]), axis=1) + 1
J["sampling"]["row_norm_top1pct_largest_feature"] = (
    pd.Series([names[k] for k in big_col]).value_counts().head(8).to_dict())
J["sampling"]["corr_leverage_vs_coreset"] = float(np.corrcoef(lev, cs)[0, 1])

# --- small m: does the sample even see every column? ----------------------------------------
probs = {"leverage": lev, "row_norm": rn, "coreset": cs, "uniform": np.full(n, 1 / n)}
J["small_m_rank"] = {}
for m in [500, 1000, 2000]:
    J["small_m_rank"][m] = {}
    for meth, p in probs.items():
        ranks, zero_cols = [], []
        for rep in range(5):
            idx, _ = draw(p, m, np.random.default_rng([SEED, 100 + rep]))
            sub = A[idx]
            ranks.append(int(np.linalg.matrix_rank(sub)))
            zero_cols.append(int(np.sum(np.ptp(sub, axis=0)[1:] == 0)))
        J["small_m_rank"][m][meth] = {"median_rank": float(np.median(ranks)),
                                      "median_constant_columns": float(np.median(zero_cols))}

# --- Plot 3 vs Plot 5: exact identity F(y)/opt - 1 = ||A(y - x*)||^2 / opt --------------------
idx = np.random.default_rng([SEED, 7]).choice(n, 5000)
y = fit_ls(A[idx], b[idx])
lhs = float(np.sum((A @ y - b) ** 2) / opt - 1)
rhs = float(np.sum((A @ (y - x_star)) ** 2) / opt)
J["pythagoras_check"] = {"gap": lhs, "norm_form": rhs}

# --- Plot 4: noise floor of the test gap ------------------------------------------------------
rt2 = (At @ x_star - bt) ** 2
J["test_gap_floor"] = {"full_model_test_gap": float(abs(rt2.mean() / (opt / n) - 1)),
                       "one_standard_error": float(rt2.std() / np.sqrt(len(rt2)) / (opt / n))}

# --- conclusion: how often the coreset beats uniform, and the "rows saved" -------------------
piv = runs.pivot_table(index=["rep", "m"], columns="method", values=["train_gap", "test_f1"])
J["coreset_vs_uniform"] = {}
for m in SIZES:
    sub = piv.xs(m, level="m")
    J["coreset_vs_uniform"][m] = {
        "reps_coreset_lower_train_gap": int((sub[("train_gap", "coreset")] < sub[("train_gap", "uniform")]).sum()),
        "reps_coreset_higher_f1": int((sub[("test_f1", "coreset")] > sub[("test_f1", "uniform")]).sum()),
        "median_f1_diff": float(med.loc[("coreset", m), "test_f1"] - med.loc[("uniform", m), "test_f1"]),
        "gap_ratio_uniform_over_coreset": float(med.loc[("uniform", m), "train_gap"] / med.loc[("coreset", m), "train_gap"]),
    }
# rows uniform needs to match the coreset's gap (log-log interpolation of uniform's medians)
u = med.loc["uniform"]["train_gap"]
lm, lg = np.log(u.index.values.astype(float)), np.log(u.values)
J["uniform_rows_needed_for_coreset_gap"] = {}
for m in [5_000, 10_000, 20_000]:
    target = np.log(med.loc[("coreset", m), "train_gap"])
    k = np.polyfit(lm[-4:], lg[-4:], 1)
    J["uniform_rows_needed_for_coreset_gap"][m] = float(np.exp((target - k[1]) / k[0]))

# --- timing: why leverage is slow ------------------------------------------------------------
J["timing"] = {"flops_lstsq_or_qr_order": f"n*d^2 = {n}*{cols+1}^2 = {n*(cols+1)**2:.2e}",
               "flops_one_pass_order": f"n*d = {n*cols:.2e}",
               "coreset_build_passes": "5 rough fits on 2,000 rows + 5 residual passes over P",
               "build_seconds_by_rep": [r["build_seconds"] for r in
                                        json.loads((OUT / "coreset.json").read_text())["reps"]]}

save_json(J, OUT / "justify.json")
print(json.dumps(J, indent=1, default=float)[:20000])
