"""End-term step 3: train the same least-squares model on row summaries of P (Plots 1-5).

For each of 5 repetitions (new seed each time; the split stays fixed) we build sampling
probabilities over the rows of P with four approaches:
  leverage  - leverage scores of D = [A b] from a thin QR (exact least-squares sensitivities)
  row_norm  - length-squared sampling, p_i ~ ||a_i||^2
  coreset   - the guideline recipe: 5 rough fits on 2,000-row uniform samples,
              s_i = max_t [ f_i(x_t)/F(P,x_t) + 1/n ], p_i = s_i / S
  uniform   - p_i = 1/n (the baseline)
then, at every size m, draw m rows i.i.d. with p, weight each draw 1/(m p_i), fit weighted
least squares (y*) and score it. Timings: T_build = computing the probabilities + drawing,
T_train = the weighted fit. The test set is only scored, never sampled or used for scores.
"""
import json

import numpy as np
import pandas as pd

from common import (DATA, METHODS, OUT, REPS, SEED, SIZES, Timer, classify_metrics,
                    coreset_sensitivities, draw, fit_ls, leverage_probs, load_split,
                    row_norm_probs, save_json)

d = load_split()
A, b, At, bt = d["A_fit"], d["b_fit"], d["A_test"], d["b_test"]
n = len(b)
x_star = np.load(DATA / "x_star.npy")
models = json.loads((OUT / "models.json").read_text())
tau = models["models"][0]["tau"]                 # full least-squares threshold, fixed for all
opt = float(np.sum((A @ x_star - b) ** 2))
opt_mean = opt / n
test_gap_full = abs(np.mean((At @ x_star - bt) ** 2) / opt_mean - 1)
x_norm = np.linalg.norm(x_star)

rows, cs_info = [], []
hist_edges = np.logspace(-9, -2, 71)             # bins for s_i / S on a log axis

for rep in range(REPS):
    rng = np.random.default_rng([SEED, rep])
    probs, build_s = {}, {}

    with Timer() as t:
        probs["leverage"] = leverage_probs(A, b)
    build_s["leverage"] = t.s

    with Timer() as t:
        probs["row_norm"] = row_norm_probs(A)
    build_s["row_norm"] = t.s

    with Timer() as t:
        s, rough = coreset_sensitivities(A, b, rng)
        S = float(s.sum())
        probs["coreset"] = s / S
    build_s["coreset"] = t.s

    probs["uniform"] = None
    build_s["uniform"] = 0.0

    q = s / S
    cs_info.append({
        "rep": rep, "alpha_t": [F / opt for F in rough], "alpha_max": max(rough) / opt, "S": S,
        "share_of_S_from_1_over_n": 1.0 / S,
        "s_over_S_quantiles": {str(k): float(np.quantile(q, k)) for k in (0, .01, .25, .5, .75, .99, 1)},
        "s_over_S_hist": np.histogram(q, hist_edges)[0].tolist(),
        "max_over_mean": float(q.max() * n),
        "defaulters_share_of_p": float(q[b == 1].sum()),
        "build_seconds": build_s,
    })
    print(f"rep {rep}: alpha_max={cs_info[-1]['alpha_max']:.3f}  S={S:.3f}  "
          f"build s: " + "  ".join(f"{k}={v:.2f}" for k, v in build_s.items()))

    for m in SIZES:
        for method in METHODS:
            with Timer() as t:
                if method == "uniform":
                    idx = rng.choice(n, size=m, replace=True)
                    w = np.full(m, n / m)
                else:
                    idx, w = draw(probs[method], m, rng)
            T_build = build_s[method] + t.s
            with Timer() as t:
                y = fit_ls(A[idx], b[idx], w)
            T_train = t.s
            met = classify_metrics(At @ y, bt, tau)
            rows.append({
                "rep": rep, "method": method, "m": m, "T_build": T_build, "T_train": T_train,
                "test_accuracy": met["accuracy"], "test_f1": met["f1"],
                "train_gap": np.sum((A @ y - b) ** 2) / opt - 1,
                "test_gap": abs(np.mean((At @ y - bt) ** 2) / opt_mean - 1),
                "param_diff": np.linalg.norm(y - x_star) / x_norm,
                "distinct_rows": len(np.unique(idx)),
            })
    del probs

runs = pd.DataFrame(rows)
runs.to_csv(OUT / "runs.csv", index=False)
save_json({"opt": opt, "opt_mean": opt_mean, "n": n, "tau": tau, "test_gap_full_model": test_gap_full,
           "hist_edges": hist_edges.tolist(), "leverage_total_theory": A.shape[1] + 1,
           "reps": cs_info}, OUT / "coreset.json")

med = runs.groupby(["method", "m"]).median(numeric_only=True)
print(med[["test_f1", "test_accuracy", "train_gap", "test_gap", "param_diff", "T_build", "T_train"]]
      .round(4).to_string())
