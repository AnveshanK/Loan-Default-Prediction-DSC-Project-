"""End-term step 2: the full model and the models we compare it with (slide 2).

Main model: least squares on the 0/1 default, x* = argmin_x sum_i (a_i.x - b_i)^2 over P.
A loan is predicted to default when a_i.x > tau; tau maximises F1 on the threshold slice
and is then kept fixed for every summary model (same model, same settings).

Compared with, on the same split:
  - logistic regression on the same features (logistic loss, fitted by L-BFGS);
  - least squares on the sub-grade alone (does the grade capture all the risk?);
  - always predicting "repaid".
"""
import numpy as np
from scipy.optimize import minimize

from common import DATA, OUT, REPS, Timer, best_threshold, classify_metrics, fit_ls, load_split, save_json

d = load_split()
A, b, Av, bv, At, bt = d["A_fit"], d["b_fit"], d["A_val"], d["b_val"], d["A_test"], d["b_test"]
n, cols = A.shape


def evaluate(name, score_fit, score_val, score_test, seconds, extra=None):
    tau = best_threshold(score_val, bv)
    row = {"model": name, "tau": tau, "train_seconds": seconds,
           "test": classify_metrics(score_test, bt, tau),
           "train": classify_metrics(score_fit, b, tau),
           "test_mse": float(np.mean((score_test - bt) ** 2))}
    row.update(extra or {})
    print(f"{name:28s} tau={tau:.3f}  test acc={row['test']['accuracy']:.4f}  "
          f"F1={row['test']['f1']:.4f}  ({seconds:.2f} s)")
    return row


rows = []

# 1. full least squares: timed REPS times, median reported (this is T_full for Plot 2)
times = []
for _ in range(REPS):
    with Timer() as t:
        x_star = fit_ls(A, b)
    times.append(t.s)
T_full = float(np.median(times))
opt = float(np.sum((A @ x_star - b) ** 2))
np.save(DATA / "x_star.npy", x_star)
ls_row = evaluate("least squares (all features)", A @ x_star, Av @ x_star, At @ x_star, T_full,
                  {"train_seconds_all": times, "opt": opt, "opt_mean": opt / n})
rows.append(ls_row)

# 2. logistic regression, same features: minimise the mean logistic loss
def logit_loss(w):
    z = A @ w
    s = 2 * b - 1                          # labels as -1 / +1
    m = -s * z
    val = np.mean(np.logaddexp(0, m))
    g = A.T @ (-s * (1 / (1 + np.exp(-m)))) / n
    return val, g


with Timer() as t:
    res = minimize(logit_loss, np.zeros(cols), jac=True, method="L-BFGS-B",
                   options={"maxiter": 2000, "gtol": 1e-7})
sig = lambda z: 1 / (1 + np.exp(-z))
rows.append(evaluate("logistic regression", sig(A @ res.x), sig(Av @ res.x), sig(At @ res.x), t.s,
                     {"iterations": int(res.nit), "converged": bool(res.success)}))

# 3. least squares on the sub-grade alone
g = int(d["sub_grade_col"])
with Timer() as t:
    xg = fit_ls(A[:, [0, g]], b)
rows.append(evaluate("least squares (sub-grade only)", A[:, [0, g]] @ xg, Av[:, [0, g]] @ xg,
                     At[:, [0, g]] @ xg, t.s))

# 4. always "repaid"
rows.append({"model": "always repaid", "tau": None, "train_seconds": 0.0,
             "test": classify_metrics(np.zeros(len(bt)), bt, 0.5),
             "train": classify_metrics(np.zeros(n), b, 0.5),
             "test_mse": float(np.mean(bt ** 2))})
print(f"{'always repaid':28s}            test acc={rows[-1]['test']['accuracy']:.4f}  F1=0")

save_json({"n_P": n, "columns": cols, "T_full_seconds": T_full, "models": rows}, OUT / "models.json")
