"""Shared pieces for the end-term scripts: paths, the least-squares model, metrics and samplers."""
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ENCODED = ROOT / "data/processed/loans_encoded.parquet"
DATA = ROOT / "data/endterm"          # split matrices (not in git: rebuilt by split.py)
OUT = ROOT / "outputs/endterm"        # numbers and figures
SEED = 558
SIZES = [500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000]
REPS = 5
ROUGH_SIZE = 2_000                    # rows in each cheap uniform-sample fit (coreset step 1)
METHODS = ["leverage", "row_norm", "coreset", "uniform"]


def load_split():
    """Training set P (fit), threshold slice (val) and test set, already scaled, intercept first."""
    z = np.load(DATA / "split.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


# --- the model: least squares, weighted when the rows were sampled unequally ---------------
def fit_ls(A, b, w=None):
    """argmin_x sum_i w_i (a_i.x - b_i)^2, solved by numpy's SVD-based lstsq."""
    if w is not None:
        r = np.sqrt(w)
        A, b = A * r[:, None], b * r
    return np.linalg.lstsq(A, b, rcond=None)[0]


def loss(A, b, x):
    """F(P, 1, x): the summed squared error over the rows of A."""
    r = A @ x - b
    return float(r @ r)


def classify_metrics(score, b, tau):
    """Accuracy, F1, precision and recall for 'default' (b = 1), predicting default when score > tau."""
    pred = score > tau
    tp = int(np.sum(pred & (b == 1)))
    fp = int(np.sum(pred & (b == 0)))
    fn = int(np.sum(~pred & (b == 1)))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": float(np.mean(pred == (b == 1))), "f1": f1, "precision": prec, "recall": rec}


def best_threshold(score, b):
    """Threshold that maximises F1 on the threshold slice (a grid of 199 score quantiles)."""
    grid = np.quantile(score, np.linspace(0.005, 0.995, 199))
    f1 = [classify_metrics(score, b, t)["f1"] for t in grid]
    return float(grid[int(np.argmax(f1))])


# --- sampling scores: each returns probabilities p (sum 1) over the rows of P ----------------
def leverage_probs(A, b):
    """Leverage scores of D = [A b] from a thin QR: row lengths of Q, divided by rank(D)."""
    Q, _ = np.linalg.qr(np.column_stack([A, b]), mode="reduced")
    lev = np.einsum("ij,ij->i", Q, Q)
    return lev / lev.sum()


def row_norm_probs(A):
    """Length-squared sampling: p_i proportional to ||a_i||^2."""
    sq = np.einsum("ij,ij->i", A, A)
    return sq / sq.sum()


def coreset_sensitivities(A, b, rng):
    """Guideline recipe, steps 1-2: five rough fits on small uniform samples, then
    s_i = max_t [ f_i(x_t) / F(P, x_t) + 1/n ]  (no clusters, so |G_i,t| = n)."""
    n = len(b)
    s = np.zeros(n)
    rough_losses = []
    for _ in range(5):
        idx = rng.choice(n, ROUGH_SIZE, replace=True)
        x_t = fit_ls(A[idx], b[idx])
        f = (A @ x_t - b) ** 2
        F = f.sum()
        rough_losses.append(float(F))
        np.maximum(s, f / F + 1.0 / n, out=s)
    return s, rough_losses


def draw(p, m, rng):
    """m i.i.d. draws with probabilities p; weight 1/(m p_i) per draw (unbiased for any sum)."""
    idx = rng.choice(len(p), size=m, replace=True, p=p)
    return idx, 1.0 / (m * p[idx])


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.s = time.perf_counter() - self.t0
