"""End-term step 1: split once, before anything else.

80/20 train/test, stratified by default, seed 558. From the training part a 10% slice (also
stratified) is set aside only to pick the classification threshold; the other 90% is the
training set P that every model and every summary is fitted on. The test set is used only
for scoring.

Feature matrix: the 173 encoded midterm features, minus columns that are exact or near
copies of another column (they make least squares rank-deficient and leverage scores
meaningless):
  - one reference level per one-hot group (the levels of a group sum to 1, like the intercept);
  - one-hot levels with fewer than 10 loans (state IA, ID; purpose "educational");
  - "was missing" flags that differ from an earlier kept flag in fewer than 100 loans
    (whole blocks of credit-bureau fields are missing for the same loans).
Columns are scaled with the mean and standard deviation of P, then an intercept column is added.
"""
import numpy as np
import pandas as pd

from common import DATA, ENCODED, OUT, SEED, save_json

TEST_FRAC, SLICE_FRAC, NEAR_COPY, RARE = 0.20, 0.10, 100, 10
REFERENCE = {  # dropped level of each one-hot group: its most common value
    "purpose": "purpose_debt_consolidation", "home_ownership": "home_ownership_MORTGAGE",
    "addr_state": "addr_state_CA", "verification_status": "verification_status_Not Verified",
}


def stratified_pick(y, frac, rng):
    """Boolean mask choosing `frac` of each class of y at random."""
    pick = np.zeros(len(y), bool)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        pick[rng.choice(idx, int(round(frac * len(idx))), replace=False)] = True
    return pick


df = pd.read_parquet(ENCODED)
y = df["default"].to_numpy(np.float64)
X = df.drop(columns=["id", "default", "split"]).astype(np.float64)
n_encoded = X.shape[1]

dropped = {c: "one-hot reference level" for c in REFERENCE.values()}
for c in [c for c in X if c.startswith(tuple(REFERENCE))]:
    if X[c].sum() < RARE:
        dropped[c] = f"only {int(X[c].sum())} loans: an (almost) all-zero column, nothing to estimate"
kept_flags = []
for c in [c for c in X if c.endswith("_missing")]:
    v = X[c].to_numpy(bool)
    twin = next((k for k in kept_flags if np.sum(v != X[k].to_numpy(bool)) < NEAR_COPY), None)
    if twin:
        dropped[c] = f"copy of {twin} (differs in {int(np.sum(v != X[twin].to_numpy(bool)))} loans)"
    else:
        kept_flags.append(c)
features = [c for c in X if c not in dropped]

rng = np.random.default_rng(SEED)
test = stratified_pick(y, TEST_FRAC, rng)
train_idx = np.flatnonzero(~test)
slice_mask = stratified_pick(y[train_idx], SLICE_FRAC, rng)
fit_idx, val_idx, test_idx = train_idx[~slice_mask], train_idx[slice_mask], np.flatnonzero(test)

M = X[features].to_numpy()
mu, sd = M[fit_idx].mean(0), M[fit_idx].std(0)
sd[sd == 0] = 1.0


def design(idx):
    return np.column_stack([np.ones(len(idx)), (M[idx] - mu) / sd])


A_fit = design(fit_idx)
rank = int(np.linalg.matrix_rank(A_fit[:: 3]))   # every 3rd row: same rank, a third of the work
assert rank == A_fit.shape[1], f"design matrix not full rank: {rank} < {A_fit.shape[1]}"

DATA.mkdir(parents=True, exist_ok=True)
np.savez(DATA / "split.npz", A_fit=A_fit, b_fit=y[fit_idx], A_val=design(val_idx),
         b_val=y[val_idx], A_test=design(test_idx), b_test=y[test_idx],
         names=np.array(["intercept"] + features),
         sub_grade_col=np.array(1 + features.index("sub_grade_num")))

info = {
    "seed": SEED, "rows": len(y), "encoded_features": n_encoded,
    "features_used": len(features), "columns_with_intercept": len(features) + 1, "rank": rank,
    "dropped": dropped,
    "train_rows": len(train_idx), "test_rows": len(test_idx),
    "fit_rows_P": len(fit_idx), "threshold_slice_rows": len(val_idx),
    "default_rate": {"all": y.mean(), "P": y[fit_idx].mean(), "slice": y[val_idx].mean(),
                     "test": y[test_idx].mean()},
}
save_json(info, OUT / "split.json")
print(f"{len(y):,} loans; {n_encoded} encoded features -> {len(features)} used (+ intercept), rank {rank}")
print(f"P = {len(fit_idx):,}  threshold slice = {len(val_idx):,}  test = {len(test_idx):,}")
print("default rate", {k: round(v, 4) for k, v in info["default_rate"].items()})
for c, why in dropped.items():
    print(f"  dropped {c}: {why}")
