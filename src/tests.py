"""Hypothesis tests, on the CONFIRMATION split only, all within grade C.
  Test 1 (P1)  two-proportion z-test with pooled rate: 60- vs 36-month loans
  Test 2 (P2)  chi-square test of independence: verification status x default
  Test 3 (P3)  F-test for two variances: DTI spread of defaulters vs repayers
  Test 4 (P3)  two-sample t-test (pooled if Test 3 does not reject): mean DTI
  Test 5 (P4)  chi-square test of independence: home ownership x default
Confidence intervals: estimate +/- critical value x standard error.
Hypotheses, alpha, sides and smallest meaningful differences are fixed in SPEC below.
Also repeats each comparison in every grade (by_grade), to check grade C is typical.
Writes outputs/test_results.json."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
GRADE = "C"
ALPHA = 0.05
Z95 = stats.norm.ppf(0.975)  # 1.96, for two-sided 95% intervals
Z90 = stats.norm.ppf(0.95)   # 1.645, for one-sided 95% bounds
Z_BONF3 = stats.norm.ppf(1 - 0.05 / 6)  # 2.394: 95% family-wise over 3 pairwise comparisons

SPEC = {
    "T1": {"H0": "p60 - p36 <= 0", "H1": "p60 - p36 > 0", "side": "one-sided (right)",
           "test": "two-proportion z-test", "mid": "2 percentage points"},
    "T2": {"H0": "default is independent of verification status",
           "H1": "default depends on verification status", "side": "right tail of chi-square",
           "test": "chi-square test of independence", "mid": "2 percentage points between groups"},
    "T3": {"H0": "sigma1^2 = sigma2^2", "H1": "sigma1^2 != sigma2^2", "side": "two-sided",
           "test": "F-test for two variances", "mid": "variance ratio outside 0.8-1.25"},
    "T4": {"H0": "mu_default - mu_paid <= 0", "H1": "mu_default - mu_paid > 0",
           "side": "one-sided (right)", "test": "two-sample t-test", "mid": "2 DTI points"},
    "T5": {"H0": "default is independent of home ownership",
           "H1": "default depends on home ownership", "side": "right tail of chi-square",
           "test": "chi-square test of independence", "mid": "2 percentage points between groups"},
}
res = {"spec": SPEC, "alpha": ALPHA, "grade": GRADE}

df = pd.read_parquet(ROOT / "data/processed/loans_clean.parquet",
                     columns=["grade", "default", "term", "issue_year", "verification_status",
                              "dti", "home_ownership", "split"])
conf = df[df["split"] == "confirmation"]
cf = conf[conf["grade"] == GRADE].copy()
res["n_grade_confirmation"] = len(cf)


def two_prop_ci(a, b, z=Z95):
    """Difference of two default rates, with its unpooled interval (95% by default)."""
    p1, p2, n1, n2 = a.mean(), b.mean(), len(a), len(b)
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return p1 - p2, [p1 - p2 - z * se, p1 - p2 + z * se]


def chi2_independence(data, col, order):
    """Chi-square test of independence between `col` and default, from its formula."""
    obs = pd.crosstab(data[col], data["default"]).reindex(order)[[1, 0]]
    O = obs.to_numpy()
    E = O.sum(axis=1, keepdims=True) * O.sum(axis=0, keepdims=True) / O.sum()
    chi2 = float(((O - E) ** 2 / E).sum())
    dof = (O.shape[0] - 1) * (O.shape[1] - 1)
    assert np.isclose(chi2, stats.chi2_contingency(O, correction=False)[0])
    return {
        "observed": {k: [int(a), int(b)] for k, (a, b) in zip(order, O)},
        "expected": {k: [float(a), float(b)] for k, (a, b) in zip(order, E)},
        "n_by_group": obs.sum(axis=1).astype(int).to_dict(),
        "rates": (obs[1] / obs.sum(axis=1)).to_dict(),
        "chi2": chi2, "df": dof, "chi2_crit": stats.chi2.ppf(1 - ALPHA, dof),
        "p_value": stats.chi2.sf(chi2, dof), "reject": bool(chi2 > stats.chi2.ppf(1 - ALPHA, dof)),
        "min_expected": float(E.min()),
    }


def pooled_z(a, b):
    n1, x1, n2, x2 = len(a), a.sum(), len(b), b.sum()
    pool = (x1 + x2) / (n1 + n2)
    return (x1 / n1 - x2 / n2) / np.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))


# ============ Test 1: two-proportion z-test, 60 vs 36 months (loans issued 2012-2013) ============
t1 = cf[cf["issue_year"] <= 2013]
g60, g36 = t1.loc[t1["term"] == 60, "default"], t1.loc[t1["term"] == 36, "default"]
n1, x1, n2, x2 = len(g60), int(g60.sum()), len(g36), int(g36.sum())
p1, p2 = x1 / n1, x2 / n2
p_pool = (x1 + x2) / (n1 + n2)
se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
z = (p1 - p2) / se_pool
d, ci = two_prop_ci(g60, g36)
chi2_2x2 = stats.chi2_contingency([[x1, n1 - x1], [x2, n2 - x2]], correction=False)
res["T1"] = {
    "n60": n1, "x60": x1, "n36": n2, "x36": x2, "p60": p1, "p36": p2, "p_pooled": p_pool,
    "diff": d, "se_pooled": se_pool, "z": z, "z_crit": stats.norm.ppf(1 - ALPHA),
    "p_value": stats.norm.sf(z), "reject": bool(z > stats.norm.ppf(1 - ALPHA)), "ci95": ci,
    "lower_bound_95_one_sided": d - Z90 * (ci[1] - ci[0]) / (2 * Z95),
    "min_successes_failures": int(min(x1, n1 - x1, x2, n2 - x2)),
    "alt_chi2_2x2": float(chi2_2x2[0]), "alt_chi2_p": float(chi2_2x2[1]),
    "alt_z_unpooled": d / ((ci[1] - ci[0]) / (2 * Z95)),
}

# ============ Test 2: chi-square independence, verification x default ============
order = ["Not Verified", "Source Verified", "Verified"]
r2 = chi2_independence(cf, "verification_status", order)
ver = cf.loc[cf["verification_status"] == "Verified", "default"]
nv = cf.loc[cf["verification_status"] == "Not Verified", "default"]
src = cf.loc[cf["verification_status"] == "Source Verified", "default"]
r2["diff_verified_minus_not"], r2["ci95"] = two_prop_ci(ver, nv)
r2["diff_source_minus_verified"] = src.mean() - ver.mean()
r2["bonferroni_ci_verified_minus_not"] = two_prop_ci(ver, nv, Z_BONF3)[1]
r2["bonferroni_ci_source_minus_not"] = two_prop_ci(src, nv, Z_BONF3)[1]
r2["bonferroni_ci_verified_minus_source"] = two_prop_ci(ver, src, Z_BONF3)[1]
r2["alt_z_verified_vs_not"] = pooled_z(ver, nv)
res["T2"] = r2

# ============ Test 3: F-test for two variances, DTI of defaulters vs repayers ============
d1 = cf.loc[cf["default"] == 1, "dti"].to_numpy()
d0 = cf.loc[cf["default"] == 0, "dti"].to_numpy()
n1, n0 = len(d1), len(d0)
s1, s0 = d1.var(ddof=1), d0.var(ddof=1)
F = s1 / s0
dfn, dfd = n1 - 1, n0 - 1
F_lo, F_hi = stats.f.ppf(ALPHA / 2, dfn, dfd), stats.f.ppf(1 - ALPHA / 2, dfn, dfd)
res["T3"] = {
    "n_default": n1, "n_paid": n0, "var_default": s1, "var_paid": s0,
    "sd_default": np.sqrt(s1), "sd_paid": np.sqrt(s0), "F": F, "df": [dfn, dfd],
    "crit": [F_lo, F_hi], "p_value": 2 * min(stats.f.cdf(F, dfn, dfd), stats.f.sf(F, dfn, dfd)),
    "reject": bool(F < F_lo or F > F_hi), "ratio_ci95": [F / F_hi, F / F_lo],
    "alt_levene": dict(zip(["W", "p"], map(float, stats.levene(d1, d0, center="mean")))),
    "alt_brown_forsythe": dict(zip(["W", "p"], map(float, stats.levene(d1, d0, center="median")))),
    "alt_bartlett": dict(zip(["T", "p"], map(float, stats.bartlett(d1, d0)))),
}

# ============ Test 4: two-sample t-test on mean DTI (pooled: Test 3 did not reject) ============
m1, m0 = d1.mean(), d0.mean()
sp2 = ((n1 - 1) * s1 + (n0 - 1) * s0) / (n1 + n0 - 2)
se_p = np.sqrt(sp2 * (1 / n1 + 1 / n0))
t_pool = (m1 - m0) / se_p
df_pool = n1 + n0 - 2
tc2 = stats.t.ppf(0.975, df_pool)
welch = stats.ttest_ind(d1, d0, equal_var=False, alternative="greater")
r = stats.pearsonr(cf["dti"], cf["default"]).statistic
res["T4"] = {
    "mean_default": m1, "mean_paid": m0, "diff": m1 - m0, "pooled_var": sp2, "se": se_p,
    "t": t_pool, "df": df_pool, "t_crit": stats.t.ppf(1 - ALPHA, df_pool),
    "p_value": stats.t.sf(t_pool, df_pool), "reject": bool(t_pool > stats.t.ppf(1 - ALPHA, df_pool)),
    "ci95": [m1 - m0 - tc2 * se_p, m1 - m0 + tc2 * se_p],
    "lower_bound_95_one_sided": m1 - m0 - stats.t.ppf(0.95, df_pool) * se_p,
    "alt_welch_t": float(welch.statistic), "alt_welch_df": float(welch.df),
    "alt_corr_r": float(r), "alt_corr_t": float(r * np.sqrt(len(cf) - 2) / np.sqrt(1 - r ** 2)),
    "alt_z_two_means": float((m1 - m0) / np.sqrt(s1 / n1 + s0 / n0)),
}

# ============ Test 5: chi-square independence, home ownership x default ============
home = cf[cf["home_ownership"].isin(["MORTGAGE", "OWN", "RENT"])]
r5 = chi2_independence(home, "home_ownership", ["MORTGAGE", "OWN", "RENT"])
r5["n_other_dropped"] = int(len(cf) - len(home))
rent = home.loc[home["home_ownership"] == "RENT", "default"]
mort = home.loc[home["home_ownership"] == "MORTGAGE", "default"]
own = home.loc[home["home_ownership"] == "OWN", "default"]
r5["diff_rent_minus_mortgage"], r5["ci95"] = two_prop_ci(rent, mort)
r5["diff_own_minus_mortgage"], r5["ci95_own"] = two_prop_ci(own, mort)
r5["alt_z_rent_vs_mortgage"] = pooled_z(rent, mort)
r5["bonferroni_ci_rent_minus_mortgage"] = two_prop_ci(rent, mort, Z_BONF3)[1]
r5["bonferroni_ci_own_minus_mortgage"] = two_prop_ci(own, mort, Z_BONF3)[1]
r5["bonferroni_ci_rent_minus_own"] = two_prop_ci(rent, own, Z_BONF3)[1]
res["T5"] = r5

# ============ Tests 2-5 on 36-month loans only ============
# 60-month loans are in the data only for 2012-2013 (later ones had not finished), while
# 36-month loans cover 2012-2015, and verification and home ownership are linked to the term.
# 36-month loans are fully observed in every year, so this check removes that imbalance.
m36 = cf[cf["term"] == 36]
v36 = lambda k: m36.loc[m36["verification_status"] == k, "default"]
h36 = lambda k: m36.loc[m36["home_ownership"] == k, "default"]
a36, b36 = m36.loc[m36["default"] == 1, "dti"], m36.loc[m36["default"] == 0, "dti"]
se36 = np.sqrt(a36.var() / len(a36) + b36.var() / len(b36))
c13 = cf[cf["issue_year"] <= 2013]
res["check_36_month_only"] = {
    "share_60m_by_verification_2012_13": c13.groupby("verification_status")["term"]
                                          .apply(lambda s: (s == 60).mean()).to_dict(),
    "n": len(m36),
    "verified_minus_not": two_prop_ci(v36("Verified"), v36("Not Verified"))[0],
    "verified_minus_not_bonferroni_ci": two_prop_ci(v36("Verified"), v36("Not Verified"), Z_BONF3)[1],
    "rent_minus_mortgage": two_prop_ci(h36("RENT"), h36("MORTGAGE"))[0],
    "rent_minus_mortgage_bonferroni_ci": two_prop_ci(h36("RENT"), h36("MORTGAGE"), Z_BONF3)[1],
    "dti_diff": a36.mean() - b36.mean(),
    "dti_ci95": [a36.mean() - b36.mean() - Z95 * se36, a36.mean() - b36.mean() + Z95 * se36],
}

# ============ the same comparisons in every grade (is grade C typical?) ============
by_grade = {}
for g, x in conf.groupby("grade"):
    t = x[x["issue_year"] <= 2013]
    row = {}
    for name, a, b in (
            ("term", t.loc[t["term"] == 60, "default"], t.loc[t["term"] == 36, "default"]),
            ("verified", x.loc[x["verification_status"] == "Verified", "default"],
             x.loc[x["verification_status"] == "Not Verified", "default"]),
            ("rent", x.loc[x["home_ownership"] == "RENT", "default"],
             x.loc[x["home_ownership"] == "MORTGAGE", "default"])):
        if min(len(a), len(b)) >= 30:
            dd, cc = two_prop_ci(a, b)
            row[name] = {"diff": dd, "ci95": cc, "n": [len(a), len(b)]}
    a, b = x.loc[x["default"] == 1, "dti"], x.loc[x["default"] == 0, "dti"]
    se = np.sqrt(a.var() / len(a) + b.var() / len(b))
    row["dti"] = {"diff": a.mean() - b.mean(),
                  "ci95": [a.mean() - b.mean() - Z95 * se, a.mean() - b.mean() + Z95 * se]}
    by_grade[g] = row
res["by_grade"] = by_grade

(ROOT / "outputs/test_results.json").write_text(json.dumps(res, indent=2, default=float))
for k in ("T1", "T2", "T3", "T4", "T5"):
    print(k, json.dumps({kk: vv for kk, vv in res[k].items()
                         if kk not in ("observed", "expected")}, default=float))
