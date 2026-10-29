"""Step 2-3 of the midterm: prepare the Lending Club accepted-loans file.

Reads the raw CSV in chunks, applies each cleaning step with a logged row/column count,
splits into exploration / confirmation sets (seed 558) BEFORE any imputation or EDA,
and writes:
  data/processed/loans_clean.parquet    cleaned, human-readable, with a `split` column
  data/processed/loans_encoded.parquet  encoded, model-ready (ordinal -> integers, nominal -> one-hot)
  outputs/prep_log.csv                  one row per step: rows/cols before and after, reason
  outputs/data_dictionary.csv           type, unit, range, missingness for every kept column
  outputs/before_after.json             headline before/after numbers for the report
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/accepted_2007_to_2018q4.csv/accepted_2007_to_2018Q4.csv"
PROC = ROOT / "data/processed"
OUT = ROOT / "outputs"
SEED = 558
CONFIRM_FRAC = 0.30
DATA_END = pd.Timestamp("2018-12-31")   # last quarter in the file is 2018Q4
COHORT_START = pd.Timestamp("2012-01-01")

# --- columns dropped, grouped by reason -------------------------------------------------
LEAKAGE = [  # only known after the loan was issued: would leak the outcome
    "out_prncp", "out_prncp_inv", "total_pymnt", "total_pymnt_inv", "total_rec_prncp",
    "total_rec_int", "total_rec_late_fee", "recoveries", "collection_recovery_fee",
    "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d", "last_credit_pull_d",
    "last_fico_range_high", "last_fico_range_low", "pymnt_plan", "hardship_flag",
    "hardship_type", "hardship_reason", "hardship_status", "deferral_term", "hardship_amount",
    "hardship_start_date", "hardship_end_date", "payment_plan_start_date", "hardship_length",
    "hardship_dpd", "hardship_loan_status", "orig_projected_additional_accrued_interest",
    "hardship_payoff_balance_amount", "hardship_last_payment_amount", "debt_settlement_flag",
    "debt_settlement_flag_date", "settlement_status", "settlement_date", "settlement_amount",
    "settlement_percentage", "settlement_term",
]
IDS_TEXT = [  # identifiers and free text: no signal for tests/encoding, or unusable cardinality
    "member_id", "url", "desc", "title", "emp_title", "zip_code",
]
REDUNDANT = [  # near-copies of kept columns
    "funded_amnt", "funded_amnt_inv",     # equal to loan_amnt for almost every loan
    "fico_range_high",                    # always fico_range_low + 4; replaced by midpoint
]
# "months since <event>": missing means the event never happened, not that it is unknown
MTHS_SINCE_EVENT = [
    "mths_since_last_delinq", "mths_since_last_record", "mths_since_last_major_derog",
    "mths_since_recent_bc_dlq", "mths_since_recent_revol_delinq",
]
WINSORIZE = ["annual_inc", "revol_bal", "revol_util", "tot_cur_bal", "total_rev_hi_lim",
             "avg_cur_bal", "tot_hi_cred_lim", "total_bal_ex_mort", "total_bc_limit",
             "total_il_high_credit_limit", "bc_open_to_buy", "tot_coll_amt", "delinq_amnt"]
ORDINAL = ["grade", "sub_grade"]   # replaced by integer ranks, never one-hot (order matters)
ONE_HOT = ["purpose", "home_ownership", "addr_state",
           "verification_status"]

log = []


def step(name, df_before_shape, df_after_shape, reason):
    log.append({"step": name, "rows_before": df_before_shape[0], "rows_after": df_after_shape[0],
                "cols_before": df_before_shape[1], "cols_after": df_after_shape[1],
                "reason": reason})
    print(f"{name:<38} rows {df_before_shape[0]:>9,} -> {df_after_shape[0]:>9,}   "
          f"cols {df_before_shape[1]:>3} -> {df_after_shape[1]:>3}")


def months_between(later, earlier):
    return (later.dt.year - earlier.dt.year) * 12 + (later.dt.month - earlier.dt.month)


# --- 0. raw file: read in chunks, keeping only rows that can enter the cohort ------------
raw_rows, raw_missing_cells, raw_cols, junk_rows, pre2012, not_matured = 0, 0, None, 0, 0, 0
not_matured_finished = 0  # dropped although already Fully Paid / Charged Off
raw_status = pd.Series(dtype=float)
all_ids, kept = [], []
for chunk in pd.read_csv(RAW, chunksize=250_000, low_memory=False):
    raw_rows += len(chunk)
    raw_cols = chunk.shape[1]
    raw_missing_cells += int(chunk.isna().sum().sum())
    raw_status = raw_status.add(chunk["loan_status"].value_counts(dropna=False), fill_value=0)
    junk = chunk["loan_status"].isna()
    junk_rows += int(junk.sum())
    chunk = chunk[~junk].copy()
    chunk["id"] = chunk["id"].astype(np.int64)
    all_ids.append(chunk["id"])
    chunk["issue_d"] = pd.to_datetime(chunk["issue_d"], format="%b-%Y")
    chunk["term"] = chunk["term"].str.strip().str.split().str[0].astype(int)
    early = chunk["issue_d"] < COHORT_START
    pre2012 += int(early.sum())
    chunk = chunk[~early]
    maturity = chunk["issue_d"] + pd.to_timedelta(chunk["term"] * 30.44, unit="D")
    not_matured += int((maturity > DATA_END).sum())
    not_matured_finished += int(((maturity > DATA_END)
                                 & chunk["loan_status"].isin(["Fully Paid", "Charged Off"])).sum())
    kept.append(chunk[maturity <= DATA_END])
dup_id = int(pd.concat(all_ids).duplicated().sum())
del all_ids
df = pd.concat(kept, ignore_index=True).copy()
del kept
raw_shape = (raw_rows, raw_cols)
no_junk = (raw_rows - junk_rows, raw_cols)
post2012 = (no_junk[0] - pre2012, raw_cols)
step("raw file", raw_shape, raw_shape, "Kaggle wordsforthewise/lending-club v3, accepted loans")
step("drop summary lines", raw_shape, no_junk,
     f"{junk_rows} rows are 'Total amount funded in policy code N' footers left from "
     "concatenating quarterly files; every other field is empty")
step("drop loans issued before 2012", no_junk, post2012,
     f"{pre2012:,} loans from 2007-2011: issued under earlier credit policies (incl. 2,749 "
     "'does not meet the credit policy' loans) and the 2008-09 crisis; too few to stratify by sub-grade")

# --- 1-2. loans whose outcome is fully observed, then duplicates -----------------------
step("keep loans matured by Dec 2018", post2012, df.shape,
     f"{not_matured:,} loans had not reached their end date: finished ones among them are a "
     "biased mix of early defaults and early repayers (2018 cohort shows 15.7% vs 23% in 2016-17)")
b = df.shape
dup_content = int(df.drop(columns="id").duplicated().sum())
df = df[~df["id"].duplicated()]
df = df[~df.drop(columns="id").duplicated()]
step("drop duplicates", b, df.shape,
     f"{dup_id} repeated ids in the whole file and {dup_content} cohort rows identical apart "
     "from id; a repeated loan would be counted twice in every test")
b = df.shape
unresolved = df["loan_status"].value_counts()
df = df[df["loan_status"].isin(["Fully Paid", "Charged Off"])]
step("keep Fully Paid / Charged Off", b, df.shape,
     f"{b[0] - len(df)} matured loans still Current/Late/Grace (restructured): outcome unknown")
df["default"] = (df["loan_status"] == "Charged Off").astype(int)
df = df.drop(columns="loan_status")

# --- 3. joint applications ---------------------------------------------------------------
b = df.shape
n_joint = int((df["application_type"] == "Joint App").sum())
df = df[df["application_type"] == "Individual"]
step("drop joint applications", b, df.shape,
     f"{n_joint} joint loans: income and DTI are defined for two people, not comparable")

# --- 4. drop columns: leakage, ids/text, redundant, constant ------------------------------
b = df.shape
df = df.drop(columns=[c for c in LEAKAGE if c in df])
step("drop post-issue (leakage) columns", b, df.shape,
     "known only after the loan was issued; using them predicts the outcome from itself")
same_amt = float((df["funded_amnt"] == df["loan_amnt"]).mean())
fico_gap = df["fico_range_high"] - df["fico_range_low"]
df["fico"] = df["fico_range_low"] + fico_gap / 2
df = df.rename(columns={"fico_range_low": "fico_range_low_raw"}).drop(columns="fico_range_low_raw")
b = df.shape
df = df.drop(columns=IDS_TEXT + REDUNDANT)
step("drop ids, free text, redundant", b, df.shape,
     f"funded_amnt = loan_amnt for {same_amt:.1%} of loans; FICO high-low gap is "
     f"{fico_gap.mode()[0]:.0f} points for {(fico_gap == fico_gap.mode()[0]).mean():.1%}; "
     "emp_title/title/desc are free text; zip_code (3 digits, ~900 levels) is covered by addr_state")
b = df.shape
constant = [c for c in df.columns if df[c].nunique(dropna=False) == 1 and df[c].notna().all()]
df = df.drop(columns=constant)
step("drop constant columns", b, df.shape, "single value in the cohort: " + ", ".join(constant))

# --- 5. columns mostly missing ------------------------------------------------------------
b = df.shape
for c in MTHS_SINCE_EVENT:
    df["ever_" + c.replace("mths_since_", "")] = df[c].notna().astype(int)
df = df.drop(columns=MTHS_SINCE_EVENT)
step("months-since-event -> ever-had flags", b, df.shape,
     "missing means the event (delinquency, public record...) never happened; a 0/1 flag "
     "keeps that information without inventing a number of months")
b = df.shape
miss = df.isna().mean()
mostly_missing = miss[miss > 0.5].index.tolist()
df = df.drop(columns=mostly_missing)
step("drop columns >50% missing", b, df.shape,
     f"{len(mostly_missing)} columns (joint/second-applicant fields, and bureau fields "
     "introduced in late 2015) are empty for most of the cohort")

# --- 6. type conversions -----------------------------------------------------------------
emp_map = {"< 1 year": 0, "1 year": 1, "10+ years": 10, **{f"{i} years": i for i in range(2, 10)}}
df["emp_length_missing"] = df["emp_length"].isna().astype(int)
df["emp_length"] = df["emp_length"].map(emp_map)
ecl = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y")
df["credit_history_months"] = months_between(df["issue_d"], ecl)
df = df.drop(columns="earliest_cr_line")
df["issue_year"] = df["issue_d"].dt.year
df["home_ownership"] = df["home_ownership"].replace({"NONE": "OTHER", "ANY": "OTHER"})
df["initial_list_whole"] = (df["initial_list_status"] == "w").astype(int)
df = df.drop(columns="initial_list_status")
df["grade_num"] = df["grade"].map({g: k + 1 for k, g in enumerate("ABCDEFG")})
df["sub_grade_num"] = df["sub_grade"].map({f"{g}{i}": k * 5 + i for k, g in enumerate("ABCDEFG")
                                           for i in range(1, 6)})
step("type conversions", df.shape, df.shape,
     "term ' 36 months'->36; emp_length text->0-10 (+missing flag); earliest_cr_line date->"
     "credit history in months; home_ownership NONE/ANY merged into OTHER (<100 loans)")

# --- 7. impossible values ----------------------------------------------------------------
b = df.shape
bad_inc = int((df["annual_inc"] <= 0).sum())
bad_dti = int((df["dti"].isna() | (df["dti"] < 0) | (df["dti"] > 100)).sum())
df = df[(df["annual_inc"] > 0) & df["dti"].between(0, 100)]
step("drop impossible income / DTI", b, df.shape,
     f"{bad_inc} loans with income <= 0 and {bad_dti} with DTI missing or > 100% "
     "(debts above income): incompatible with an approved loan, so recording errors")

# --- 8. exploration / confirmation split (before imputation and EDA) ---------------------
rng = np.random.default_rng(SEED)
df = df.sort_values("id").reset_index(drop=True)
df["split"] = "exploration"
for _, idx in df.groupby(["issue_year", "term", "default"]).groups.items():
    idx = np.asarray(idx)
    pick = rng.choice(idx, size=int(round(len(idx) * CONFIRM_FRAC)), replace=False)
    df.loc[pick, "split"] = "confirmation"
step("split 70/30, seed 558", df.shape, df.shape,
     "stratified by issue year x term x default; tests run only on the confirmation set")
explore = df["split"] == "exploration"

# --- 9a. outliers: detect with the boxplot rule and Chebyshev's inequality ---
# Measured on the exploration split, before any capping.
outlier_detection = {}
for c in ["annual_inc", "dti", "revol_bal", "revol_util", "loan_amnt"]:
    v = df.loc[explore, c].dropna()
    q1, q3 = v.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo_fence, hi_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mu, sd = v.mean(), v.std()
    outlier_detection[c] = {
        "q1": float(q1), "median": float(v.median()), "q3": float(q3), "iqr": float(iqr),
        "upper_fence": float(hi_fence), "lower_fence": float(lo_fence),
        "n_beyond_fences": int(((v < lo_fence) | (v > hi_fence)).sum()),
        "pct_beyond_fences": float(((v < lo_fence) | (v > hi_fence)).mean() * 100),
        "pct_beyond_3sd": float(((v - mu).abs() >= 3 * sd).mean() * 100),  # Chebyshev: <= 11.1%
        "max": float(v.max()), "mean": float(mu), "sd": float(sd),
    }

# --- 9b. outliers: winsorize heavy tails at the exploration 99.9th percentile ------------
capped = {}
raw_inc_max = df["annual_inc"].max()
for c in WINSORIZE:
    if c not in df:
        continue
    hi = df.loc[explore, c].quantile(0.999)
    capped[c] = {"cap": float(hi), "n_capped": int((df[c] > hi).sum())}
    df[c + "_raw"] = df[c]
    df[c] = df[c].clip(upper=hi)
df["log_annual_inc"] = np.log(df["annual_inc"])
b = df.shape
df = df.drop(columns=[c + "_raw" for c in capped])
step("winsorize heavy tails at 99.9%", b, df.shape,
     f"self-reported income reaches ${raw_inc_max:,.0f}; capping keeps the rows "
     f"but stops a few values dominating means ({capped['annual_inc']['n_capped']} incomes capped "
     f"at ${capped['annual_inc']['cap']:,.0f})")

# --- 10. impute remaining missing numerics with exploration-set medians -----------------
missing_before_impute = df.isna().sum()
num_cols = df.select_dtypes("number").columns
imputed = {}
for c in num_cols:
    n = int(df[c].isna().sum())
    if n == 0:
        continue
    med = df.loc[explore, c].median()
    if n / len(df) >= 0.01:
        df[c + "_missing"] = df[c].isna().astype(int)
    df[c] = df[c].fillna(med)
    imputed[c] = {"n": n, "median": float(med)}
step("median-impute remaining gaps", df.shape, df.shape,
     f"{len(imputed)} numeric columns had gaps (largest: "
     f"{max(imputed.items(), key=lambda kv: kv[1]['n'])[0]}, "
     f"{max(v['n'] for v in imputed.values()):,} loans); medians from the exploration set only; "
     "a _missing flag added where >=1% was filled")
assert df.drop(columns=["emp_length"]).isna().sum().sum() == 0

df = df.copy()  # de-fragment after adding flag columns one by one

# --- 11. encode --------------------------------------------------------------------------
# ordinal grade/sub_grade are kept only as integer ranks (grade_num 1-7, sub_grade_num 1-35);
# nominal columns are one-hot encoded; issue_d is represented by issue_year
NOT_FEATURES = ["id", "default", "split"]
predictors = [c for c in df.columns if c not in NOT_FEATURES + ["issue_d"] + ORDINAL]
n_levels = {c: int(df[c].nunique()) for c in ONE_HOT}
enc = pd.get_dummies(df[NOT_FEATURES + predictors], columns=ONE_HOT, dtype=np.uint8)
step("encode: ordinal->integers, nominal->one-hot", df.shape, enc.shape,
     "grade, sub_grade kept as integer ranks; " + ", ".join(f"{c} ({n})" for c, n in n_levels.items())
     + " one-hot encoded")

# --- write -------------------------------------------------------------------------------
PROC.mkdir(parents=True, exist_ok=True)
OUT.mkdir(exist_ok=True)
df.to_parquet(PROC / "loans_clean.parquet", index=False)
enc.to_parquet(PROC / "loans_encoded.parquet", index=False)
pd.DataFrame(log).to_csv(OUT / "prep_log.csv", index=False)

n_features = enc.shape[1] - len(NOT_FEATURES)
encoding_arithmetic = {
    "clean_columns": df.shape[1],
    "not_features": NOT_FEATURES + ["issue_d"] + ORDINAL,
    "predictor_columns": len(predictors),
    "nominal_columns": len(ONE_HOT), "dummy_columns": sum(n_levels.values()),
    "levels": n_levels, "features": n_features,
}
assert n_features == len(predictors) - len(ONE_HOT) + sum(n_levels.values())
summary = {
    "raw_rows": raw_rows, "raw_cols": raw_cols,
    "raw_missing_cells_pct": round(raw_missing_cells / (raw_rows * raw_cols) * 100, 2),
    "raw_loan_status": {str(k): int(v) for k, v in raw_status.items()},
    "junk_rows": junk_rows, "pre2012_rows": pre2012, "duplicate_ids": dup_id,
    "duplicate_content": dup_content, "not_matured": not_matured, "not_matured_finished": not_matured_finished, "joint_dropped": n_joint,
    "bad_income": bad_inc, "bad_dti": bad_dti,
    "clean_rows": len(df), "clean_cols": df.shape[1],
    "clean_missing_cells": int(df.drop(columns=["emp_length"]).isna().sum().sum()),
    "encoded_rows": enc.shape[0], "encoded_features": n_features,
    "encoding_arithmetic": encoding_arithmetic,
    "size_check": enc.shape[0] * n_features,
    "default_rate": round(df["default"].mean(), 4),
    "split_counts": df["split"].value_counts().to_dict(),
    "default_rate_by_split": df.groupby("split")["default"].mean().round(4).to_dict(),
    "winsorized": capped, "imputed": imputed, "seed": SEED,
    "outlier_detection": outlier_detection,
    "columns_dropped_mostly_missing": mostly_missing, "columns_dropped_constant": constant,
}
(OUT / "before_after.json").write_text(json.dumps(summary, indent=2, default=str))
print(json.dumps({k: v for k, v in summary.items()
                  if k not in ("winsorized", "imputed", "raw_loan_status")}, indent=2, default=str))
