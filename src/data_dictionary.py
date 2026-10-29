"""Data dictionary for every column of the cleaned table: type, unit, range, missingness.
Missingness is reported three ways: in the raw file, in the cohort before imputation, after."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_parquet(ROOT / "data/processed/loans_clean.parquet")
raw = pd.read_csv(ROOT / "outputs/raw_profile.csv", index_col="column")
prep = json.loads((ROOT / "outputs/before_after.json").read_text())

NOMINAL = {"grade", "sub_grade", "purpose", "home_ownership", "addr_state",
           "verification_status"}
MEANING = {
    "loan_amnt": ("continuous", "USD", "amount the borrower asked for"),
    "term": ("discrete", "months", "repayment period, 36 or 60"),
    "int_rate": ("continuous", "% per year", "interest rate set from the sub-grade"),
    "installment": ("continuous", "USD/month", "monthly payment"),
    "grade": ("ordinal", "-", "Lending Club risk grade A (safest) to G"),
    "sub_grade": ("ordinal", "-", "finer grade A1..G5; sets the interest rate"),
    "grade_num": ("discrete", "rank 1-7", "grade as an integer rank (the encoded form)"),
    "sub_grade_num": ("discrete", "rank 1-35", "sub_grade as an integer rank (the encoded form)"),
    "split": ("bookkeeping", "-", "exploration or confirmation set (not a feature)"),
    "emp_length": ("discrete", "years", "years in current job, 10 = 10 or more"),
    "home_ownership": ("nominal", "-", "rent, own, mortgage or other"),
    "annual_inc": ("continuous", "USD/year", "self-reported income (capped at 99.9th pct)"),
    "log_annual_inc": ("continuous", "log USD", "natural log of annual_inc"),
    "verification_status": ("nominal", "-", "whether Lending Club checked the income"),
    "issue_d": ("date", "month", "month the loan was issued"),
    "issue_year": ("discrete", "year", "year the loan was issued"),
    "purpose": ("nominal", "-", "borrower's stated reason for the loan"),
    "addr_state": ("nominal", "-", "borrower's US state"),
    "dti": ("continuous", "%", "monthly debt payments / monthly income, excluding this loan"),
    "delinq_2yrs": ("discrete", "count", "30+ day late payments in the last 2 years"),
    "fico": ("discrete", "score 300-850", "FICO score at application (range midpoint)"),
    "inq_last_6mths": ("discrete", "count", "credit enquiries in the last 6 months"),
    "open_acc": ("discrete", "count", "open credit lines"),
    "pub_rec": ("discrete", "count", "derogatory public records"),
    "revol_bal": ("continuous", "USD", "revolving (credit-card) balance"),
    "revol_util": ("continuous", "%", "revolving balance / revolving limit"),
    "total_acc": ("discrete", "count", "credit lines ever opened"),
    "credit_history_months": ("discrete", "months", "issue date minus earliest credit line"),
    "initial_list_whole": ("nominal (binary)", "0/1", "listed as a whole loan (1) or fractional"),
    "default": ("nominal (binary)", "0/1", "RESPONSE: 1 = Charged Off, 0 = Fully Paid"),
    "id": ("identifier", "-", "loan id (not a feature)"),
}


def generic(c):
    if c.startswith("ever_"):
        return "nominal (binary)", "0/1", "1 if the borrower ever had: " + c[5:].replace("_", " ")
    if c.endswith("_missing"):
        return "nominal (binary)", "0/1", f"1 if {c[:-8]} was missing and median-filled"
    if c.startswith(("mo_sin", "mths_since")):
        return "discrete", "months", "months since a credit-bureau event"
    if c.startswith(("num_", "acc_", "open_", "total_acc", "mort_acc", "pub_rec", "tax_",
                     "chargeoff", "collections", "delinq_2")):
        return "discrete", "count", "credit-bureau count"
    if "util" in c or c.startswith(("pct_", "percent_")):
        return "continuous", "%", "credit-bureau percentage"
    return "continuous", "USD", "credit-bureau amount"


rows = []
for c in df.columns:
    kind, unit, meaning = MEANING.get(c) or (
        ("nominal", "-", "") if c in NOMINAL else generic(c))
    s = df[c]
    if c in NOMINAL or not (pd.api.types.is_numeric_dtype(s) or str(s.dtype).startswith("datetime")):
        rng = f"{s.nunique()} levels"
    elif str(s.dtype).startswith("datetime"):
        rng = f"{s.min():%Y-%m} to {s.max():%Y-%m}"
    else:
        rng = f"{s.min():g} to {s.max():g}"
    rows.append({
        "column": c, "type": kind, "unit": unit, "range": rng, "meaning": meaning,
        "pct_missing_raw_file": raw["pct_missing"].get(c, None),
        "n_missing_cohort_before_impute": prep["imputed"].get(c, {}).get("n", 0),
        "pct_missing_after": round(s.isna().mean() * 100, 2),
    })
dd = pd.DataFrame(rows)
dd.to_csv(ROOT / "outputs/data_dictionary.csv", index=False)
print(dd["type"].value_counts().to_string())
pd.set_option("display.width", 220, "display.max_rows", 200, "display.max_colwidth", 50)
print(dd.to_string(index=False))
