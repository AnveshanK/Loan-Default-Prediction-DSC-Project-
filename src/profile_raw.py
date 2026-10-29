"""Profile every column of the raw accepted-loans file (read in chunks to fit in memory).
Writes outputs/raw_profile.csv: dtype, % missing, #distinct (capped), example values."""
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/accepted_2007_to_2018q4.csv/accepted_2007_to_2018Q4.csv"

n, miss, uniq, num, ex = 0, None, {}, {}, {}
for chunk in pd.read_csv(RAW, chunksize=300_000, low_memory=False):
    n += len(chunk)
    m = chunk.isna().sum()
    miss = m if miss is None else miss + m
    for c in chunk.columns:
        s = chunk[c].dropna()
        num[c] = num.get(c, True) and pd.api.types.is_numeric_dtype(chunk[c])
        if len(uniq.get(c, ())) < 2000:
            uniq.setdefault(c, set()).update(s.unique()[:2000].tolist())
        if c not in ex and len(s):
            ex[c] = s.astype(str).head(3).tolist()

prof = pd.DataFrame({
    "numeric": pd.Series(num),
    "pct_missing": (miss / n * 100).round(2),
    "n_distinct_capped": pd.Series({c: len(v) for c, v in uniq.items()}),
    "examples": pd.Series({c: " | ".join(v)[:80] for c, v in ex.items()}),
})
prof.index.name = "column"
prof.to_csv(ROOT / "outputs/raw_profile.csv")
print("rows", n, "cols", len(prof))
pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_colwidth", 60)
print(prof.to_string())
