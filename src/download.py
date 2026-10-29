"""Step 1: download the raw Lending Club data from Kaggle into data/raw/ (about 3.9 GB).
Dataset: kaggle.com/datasets/wordsforthewise/lending-club, version 3. No login was needed
when we downloaded it; if Kaggle asks for one, put your kaggle.json in ~/.kaggle/."""
from pathlib import Path

import kagglehub

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "data/raw"
out.mkdir(parents=True, exist_ok=True)
print(kagglehub.dataset_download("wordsforthewise/lending-club/versions/3", output_dir=str(out)))
