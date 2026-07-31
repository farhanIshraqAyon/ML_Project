import os
import pandas as pd
from pathlib import Path

ROOT = Path(r"C:\Users\User\.cache\kagglehub\datasets\dartweichen\student-life\versions\1\dataset")

summary_rows = []

for category in sorted(p for p in ROOT.iterdir() if p.is_dir()):
    files = list(category.rglob("*"))
    csv_files = [f for f in files if f.suffix.lower() == ".csv"]
    all_files = [f for f in files if f.is_file()]
    total_size = sum(f.stat().st_size for f in all_files)

    sample_shape = None
    sample_cols = None
    sample_file = None
    if csv_files:
        sample_file = csv_files[0]
        try:
            df = pd.read_csv(sample_file, nrows=1000)
            full_len = sum(1 for _ in open(sample_file, encoding="utf-8", errors="ignore")) - 1
            sample_shape = (full_len, df.shape[1])
            sample_cols = list(df.columns)
        except Exception as e:
            sample_cols = [f"ERROR: {e}"]

    summary_rows.append({
        "category": category.name,
        "num_files": len(all_files),
        "num_csv": len(csv_files),
        "total_size_MB": round(total_size / 1e6, 2),
        "sample_file": sample_file.name if sample_file else None,
        "sample_shape": sample_shape,
        "sample_columns": sample_cols,
    })

summary_df = pd.DataFrame(summary_rows)
pd.set_option("display.max_colwidth", 200)
print(summary_df.to_string(index=False))

summary_df.to_csv("dataset_summary.csv", index=False)
print("\nSaved summary to dataset_summary.csv")
