import json
from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\Users\User\.cache\kagglehub\datasets\dartweichen\student-life\versions\1\dataset")

def count_lines(f):
    with open(f, encoding="utf-8", errors="ignore") as fh:
        return sum(1 for _ in fh) - 1

result = {"categories": [], "sensing": [], "survey": [], "ema": []}

# Top-level categories
for category in sorted(p for p in ROOT.iterdir() if p.is_dir()):
    all_files = [f for f in category.rglob("*") if f.is_file()]
    total_size = sum(f.stat().st_size for f in all_files)
    result["categories"].append({
        "name": category.name,
        "num_files": len(all_files),
        "total_size_MB": round(total_size / 1e6, 3),
    })

# Sensing sub-sensors
sensing_dir = ROOT / "sensing"
for sub in sorted(p for p in sensing_dir.iterdir() if p.is_dir()):
    csvs = list(sub.glob("*.csv"))
    total_size = sum(f.stat().st_size for f in csvs)
    sample = csvs[0] if csvs else None
    cols = None
    rows = None
    if sample:
        df = pd.read_csv(sample, nrows=5)
        cols = list(df.columns)
        rows = count_lines(sample)
    result["sensing"].append({
        "name": sub.name,
        "num_participants": len(csvs),
        "total_size_MB": round(total_size / 1e6, 3),
        "sample_rows": rows,
        "sample_columns": cols,
    })

# Survey instruments
survey_dir = ROOT / "survey"
for f in sorted(survey_dir.glob("*.csv")):
    try:
        df = pd.read_csv(f)
        result["survey"].append({
            "name": f.stem,
            "num_respondent_rows": df.shape[0],
            "num_columns": df.shape[1],
        })
    except Exception as e:
        result["survey"].append({"name": f.stem, "error": str(e)})

# EMA categories
ema_response_dir = ROOT / "EMA" / "response"
if ema_response_dir.exists():
    for sub in sorted(p for p in ema_response_dir.iterdir() if p.is_dir()):
        files = list(sub.glob("*.json"))
        result["ema"].append({"name": sub.name, "num_files": len(files)})

with open("dataset_summary.json", "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps(result, indent=2)[:3000])
print("...")
print("Saved full summary to dataset_summary.json")
