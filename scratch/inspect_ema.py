import json
from pathlib import Path

ROOT = Path.home() / ".cache/kagglehub/datasets/dartweichen/student-life/versions/1/dataset"

defn = json.loads((ROOT / "EMA" / "EMA_definition.json").read_text(encoding="utf-8", errors="ignore"))
# EMA_definition.json is a LIST of question-set dicts, not a dict keyed by name.
defn_by_name = {d.get("name"): d for d in defn if isinstance(d, dict)}
print("EMA_definition entries:", list(defn_by_name.keys()))
for k in ["Mood", "Mood 1", "Mood 2", "Stress"]:
    if k in defn_by_name:
        print(f"\n--- {k} ---")
        print(json.dumps(defn_by_name[k], indent=2)[:1500])

mood_file = ROOT / "EMA" / "response" / "Mood" / "Mood_u00.json"
stress_file = ROOT / "EMA" / "response" / "Stress" / "Stress_u00.json"
for f in [mood_file, stress_file]:
    print(f"\n=== {f.name} ===")
    data = json.loads(f.read_text(encoding="utf-8", errors="ignore"))
    print(type(data), len(data) if hasattr(data, "__len__") else "")
    print(json.dumps(data[:3] if isinstance(data, list) else data, indent=2)[:2000])
