import glob
import json
from pathlib import Path

for path in glob.glob("data/financebench/data/*.jsonl"):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    print("FILE:", path)
    print("rows:", len(rows))
    print("fields:", list(rows[0].keys()))
    for r in rows[:5]:
        print(r)
        print()
