import json
from collections import Counter
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
CAPTIONS_PATH = PROJECT_DIR / "data" / "asset_captions.jsonl"

with CAPTIONS_PATH.open("r", encoding="utf-8") as file:
    records = [json.loads(line) for line in file if line.strip()]

counts = Counter(record["asset_type"] for record in records)

print(f"Total records: {len(records)}")
print(f"Figures: {counts.get('figure', 0)}")
print(f"Tables: {counts.get('table', 0)}")

print("\n--- Table caption candidates ---")
tables = [r for r in records if r["asset_type"] == "table"]

for record in tables[:15]:
    print(
        f"Page {record['page_number']} | "
        f"Table {record['asset_number']} | "
        f"{record['caption'][:200]}"
    )

print("\n--- Figure caption candidates ---")
figures = [r for r in records if r["asset_type"] == "figure"]

for record in figures[:5]:
    print(
        f"Page {record['page_number']} | "
        f"Figure {record['asset_number']} | "
        f"{record['caption'][:150]}"
    )