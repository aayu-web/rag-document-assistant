
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
CAPTIONS_PATH = PROJECT_DIR / "data" / "asset_captions.jsonl"
FIGURE_DIR = PROJECT_DIR / "data" / "figure_crops"
OUTPUT_PATH = PROJECT_DIR / "data" / "extracted_figures.jsonl"

with CAPTIONS_PATH.open("r", encoding="utf-8") as file:
    records = [json.loads(line) for line in file if line.strip()]

figures = [r for r in records if r["asset_type"] == "figure"]
metadata = []

for record in figures:
    asset_number = record["asset_number"]
    image_path = FIGURE_DIR / f"figure_{asset_number.replace('.', '_')}.png"

    if not image_path.exists():
        continue

    metadata.append({
        "figure_id": f"figure_{asset_number}",
        "figure_number": asset_number,
        "page_number": record["page_number"],
        "caption": record["caption"],
        "image_path": str(image_path.relative_to(PROJECT_DIR)),
        "source_pdf": record["source_pdf"],
    })

with OUTPUT_PATH.open("w", encoding="utf-8") as file:
    for record in metadata:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"Figure metadata records: {len(metadata)}")
print(f"Saved to: {OUTPUT_PATH}")
