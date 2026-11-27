
import json
import re
from pathlib import Path

import pymupdf


PROJECT_DIR = Path(__file__).resolve().parents[1]
PDF_PATH = PROJECT_DIR / "data" / "dl.pdf"
OUTPUT_PATH = PROJECT_DIR / "data" / "asset_captions.jsonl"

caption_pattern = re.compile(
    r"^\s*(Figure|Table)\s+(\d+\.\d+)\s*:\s*(.*)",
    re.IGNORECASE,
)

records = []

with pymupdf.open(PDF_PATH) as pdf:
    for page_number, page in enumerate(pdf, start=1):
        lines = page.get_text("text").splitlines()

        for line_index, line in enumerate(lines):
            match = caption_pattern.match(line)

            if not match:
                continue

            asset_type, asset_number, first_text = match.groups()
            caption_parts = [first_text.strip()]

            # Collect continuation lines until a blank line
            # or the next caption.
            for next_line in lines[line_index + 1:]:
                if not next_line.strip():
                    break

                if caption_pattern.match(next_line):
                    break

                caption_parts.append(next_line.strip())

            records.append({
                "asset_type": asset_type.lower(),
                "asset_number": asset_number,
                "page_number": page_number,
                "caption": " ".join(caption_parts),
                "source_pdf": str(PDF_PATH.relative_to(PROJECT_DIR)),
            })

with OUTPUT_PATH.open("w", encoding="utf-8") as file:
    for record in records:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"Caption records: {len(records)}")
print(f"Saved to: {OUTPUT_PATH}")

for record in records[:10]:
    print(
        f"Page {record['page_number']} | "
        f"{record['asset_type']} {record['asset_number']} | "
        f"{record['caption'][:180]}"
    )
