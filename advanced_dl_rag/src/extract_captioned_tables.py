import json
from pathlib import Path

import pdfplumber


PROJECT_DIR = Path(__file__).resolve().parents[1]
PDF_PATH = PROJECT_DIR / "data" / "dl.pdf"
CAPTIONS_PATH = PROJECT_DIR / "data" / "asset_captions.jsonl"
OUTPUT_PATH = PROJECT_DIR / "data" / "extracted_tables_clean.jsonl"

TARGET_TABLES = {"9.1", "11.1"}
with CAPTIONS_PATH.open("r", encoding="utf-8") as file:
    captions = [
        json.loads(line)
        for line in file
        if line.strip()
    ]

table_captions = {
    record["asset_number"]: record
    for record in captions
    if record["asset_type"] == "table"
    and record["asset_number"] in TARGET_TABLES
}
results = []

with pdfplumber.open(PDF_PATH) as pdf:
    for table_number, caption_record in table_captions.items():
        page_number = caption_record["page_number"]
        page = pdf.pages[page_number - 1]

        candidates = page.extract_tables()

        if not candidates:
            print(f"No table detected for Table {table_number}")
            continue

       
        rows = candidates[0]

        cleaned_rows = []
        for row in rows:
            cleaned_row = [
                " ".join(str(cell or "").split())
                for cell in row
            ]

            if any(cleaned_row):
                cleaned_rows.append(cleaned_row)

       
        cleaned_rows = [
            row for row in cleaned_rows
            if not (
                "Table " + table_number in " ".join(row)
                and len(" ".join(row)) < 180
            )
        ]

        table_text = "\n".join(
            " | ".join(row)
            for row in cleaned_rows
        )

        results.append({
            "table_id": f"table_{table_number.replace('.', '_')}",
            "table_number": table_number,
            "page_number": page_number,
            "caption": caption_record["caption"],
            "rows": cleaned_rows,
            "table_text": table_text,
            "source_pdf": caption_record["source_pdf"],
        })

        print(f"\nTable {table_number} | page {page_number}")
        print(f"Rows detected: {len(cleaned_rows)}")
        print(table_text[:1200])

with OUTPUT_PATH.open("w", encoding="utf-8") as file:
    for result in results:
        file.write(json.dumps(result, ensure_ascii=False) + "\n")

print(f"\nTables saved: {len(results)}")
print(f"Output: {OUTPUT_PATH}")
