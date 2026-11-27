
import json
from pathlib import Path

import pymupdf
import pdfplumber


PROJECT_DIR = Path(__file__).resolve().parents[1]
PDF_PATH = PROJECT_DIR / "data" / "dl.pdf"
CAPTIONS_PATH = PROJECT_DIR / "data" / "asset_captions.jsonl"

TARGET_TABLES = {"9.1", "11.1"}

with CAPTIONS_PATH.open("r", encoding="utf-8") as file:
    records = [json.loads(line) for line in file if line.strip()]

tables = [
    record
    for record in records
    if record["asset_type"] == "table"
    and record["asset_number"] in TARGET_TABLES
]

with pymupdf.open(PDF_PATH) as pdf, pdfplumber.open(PDF_PATH) as plumber_pdf:
    for record in tables:
        page_number = record["page_number"]
        page = pdf[page_number - 1]
        plumber_page = plumber_pdf.pages[page_number - 1]

        print("\n" + "=" * 70)
        print(f"Table {record['asset_number']} | PDF page {page_number}")
        print(f"Caption: {record['caption']}")

        # Find the caption's position on the page.
        caption_rects = page.search_for(
            f"Table {record['asset_number']}:"
        )

        if not caption_rects:
            caption_rects = page.search_for(
                f"Table {record['asset_number']}"
            )

        if caption_rects:
            caption_rect = caption_rects[0]
            print(f"Caption position: {caption_rect}")

           
            crop_rect = pymupdf.Rect(
                0,
                max(0, caption_rect.y0 - 400),
                page.rect.width,
                min(page.rect.height, caption_rect.y1 + 20),
            )

            preview_dir = PROJECT_DIR / "data" / "table_previews"
            preview_dir.mkdir(parents=True, exist_ok=True)

            preview_path = preview_dir / (
                f"table_{record['asset_number'].replace('.', '_')}.png"
            )

            page.get_pixmap(
                matrix=pymupdf.Matrix(2, 2),
                clip=crop_rect,
                alpha=False,
            ).save(preview_path)

            print(f"Preview saved: {preview_path}")
        else:
            print("Caption location was not found.")

        # Print the table candidates detected on this page.
        candidates = plumber_page.extract_tables()

        print(f"pdfplumber table candidates: {len(candidates)}")

        for index, candidate in enumerate(candidates, start=1):
            print(f"\nCandidate {index}:")
            for row in candidate[:12]:
                print(row)
