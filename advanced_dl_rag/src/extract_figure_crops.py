
import json
from pathlib import Path

import pymupdf


PROJECT_DIR = Path(__file__).resolve().parents[1]
PDF_PATH = PROJECT_DIR / "data" / "dl.pdf"
CAPTIONS_PATH = PROJECT_DIR / "data" / "asset_captions.jsonl"
OUTPUT_DIR = PROJECT_DIR / "data" / "figure_crops"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with CAPTIONS_PATH.open("r", encoding="utf-8") as file:
    records = [json.loads(line) for line in file if line.strip()]

figures = [r for r in records if r["asset_type"] == "figure"]

with pymupdf.open(PDF_PATH) as pdf:
    for record in figures:
        page_number = record["page_number"]
        asset_number = record["asset_number"]
        page = pdf[page_number - 1]

        caption_text = f"Figure {asset_number}:"
        matches = page.search_for(caption_text)

        if not matches:
            caption_text = f"figure {asset_number}:"
            matches = page.search_for(caption_text)

        if not matches:
            print(f"Caption not located: Figure {asset_number}, page {page_number}")
            continue

        caption_rect = matches[0]

       
        crop_rect = pymupdf.Rect(
            0,
            max(0, caption_rect.y0 - 350),
            page.rect.width,
            min(page.rect.height, caption_rect.y1 + 15),
        )

        pix = page.get_pixmap(
            matrix=pymupdf.Matrix(2, 2),
            clip=crop_rect,
            alpha=False,
        )

        output_path = OUTPUT_DIR / f"figure_{asset_number.replace('.', '_')}.png"
        pix.save(output_path)

        print(
            f"Saved Figure {asset_number} | "
            f"PDF page {page_number} | {output_path}"
        )

print("Test extraction complete.")
