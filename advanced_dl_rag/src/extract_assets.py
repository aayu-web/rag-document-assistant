
import json
from pathlib import Path

import fitz
import pdfplumber


PROJECT_DIR = Path(__file__).resolve().parents[1]
PDF_PATH = PROJECT_DIR / "data" / "dl.pdf"

IMAGE_DIR = PROJECT_DIR / "data" / "extracted_images"
IMAGE_METADATA_PATH = PROJECT_DIR / "data" / "extracted_images.jsonl"
TABLE_METADATA_PATH = PROJECT_DIR / "data" / "extracted_tables.jsonl"


def save_jsonl(path, records):
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def extract_images():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    seen_images = set()

    with fitz.open(PDF_PATH) as pdf:
        for page_index, page in enumerate(pdf):
            for image_info in page.get_images(full=True):
                xref = image_info[0]

                if xref in seen_images:
                    continue

                seen_images.add(xref)
                image_data = pdf.extract_image(xref)

                extension = image_data["ext"]
                image_path = IMAGE_DIR / f"image_{xref}.{extension}"
                image_path.write_bytes(image_data["image"])

                records.append({
                    "image_id": f"image_{xref}",
                    "page_number": page_index + 1,
                    "image_path": str(image_path.relative_to(PROJECT_DIR)),
                    "width": image_data["width"],
                    "height": image_data["height"],
                    "source_pdf": str(PDF_PATH.relative_to(PROJECT_DIR)),
                })

    save_jsonl(IMAGE_METADATA_PATH, records)
    print(f"Images extracted: {len(records)}")
    print(f"Image metadata: {IMAGE_METADATA_PATH}")


def extract_tables():
    records = []

    with pdfplumber.open(PDF_PATH) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            for table_index, table in enumerate(
                page.extract_tables(), start=1
            ):
                if not table:
                    continue

                rows = [
                    [
                        str(cell).strip() if cell is not None else ""
                        for cell in row
                    ]
                    for row in table
                ]

                rows = [row for row in rows if any(row)]

                if len(rows) < 2:
                    continue

                column_count = max(len(row) for row in rows)
                rows = [
                    row + [""] * (column_count - len(row))
                    for row in rows
                ]

                headers = rows[0]
                data_rows = rows[1:]

                table_text = (
                    "Headers: " + " | ".join(headers) + "\n"
                    + "\n".join(" | ".join(row) for row in data_rows)
                )

                records.append({
                    "table_id": f"page_{page_number}_table_{table_index}",
                    "page_number": page_number,
                    "headers": headers,
                    "rows": data_rows,
                    "table_text": table_text,
                    "source_pdf": str(PDF_PATH.relative_to(PROJECT_DIR)),
                })

    save_jsonl(TABLE_METADATA_PATH, records)
    print(f"Tables extracted: {len(records)}")
    print(f"Table metadata: {TABLE_METADATA_PATH}")


if __name__ == "__main__":
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    print(f"Processing PDF: {PDF_PATH}")
    extract_images()
    extract_tables()
    print("Extraction complete.")

