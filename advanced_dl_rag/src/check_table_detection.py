
from pathlib import Path

import pymupdf


PROJECT_DIR = Path(__file__).resolve().parents[1]
PDF_PATH = PROJECT_DIR / "data" / "dl.pdf"


PAGES_TO_CHECK = [100, 200, 300, 400, 500, 600, 700]


with pymupdf.open(PDF_PATH) as pdf:
    for page_number in PAGES_TO_CHECK:
        page = pdf[page_number - 1]
        result = page.find_tables()
        tables = result.tables

        print(f"\n{'=' * 60}")
        print(f"Page {page_number}: {len(tables)} candidate tables")
        print("=" * 60)

        for index, table in enumerate(tables, start=1):
            rows = table.extract()

            print(f"\nTable {index}: {len(rows)} rows")
            for row in rows[:4]:
                print(row)
