
import re
from pathlib import Path

import pymupdf


PROJECT_DIR = Path(__file__).resolve().parents[1]
PDF_PATH = PROJECT_DIR / "data" / "dl.pdf"

pattern = re.compile(
    r"\b(table|figure)\s+\d+\.\d+\b",
    re.IGNORECASE,
)

with pymupdf.open(PDF_PATH) as pdf:
    for page_number, page in enumerate(pdf, start=1):
        text = page.get_text("text")

        for match in pattern.finditer(text):
            start = max(0, match.start() - 80)
            end = min(len(text), match.end() + 180)

            snippet = " ".join(text[start:end].split())

            print(
                f"Page {page_number} | "
                f"{match.group(0)} | {snippet}"
            )
