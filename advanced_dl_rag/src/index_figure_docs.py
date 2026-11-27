
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAG_ROOT = PROJECT_ROOT.parent

sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from hybrid_retri import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
)

FIGURE_METADATA_PATH = PROJECT_ROOT / "data" / "extracted_figures.jsonl"


def main():
    with FIGURE_METADATA_PATH.open("r", encoding="utf-8") as file:
        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    documents = []
    ids = []

    for record in records:
        figure_id = record["figure_id"]
        doc_id = f"figure_doc_{figure_id}"
        figure_number = record["figure_number"]
        page_number = record["page_number"]
        caption = record["caption"].strip()

        text = (
            f"Asset type: figure\n"
            f"Figure number: {figure_number}\n"
            f"Source: Deep Learning textbook\n"
            f"PDF page: {page_number}\n"
            f"Figure caption and surrounding context: {caption}"
        )

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "child_id": doc_id,
                    "parent_id": f"figure_parent_{figure_id}",
                    "source": "dl.pdf",
                    "page_label": str(page_number),
                    "pdf_page": page_number,
                    "asset_type": "figure",
                    "figure_id": figure_id,
                    "figure_number": figure_number,
                    "image_path": record["image_path"],
                },
            )
        )

        ids.append(doc_id)

    before_count = vector_store._collection.count()

    vector_store.add_documents(
        documents=documents,
        ids=ids,
    )

    after_count = vector_store._collection.count()

    print(f"Figure records processed: {len(documents)}")
    print(f"Chroma count before: {before_count}")
    print(f"Chroma count after: {after_count}")
    print("Figure documents indexed successfully.")


if __name__ == "__main__":
    main()
