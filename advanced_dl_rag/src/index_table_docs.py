
import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


PROJECT_ROOT = Path(__file__).resolve().parent
RAG_ROOT = PROJECT_ROOT.parent

TABLE_DOCS_PATH = RAG_ROOT / "data" / "clean_table_docs.jsonl"
CHROMA_DIR = RAG_ROOT.parent / "indexes" / "chroma_cleaned"

COLLECTION_NAME = "advanced_dl_child_chunks_cleaned"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

BOOK_PAGES = {
    "9.1": 361,
    "11.1": 431,
}


def main():
    if not TABLE_DOCS_PATH.exists():
        raise FileNotFoundError(TABLE_DOCS_PATH)

    if not CHROMA_DIR.exists():
        raise FileNotFoundError(CHROMA_DIR)

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    records = []

    with TABLE_DOCS_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    documents = []
    ids = []

    for record in records:
        doc_id = record["doc_id"]
        table_number = record["table_number"]

        metadata = {
            "child_id": doc_id,
            "parent_id": f"table_parent_{doc_id}",
            "source": record["source_pdf"],
            "page_label": str(BOOK_PAGES[table_number]),
            "pdf_page": record["page_number"],
            "asset_type": "table",
            "table_number": table_number,
            "row_label": record["row_label"],
            "image_path": record["image_path"],
        }

        documents.append(
            Document(
                page_content=record["text"],
                metadata=metadata,
            )
        )
        ids.append(doc_id)

    before = vector_store._collection.count()

    vector_store.add_documents(
        documents=documents,
        ids=ids,
    )

    after = vector_store._collection.count()

    print(f"Table records processed: {len(documents)}")
    print(f"Chroma count before: {before}")
    print(f"Chroma count after: {after}")
    print("Table records indexed successfully.")


if __name__ == "__main__":
    main()
