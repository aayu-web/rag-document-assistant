
from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from hybrid_retri import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    DENSE_K,
    BM25_K,
)
RAG_ROOT = PROJECT_ROOT.parent

TABLE_QUERIES = [
    "What are examples of 3-D data used with convolutional networks?",
    "What happens when the dropout rate decreases?",
    "Why does increasing convolution kernel width affect model capacity?",
]


def main():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    stored = vector_store._collection.get(
        include=["documents", "metadatas"]
    )

    from langchain_core.documents import Document

    documents = [
        Document(
            page_content=text,
            metadata=metadata or {},
        )
        for text, metadata in zip(
            stored["documents"],
            stored["metadatas"],
        )
    ]

    bm25 = BM25Retriever.from_documents(documents)
    bm25.k = BM25_K

    for query in TABLE_QUERIES:
        print("\n" + "=" * 75)
        print("QUERY:", query)

        dense_results = vector_store.similarity_search(
            query,
            k=DENSE_K,
        )
        bm25_results = bm25.invoke(query)

        for method, results in [
            ("DENSE", dense_results),
            ("BM25", bm25_results),
        ]:
            print(f"\n{method} TABLE RESULTS")

            found = False

            for rank, doc in enumerate(results, start=1):
                if doc.metadata.get("asset_type") == "table":
                    found = True
                    print(
                        f"Rank: {rank} | "
                        f"Table: {doc.metadata.get('table_number')} | "
                        f"Row: {doc.metadata.get('row_label')}"
                    )
                    print(doc.page_content[:500])

            if not found:
                print("No table records in the top results.")


if __name__ == "__main__":
    main()
