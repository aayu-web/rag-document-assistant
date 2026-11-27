
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from hybrid_retri import (
    load_parents,
    load_retrieval_components,
    retrieve_candidate_parents,
    rerank_parents,
)

def main():
    parents = load_parents()
    vector_store, bm25_retriever, reranker = (
        load_retrieval_components()
    )

    queries = [
        "representation learning using Cartesian and polar coordinates",
        "autoencoder architecture and how the encoder and decoder work",
        "recurrent convolutional network for pixel labeling",
    ]

    for query in queries:
        print("\n" + "=" * 70)
        print("QUERY:", query)

        candidates = retrieve_candidate_parents(
            query,
            vector_store,
            bm25_retriever,
            parents,
        )

        ranked = rerank_parents(query, candidates, reranker)

        figures = [
            item for item in ranked
            if item.get("metadata", {}).get("asset_type") == "figure"
        ]

        if not figures:
            print("No figures in the reranked results.")
            continue

        for item in figures:
            metadata = item.get("metadata", {})
            image_path = Path(metadata["image_path"])

            if not image_path.is_absolute():
                image_path = PROJECT_ROOT / image_path

            print(
                f"Figure {metadata.get('figure_number')} | "
                f"Page {metadata.get('page_label')} | "
                f"Image exists: {image_path.exists()} | "
                f"Path: {image_path}"
            )

if __name__ == "__main__":
    main()
