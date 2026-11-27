
import json
import os
import time
from pathlib import Path
from collections import defaultdict
import uuid


from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_groq import ChatGroq
from sentence_transformers import CrossEncoder

from src.prompts import QUESTION_REWRITE_PROMPT, ANSWER_PROMPT
from feedback import initialize_feedback_db, save_feedback
from src.memory import (
    initialize_memory_db,
    get_recent_conversations,
    retrieve_memories,
    format_memory_context,
    build_scratchpad,
    save_conversation,
    extract_and_save_memories,
)

from feedback import (
    initialize_feedback_db,
    save_feedback,
    retrieve_similar_feedback,
    format_feedback_context,
)
PROJECT_ROOT = Path(__file__).resolve().parent
RAG_ROOT = PROJECT_ROOT.parent

load_dotenv(PROJECT_ROOT / ".env")

CHROMA_DIR = RAG_ROOT / "indexes" / "chroma_cleaned"

PARENT_PATH = (
    RAG_ROOT / "indexes" / "parents" / "parents_cleaned.jsonl"
)
COLLECTION_NAME = "advanced_dl_child_chunks_cleaned"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL = "openai/gpt-oss-120b"
TABLE_DOCS_PATH = PROJECT_ROOT / "data" / "clean_table_docs.jsonl"
FIGURE_DOCS_PATH = PROJECT_ROOT / "data" / "extracted_figures.jsonl"
DENSE_K = 20
BM25_K = 20
FUSED_CHILD_K = 30
PARENT_RERANK_K = 20
FINAL_K = 5


def load_parents():
    parents = {}

    with PARENT_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)
            parents[record["parent_id"]] = record

    table_docs_path = PROJECT_ROOT / "data" / "clean_table_docs.jsonl"

    if table_docs_path.exists():
        with table_docs_path.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue

                record = json.loads(line)
                doc_id = record["doc_id"]
                parent_id = f"table_parent_{doc_id}"

                parents[parent_id] = {
                    "parent_id": parent_id,
                    "text": record["text"],
                    "metadata": {
                        "source": record["source_pdf"],
                        "page_label": str(
                            {"9.1": 361, "11.1": 431}.get(
                                record["table_number"],
                                record["page_number"],
                            )
                        ),
                        "pdf_page": record["page_number"],
                        "asset_type": "table",
                        "table_number": record["table_number"],
                        "row_label": record["row_label"],
                        "image_path": record.get("image_path"),
                    },
                }

    figure_docs_path = PROJECT_ROOT / "data" / "extracted_figures.jsonl"
    table_docs_path = PROJECT_ROOT / "data" / "clean_table_docs.jsonl"

    print("Figure path:", figure_docs_path)
    print("Figure exists:", figure_docs_path.exists())

    print("Table path:", table_docs_path)
    print("Table exists:", table_docs_path.exists())

    if figure_docs_path.exists():
        with figure_docs_path.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue

                record = json.loads(line)
                figure_id = record["figure_id"]
                parent_id = f"figure_parent_{figure_id}"

                parents[parent_id] = {
                    "parent_id": parent_id,
                    "text": (
                        f"Figure {record['figure_number']} from the "
                        f"Deep Learning textbook. "
                        f"Page: {record['page_number']}. "
                        f"Caption and context: {record['caption']}"
                    ),
                    "metadata": {
                        "source": record["source_pdf"],
                        "page_label": str(record["page_number"]),
                        "pdf_page": record["page_number"],
                        "asset_type": "figure",
                        "figure_id": figure_id,
                        "figure_number": record["figure_number"],
                        "image_path": record["image_path"],
                    },
                }

    figure_count = sum(
        1
        for parent in parents.values()
        if parent.get("metadata", {}).get("asset_type") == "figure"
    )

    table_count = sum(
        1
        for parent in parents.values()
        if parent.get("metadata", {}).get("asset_type") == "table"
    )

    print(f"Loaded parent documents: {len(parents):,}")
    print(f"Loaded figures: {figure_count:,}")
    print(f"Loaded tables: {table_count:,}")

    return parents


def load_retrieval_components():
    print("Loading embedding model...")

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

    child_docs = [
        Document(
            page_content=text,
            metadata=metadata or {},
        )
        for text, metadata in zip(
            stored["documents"] or [],
            stored["metadatas"] or [],
        )
    ]

    if not child_docs:
        raise ValueError("No child chunks found. Check your Chroma index.")

    print(f"Loaded child chunks: {len(child_docs):,}")

    bm25_retriever = BM25Retriever.from_documents(child_docs)
    bm25_retriever.k = BM25_K

    print("Loading cross-encoder reranker...")
    reranker = CrossEncoder(RERANKER_MODEL)

    return vector_store, bm25_retriever, reranker,embeddings


def initialize_rag():
    if not os.getenv("GROQ_API_KEY"):
        raise ValueError(
            f"GROQ_API_KEY not found. Check your .env file at {RAG_ROOT}"
        )

    if not CHROMA_DIR.exists():
        raise FileNotFoundError(f"Chroma index not found: {CHROMA_DIR}")

    if not PARENT_PATH.exists():
        raise FileNotFoundError(f"Parent file not found: {PARENT_PATH}")

    print("Loading Groq model...")

    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=0,
    )

    rewrite_chain = QUESTION_REWRITE_PROMPT | llm
    answer_chain = ANSWER_PROMPT | llm

    parents = load_parents()

    vector_store, bm25_retriever, reranker ,embeddings = load_retrieval_components()

    return {
        "rewrite_chain": rewrite_chain,
        "answer_chain": answer_chain,
        "parents": parents,
        "vector_store": vector_store,
        "bm25_retriever": bm25_retriever,
        "reranker": reranker,
        "embeddings": embeddings,
        "llm": llm
    }


def reciprocal_rank_fusion(rankings, k=60):
    scores = defaultdict(float)
    documents = {}

    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            child_id = doc.metadata.get("child_id")

            if not child_id:
                continue

            scores[child_id] += 1.0 / (k + rank)
            documents[child_id] = doc

    fused = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    return [
        (documents[child_id], score)
        for child_id, score in fused
    ]


def retrieve_candidate_parents(
    query,
    vector_store,
    bm25_retriever,
    parents,
):
    timings = {}

    start = time.perf_counter()

    dense_results = vector_store.similarity_search(
        query,
        k=DENSE_K,
    )

    timings["dense_retrieval"] = time.perf_counter() - start

    start = time.perf_counter()

    bm25_results = bm25_retriever.invoke(query)

    timings["bm25_retrieval"] = time.perf_counter() - start

    start = time.perf_counter()

    fused_results = reciprocal_rank_fusion(
        [dense_results, bm25_results]
    )[:FUSED_CHILD_K]

    candidate_parents = {}
    best_child_scores = {}

    for child_doc, rrf_score in fused_results:
        parent_id = child_doc.metadata.get("parent_id")

        if not parent_id or parent_id not in parents:
            continue

        if (
            parent_id not in best_child_scores
            or rrf_score > best_child_scores[parent_id]
        ):
            best_child_scores[parent_id] = rrf_score
            candidate_parents[parent_id] = parents[parent_id]

    candidates = list(candidate_parents.values())

    candidates.sort(
        key=lambda parent: best_child_scores[parent["parent_id"]],
        reverse=True,
    )

    candidates = candidates[:PARENT_RERANK_K]

    timings["fusion_and_parent_mapping"] = time.perf_counter() - start
    timings["retrieved_child_count"] = len(fused_results)
    timings["candidate_parent_count"] = len(candidates)

    return candidates, timings


def add_figure_candidates(candidates, parents):
    existing_ids = {
        parent["parent_id"]
        for parent in candidates
    }

    figure_candidates = [
        parent
        for parent in parents.values()
        if (
            parent.get("metadata", {}).get("asset_type") == "figure"
            and parent.get("metadata", {}).get("image_path")
            and parent["parent_id"] not in existing_ids
        )
    ]

    return candidates + figure_candidates


def rerank_parents(
    query,
    candidate_parents,
    reranker,
    final_k=FINAL_K,
):
    start = time.perf_counter()

    if not candidate_parents:
        return [], 0.0

    pairs = [
        (query, parent["text"][:2500])
        for parent in candidate_parents
    ]

    scores = reranker.predict(
        pairs,
        show_progress_bar=False,
    )

    reranked = []

    for parent, score in zip(candidate_parents, scores):
        result = dict(parent)
        result["reranker_score"] = float(score)
        reranked.append(result)

    reranked.sort(
        key=lambda item: item["reranker_score"],
        reverse=True,
    )

    return (
        reranked[:final_k],
        time.perf_counter() - start,
    )


def format_context(results):
    context_parts = []

    for index, parent in enumerate(results, start=1):
        metadata = parent.get("metadata", {})

        source = metadata.get("source", "Unknown source")
        source = Path(str(source).replace("\\", "/")).name

        page = metadata.get(
            "page_label",
            metadata.get("page", "Unknown"),
        )

        context_parts.append(
            f"[Passage {index} | Source: {source} | Page: {page}]\n"
            f"{parent['text']}"
        )

    return "\n\n".join(context_parts)

def persist_user_memory(
    user_id,
    session_id,
    question,
    answer,
    rag,
):
    save_conversation(
        user_id=user_id,
        session_id=session_id,
        question=question,
        answer=answer,
    )

    try:
        extract_and_save_memories(
            user_id=user_id,
            question=question,
            answer=answer,
            llm=rag["llm"],
            embeddings=rag["embeddings"],
        )
    except Exception as error:
        print(f"Memory extraction failed: {error}")


def answer_question(
    question,
    rag,
    user_id,
    session_id,
    chat_history=None,
):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    chat_history = chat_history or []

    request_start = time.perf_counter()
    timings = {}

    rewrite_chain = rag["rewrite_chain"]
    answer_chain = rag["answer_chain"]
    parents = rag["parents"]
    vector_store = rag["vector_store"]
    bm25_retriever = rag["bm25_retriever"]
    reranker = rag["reranker"]
    embeddings = rag["embeddings"]

    memory_start = time.perf_counter()

    recent_conversations = get_recent_conversations(
        user_id=user_id,
        limit=5,
    )

    memories = retrieve_memories(
        user_id=user_id,
        query=question.strip(),
        embeddings=embeddings,
        top_k=5,
        min_similarity=0.35,
    )

    memory_context = format_memory_context(memories)

    combined_history = []
    seen_questions = set()

    for item in recent_conversations + chat_history:
        previous_question = item["question"]

        if previous_question not in seen_questions:
            combined_history.append(item)
            seen_questions.add(previous_question)

    scratchpad = build_scratchpad(
        chat_history=combined_history[-5:],
        memories=memories,
        question=question.strip(),
    )

    history_text = "\n".join(
        f"User: {item['question']}\nAssistant: {item['answer']}"
        for item in combined_history[-5:]
    )

    timings["memory_retrieval"] = (
        time.perf_counter() - memory_start
    )

    start = time.perf_counter()

    rewritten_response = rewrite_chain.invoke({
    "memory_context": memory_context or "No relevant memories.",
    "chat_history": history_text or "No previous conversation.",
    "question": question.strip(),
})

    rewritten_query = rewritten_response.content.strip()

    if not rewritten_query:
        rewritten_query = question.strip()

    timings["query_rewriting"] = time.perf_counter() - start

    candidates, retrieval_timings = retrieve_candidate_parents(
        rewritten_query,
        vector_store,
        bm25_retriever,
        parents,
    )

    timings.update(retrieval_timings)

    candidates = add_figure_candidates(candidates, parents)

    timings["reranking_candidate_count"] = len(candidates)

    results, reranking_time = rerank_parents(
        rewritten_query,
        candidates,
        reranker,
    )

    timings["reranking"] = reranking_time

    timings["total_retrieval"] = (
        timings["dense_retrieval"]
        + timings["bm25_retrieval"]
        + timings["fusion_and_parent_mapping"]
        + timings["reranking"]
    )

    if not results:
        answer = (
            "I couldn't find relevant information in the indexed "
            "documents."
        )

        persist_user_memory(
            user_id,
            session_id,
            question.strip(),
            answer,
            rag,
        )

        timings["total_response"] = (
            time.perf_counter() - request_start
        )

        return {
            "question": question.strip(),
            "rewritten_query": rewritten_query,
            "answer": answer,
            "sources": [],
            "timings": timings,
        }

    start = time.perf_counter()

    context = format_context(results)

    feedback_start = time.perf_counter()

    similar_feedback = retrieve_similar_feedback(
        question=rewritten_query,
        embeddings=embeddings,
        top_k=3,
        min_similarity=0.65,
    )

    feedback_context = format_feedback_context(
        similar_feedback
    )

    timings["feedback_retrieval"] = (
        time.perf_counter() - feedback_start
    )

    timings["matched_feedback_count"] = len(similar_feedback)
    timings["matched_memory_count"] = len(memories)

    if memory_context:
        context = (
            "RELEVANT USER MEMORY:\n"
            + memory_context
            + "\n\nTEXTBOOK RETRIEVED CONTEXT:\n"
            + context
        )

    timings["context_formatting"] = (
        time.perf_counter() - start
    )

    start = time.perf_counter()

    answer_response = answer_chain.invoke({
        "context": context,
        "question": question.strip(),
        "feedback_context": feedback_context,
        "scratchpad": scratchpad or "No relevant conversational context.",
    })

    answer = answer_response.content

    timings["generation"] = time.perf_counter() - start

    sources = []

    for parent in results:
        metadata = dict(parent.get("metadata", {}))

        image_path = metadata.get("image_path")

        if image_path:
            image_path = Path(image_path)

            if not image_path.is_absolute():
                image_path = PROJECT_ROOT / image_path

            metadata["image_path"] = str(image_path.resolve())

        sources.append({
            "text": parent["text"],
            "metadata": metadata,
            "reranker_score": parent.get(
                "reranker_score",
                0.0,
            ),
        })

    persist_user_memory(
        user_id,
        session_id,
        question.strip(),
        answer,
        rag,
    )

    timings["total_response"] = (
        time.perf_counter() - request_start
    )

    return {
        "question": question.strip(),
        "rewritten_query": rewritten_query,
        "answer": answer,
        "sources": sources,
        "timings": timings,
    }


    start = time.perf_counter()

    context = format_context(results)
    feedback_start = time.perf_counter()

    similar_feedback = retrieve_similar_feedback(
        question = rewritten_query,
        embeddings=rag["embeddings"],
        top_k=3,
        min_similarity=0.65,
    )

    feedback_context = format_feedback_context(similar_feedback)
    timings["feedback_retrieval"] =(
        time.perf_counter()-feedback_start
    )

    timings["matched_feedback_count"]=len(similar_feedback)



    timings["context_formatting"] = time.perf_counter() - start

    start = time.perf_counter()

    answer_response = answer_chain.invoke({
        "context": context,
        "question": question.strip(),
        "feedback_context": feedback_context,
    })

    answer = answer_response.content

    timings["generation"] = time.perf_counter() - start

    sources = []

    for parent in results:
        metadata = dict(parent.get("metadata", {}))

        image_path = metadata.get("image_path")

        if image_path:
            image_path = Path(image_path)

            if not image_path.is_absolute():
                image_path = PROJECT_ROOT / image_path

            metadata["image_path"] = str(image_path.resolve())

        sources.append({
            "text": parent["text"],
            "metadata": metadata,
            "reranker_score": parent.get("reranker_score", 0.0),
        })

    timings["total_response"] = (
        time.perf_counter() - request_start
    )

    return {
        "question": question.strip(),
        "rewritten_query": rewritten_query,
        "answer": answer,
        "sources": sources,
        "timings": timings,
    }


def display_sources(sources):
    print("\n" + "=" * 70)
    print("RETRIEVED SOURCES")
    print("=" * 70)

    figure_paths = []
    seen_paths = set()

    for rank, source_data in enumerate(sources, start=1):
        metadata = source_data.get("metadata", {})

        source = metadata.get("source", "Unknown source")
        source = Path(str(source).replace("\\", "/")).name

        page = metadata.get(
            "page_label",
            metadata.get("page", "Unknown"),
        )

        score = source_data.get("reranker_score", 0.0)

        print(
            f"{rank}. {source} | Page: {page} | "
            f"Reranker score: {score:.4f}"
        )

        if metadata.get("asset_type") == "figure":
            image_path = metadata.get("image_path")

            if image_path:
                image_path = Path(image_path)

                if not image_path.is_absolute():
                    image_path = PROJECT_ROOT / image_path

                image_path = image_path.resolve()

                if image_path.is_file() and str(image_path) not in seen_paths:
                    figure_paths.append(
                        (
                            metadata.get("figure_number", "Unknown"),
                            page,
                            image_path,
                        )
                    )
                    seen_paths.add(str(image_path))
                else:
                    print(f"Figure image not found: {image_path}")

    if figure_paths:
        print("\nRETRIEVED TEXTBOOK FIGURES")

        for figure_number, page, image_path in figure_paths:
            print(
                f"Figure {figure_number} | Page {page} | {image_path}"
            )

        for _, _, image_path in figure_paths:
            try:
                os.startfile(str(image_path))
            except (OSError, AttributeError) as error:
                print(f"Could not open figure: {error}")
    else:
        print("\nNo figures were included in the final results.")
        


        
        



def main():
    initialize_memory_db()
    initialize_feedback_db()

    print("Initializing Advanced DL RAG...")

    rag = initialize_rag()

    user_id = input(
        "\nEnter your User ID: "
    ).strip()

    if not user_id:
        raise ValueError("User ID cannot be empty.")

    session_id = str(uuid.uuid4())
    chat_history = []

    print("\nAdvanced DL RAG is ready.")
    print(f"User ID: {user_id}")
    print(f"Session ID: {session_id}")
    print("Enter 'clear' to reset current conversation history.")
    print("Enter 'exit' to quit.")

    while True:
        question = input("\nYou: ").strip()

        if question.lower() in {"exit", "quit"}:
            print("Exiting Advanced DL RAG.")
            break

        if question.lower() == "clear":
            chat_history.clear()
            print("Current conversation history cleared.")
            continue

        if not question:
            continue

        try:
            result = answer_question(
                question=question,
                rag=rag,
                user_id=user_id,
                session_id=session_id,
                chat_history=chat_history,
            )

            print("\n" + "=" * 70)
            print("ANSWER")
            print("=" * 70)
            print(result["answer"])

            print("\nRewritten query:")
            print(result["rewritten_query"])

            print("\n" + "=" * 70)
            print("PERFORMANCE METRICS")
            print("=" * 70)

            count_metrics = {
                "retrieved_child_count",
                "candidate_parent_count",
                "reranking_candidate_count",
                "matched_feedback_count",
                "matched_memory_count",
            }

            for metric, value in result["timings"].items():
                if metric in count_metrics:
                    print(f"{metric}: {value}")
                else:
                    print(f"{metric}: {value:.4f} seconds")

            display_sources(result["sources"])

            print("\n" + "=" * 70)
            print("WAS THIS ANSWER HELPFUL?")
            print("=" * 70)
            print("[L] Like")
            print("[D] Dislike")
            print("[S] Skip feedback")

            rating_input = input(
                "Your feedback: "
            ).strip().lower()

            if rating_input in {"l", "like"}:
                rating = "like"

            elif rating_input in {"d", "dislike"}:
                rating = "dislike"

            else:
                rating = None

            if rating:
                comment = None

                if rating == "dislike":
                    comment = input(
                        "What could be improved? (Optional): "
                    ).strip() or None

                save_feedback(
                    question=result["question"],
                    rewritten_query=result["rewritten_query"],
                    answer=result["answer"],
                    rating=rating,
                    comment=comment,
                )

                print("Feedback saved successfully!")

            else:
                print("Feedback skipped.")

            chat_history.append({
                "question": question,
                "answer": result["answer"],
            })

        except Exception as error:
            print(f"\nError processing question: {error}")


if __name__ == "__main__":
    main()

