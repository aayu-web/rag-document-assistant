import re 
import os
import time 
from pathlib import Path
import json
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from hybrid_retri import(
    RAG_ROOT,
    LLM_MODEL,
    FINAL_K,
    load_parents,
    load_retrieval_components,
    retrieve_candidate_parents,
    rerank_parents,
    format_context, 
)
from src.prompts import QUESTION_REWRITE_PROMPT, ANSWER_PROMPT
load_dotenv(RAG_ROOT / ".env")

OUTPUT_PATH = Path(__file__).resolve().parent / "evaluation"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

TOP_K = 10
COMPRESSION_RATIO = 0.35


def split_sentences(text):
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def compress_context(query, results, reranker):
    sentence_candidates = []

    for passage_rank, parent in enumerate(results):
        metadata = parent.get("metadata", {})
        source = Path(
            str(metadata.get("source", "Unknown source")).replace("\\", "/")
        ).name
        page = metadata.get(
            "page_label",
            metadata.get("page", "Unknown"),
        )

        for sentence in split_sentences(parent["text"]):
            sentence_candidates.append({
                "text": sentence,
                "source": source,
                "page": page,
                "passage_rank": passage_rank + 1,
            })

    if not sentence_candidates:
        return "", []

    pairs = [
        (query, item["text"][:1500])
        for item in sentence_candidates
    ]

    scores = reranker.predict(pairs, show_progress_bar=False)

    for item, score in zip(sentence_candidates, scores):
        item["score"] = float(score)
        item["words"] = len(item["text"].split())

    sentence_candidates.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    original_words = sum(
        len(parent["text"].split()) for parent in results
    )
    word_budget = max(1, int(original_words * COMPRESSION_RATIO))

    selected = []
    used_words = 0

    for item in sentence_candidates:
        if used_words + item["words"] <= word_budget:
            selected.append(item)
            used_words += item["words"]

    if not selected:
        selected = [sentence_candidates[0]]

    selected.sort(
        key=lambda item: (
            item["passage_rank"],
            -item["score"],
        )
    )

    context_parts = []

    for index, item in enumerate(selected, start=1):
        context_parts.append(
            f"[Evidence {index} | Source: {item['source']} "
            f"| Page: {item['page']}]\n{item['text']}"
        )

    return "\n\n".join(context_parts), selected


def get_usage(response):
    usage = getattr(response, "usage_metadata", None) or {}

    if usage:
        return {
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "total_tokens": usage.get("total_tokens"),
        }

    metadata = getattr(response, "response_metadata", {}) or {}
    usage = metadata.get("token_usage", {})

    return {
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
    }


def run():
    if not os.getenv("GROQ_API_KEY"):
        raise ValueError(
            f"GROQ_API_KEY not found. Check {RAG_ROOT / '.env'}"
        )

    llm = ChatGroq(model=LLM_MODEL, temperature=0)

    rewrite_chain = QUESTION_REWRITE_PROMPT | llm
    answer_chain = ANSWER_PROMPT | llm

    parents = load_parents()
    vector_store, bm25_retriever, reranker = (
        load_retrieval_components()
    )

    question = input("\nEnter your Deep Learning question: ").strip()

    if not question:
        print("Question cannot be empty.")
        return

    rewrite_response = rewrite_chain.invoke({
        "chat_history": "No previous conversation.",
        "question": question,
    })

    rewritten_query = rewrite_response.content.strip() or question

    print(f"\nRewritten query: {rewritten_query}")

    candidates = retrieve_candidate_parents(
        rewritten_query,
        vector_store,
        bm25_retriever,
        parents,
    )

    results = rerank_parents(
        rewritten_query,
        candidates,
        reranker,
        final_k=TOP_K,
    )

    if not results:
        print("No matching passages found.")
        return

    baseline_context = format_context(results)

    compressed_context, selected_evidence = compress_context(
        rewritten_query,
        results,
        reranker,
    )

    print(f"\nRetrieved passages: {len(results)}")
    print(f"Baseline context words: {len(baseline_context.split())}")
    print(f"Compressed context words: {len(compressed_context.split())}")
    print(f"Selected evidence sentences: {len(selected_evidence)}")

    experiments = [
        ("baseline", baseline_context),
        ("compressed", compressed_context),
    ]

    records = []

    for mode, context in experiments:
        print(f"\nRunning {mode} experiment...")

        start = time.perf_counter()

        response = answer_chain.invoke({
            "context": context,
            "question": question,
        })

        elapsed = time.perf_counter() - start
        answer = response.content
        usage = get_usage(response)

        print("\n" + "=" * 70)
        print(mode.upper() + " ANSWER")
        print("=" * 70)
        print(answer)

        print(f"\nLatency: {elapsed:.2f} seconds")
        print(f"Reported token usage: {usage}")

        records.append({
            "mode": mode,
            "question": question,
            "rewritten_query": rewritten_query,
            "context_words": len(context.split()),
            "latency_seconds": round(elapsed, 3),
            "usage": usage,
            "answer": answer,
        })

    baseline_words = records[0]["context_words"]
    compressed_words = records[1]["context_words"]

    reduction = (
        100 * (1 - compressed_words / baseline_words)
        if baseline_words else 0
    )

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPARISON")
    print("=" * 70)
    print(f"Baseline context words:   {baseline_words}")
    print(f"Compressed context words: {compressed_words}")
    print(f"Context word reduction:   {reduction:.2f}%")

    output = {
        "question": question,
        "retrieved_passages": len(results),
        "compression_ratio_target": COMPRESSION_RATIO,
        "selected_evidence": selected_evidence,
        "results": records,
        "context_word_reduction_percent": round(reduction, 2),
    }

    output_file = OUTPUT_PATH / "context_compression_results.json"

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)

    print(f"\nExperiment saved to: {output_file}")


if __name__ == "__main__":
    run()
