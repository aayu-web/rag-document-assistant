import os
import sys
import json
import csv
import math
import asyncio
import traceback
import instructor
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms.base import InstructorLLM
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

QUESTIONS_PATH = EVALUATION_ROOT / "questions.jsonl"
RESULTS_DIR = EVALUATION_ROOT / "results"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EVALUATION_MODEL = "openai/gpt-oss-120b"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

MAX_RETRIES = 3
METRIC_DELAY = 5


def load_questions():
    questions = []

    with open(QUESTIONS_PATH, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            item = json.loads(line)

            if not item.get("question") or not item.get("reference"):
                raise ValueError(
                    f"Missing question/reference at line {line_number}"
                )

            questions.append(item)

    if not questions:
        raise ValueError("Evaluation dataset is empty.")

    return questions


def initialize_metrics():
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY not found in .env")

    client = AsyncOpenAI(
        api_key=api_key,
        base_url=GROQ_BASE_URL,
        timeout=120.0,
        max_retries=0,
    )

    patched_client = instructor.from_openai(
        client,
        mode=instructor.Mode.MD_JSON,
    )

    evaluator_llm = InstructorLLM(
        client=patched_client,
        model=EVALUATION_MODEL,
        provider="openai",
    )

    evaluator_embeddings = HuggingFaceEmbeddings(
        model=EMBEDDING_MODEL,
        device="cpu",
    )

    metrics = {
        "faithfulness": Faithfulness(llm=evaluator_llm),
        "answer_relevancy": AnswerRelevancy(
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
        ),
        "context_precision": ContextPrecision(llm=evaluator_llm),
        "context_recall": ContextRecall(llm=evaluator_llm),
    }

    return metrics


async def calculate_score(metric_name, metric, metric_inputs):
    for attempt in range(MAX_RETRIES):
        try:
            result = await metric.ascore(**metric_inputs)
            raw_score = result.value

            if raw_score is None:
                return None, "Metric returned None."

            score = float(raw_score)

            if not math.isfinite(score):
                return None, "Metric returned an invalid score."

            return round(score, 4), None

        except Exception as error:
            error_text = str(error).lower()
            error_message = f"{type(error).__name__}: {error}"

            print(f"\n{metric_name} failed on attempt {attempt + 1}:")
            print(error_message)

            retryable = any(
                value in error_text
                for value in [
                    "429",
                    "rate_limit",
                    "503",
                    "502",
                    "500",
                    "timeout",
                    "temporarily unavailable",
                    "service unavailable",
                    "high demand",
                ]
            )

            if retryable and attempt < MAX_RETRIES - 1:
                wait_time = 10 * (attempt + 1)
                print(f"Temporary API issue. Retrying in {wait_time} seconds...")
                await asyncio.sleep(wait_time)
                continue

            print(traceback.format_exc())
            return None, error_message

    return None, "Maximum retry attempts exceeded."


async def evaluate_response(
    question,
    reference,
    response,
    contexts,
    metrics,
):
    scores = {}
    errors = {}

    metric_inputs = {
        "faithfulness": {
            "user_input": question,
            "response": response,
            "retrieved_contexts": contexts,
        },
        "answer_relevancy": {
            "user_input": question,
            "response": response,
        },
        "context_precision": {
            "user_input": question,
            "reference": reference,
            "retrieved_contexts": contexts,
        },
        "context_recall": {
            "user_input": question,
            "reference": reference,
            "retrieved_contexts": contexts,
        },
    }

    metric_names = list(metrics.keys())

    for index, (name, metric) in enumerate(metrics.items()):
        print(f"\nCalculating {name}...")

        if not contexts and name != "answer_relevancy":
            scores[name] = None
            errors[name] = "No retrieved contexts."
            continue

        score, error = await calculate_score(
            metric_name=name,
            metric=metric,
            metric_inputs=metric_inputs[name],
        )

        scores[name] = score

        if error:
            errors[name] = error

        print(f"{name}: {score}")

        if index < len(metric_names) - 1:
            await asyncio.sleep(METRIC_DELAY)

    return scores, errors


def save_results(results):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    csv_path = RESULTS_DIR / f"ragas_results_{timestamp}.csv"
    json_path = RESULTS_DIR / f"ragas_results_{timestamp}.json"

    columns = [
        "question",
        "reference",
        "answer",
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        for result in results:
            writer.writerow({
                key: result.get(key)
                for key in columns
            })

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    print("\nResults saved:")
    print(csv_path)
    print(json_path)


def print_summary(results):
    metric_names = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]

    print("\n" + "=" * 65)
    print("RAGAS EVALUATION SUMMARY")
    print("=" * 65)

    for metric in metric_names:
        values = [
            row.get(metric)
            for row in results
            if isinstance(row.get(metric), (int, float))
            and math.isfinite(row.get(metric))
        ]

        if values:
            average = sum(values) / len(values)
            print(f"\n{metric}: {average:.4f}")
            print(f"Valid scores: {len(values)}/{len(results)}")
        else:
            print(f"\n{metric}: No valid scores")

    print("\n" + "=" * 65)


async def run_evaluations(
    questions,
    rag,
    answer_question,
):
    print("\nInitializing Groq-powered RAGAS metrics...")

    metrics = initialize_metrics()

    print(f"Evaluation model: {EVALUATION_MODEL}")

    results = []

    for index, item in enumerate(questions, start=1):
        question = item["question"]
        reference = item["reference"]

        print("\n" + "=" * 65)
        print(f"Evaluating question {index}/{len(questions)}")
        print(question)

        try:
            response = answer_question(
                question=question,
                rag=rag,
                chat_history=[],
            )

            answer = response["answer"]

            contexts = [
                source["text"]
                for source in response["sources"]
                if source.get("text")
            ]

            print(f"Retrieved contexts: {len(contexts)}")

        except Exception as error:
            print(f"RAG execution failed: {error}")

            row = {
                "question": question,
                "reference": reference,
                "answer": None,
                "retrieved_contexts": [],
                "faithfulness": None,
                "answer_relevancy": None,
                "context_precision": None,
                "context_recall": None,
                "errors": {
                    "rag": f"{type(error).__name__}: {error}"
                },
            }

            results.append(row)
            save_results(results)
            continue

        scores, errors = await evaluate_response(
            question=question,
            reference=reference,
            response=answer,
            contexts=contexts,
            metrics=metrics,
        )

        row = {
            "question": question,
            "reference": reference,
            "answer": answer,
            "retrieved_contexts": contexts,
            **scores,
            "errors": errors,
        }

        results.append(row)

        if errors:
            print("\nMetric errors:")
            for name, error in errors.items():
                print(f"{name}: {error}")

        save_results(results)

        if index < len(questions):
            print("\nWaiting before next question...")
            await asyncio.sleep(METRIC_DELAY)

    print_summary(results)
    print("\nEvaluation completed.")


def main():
    print("Loading evaluation dataset...")

    questions = load_questions()

    print(f"Loaded {len(questions)} evaluation questions.")
    print("\nInitializing Hybrid RAG...")

    from hybrid_retri import initialize_rag, answer_question

    rag = initialize_rag()

    asyncio.run(
        run_evaluations(
            questions=questions,
            rag=rag,
            answer_question=answer_question,
        )
    )


if __name__ == "__main__":
    main()
