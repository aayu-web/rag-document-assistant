
import sqlite3
import math
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parent
DB_PATH = PROJECT_ROOT / "data" / "feedback.db"


def initialize_feedback_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                rewritten_query TEXT,
                answer TEXT NOT NULL,
                rating TEXT NOT NULL
                    CHECK(rating IN ('like', 'dislike')),
                comment TEXT,
                created_at TEXT NOT NULL
            )
        """)


def save_feedback(
    question,
    rewritten_query,
    answer,
    rating,
    comment=None
):
    if rating not in ("like", "dislike"):
        raise ValueError("Rating must be 'like' or 'dislike'")

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO feedback (
                question,
                rewritten_query,
                answer,
                rating,
                comment,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            question,
            rewritten_query,
            answer,
            rating,
            comment,
            datetime.now(timezone.utc).isoformat()
        ))


def get_feedback():
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT * FROM feedback
            ORDER BY id DESC
        """).fetchall()

    return [dict(row) for row in rows]


def cosine_similarity(vector_a, vector_b):
    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    norm_a = math.sqrt(sum(a * a for a in vector_a))
    norm_b = math.sqrt(sum(b * b for b in vector_b))

    if not norm_a or not norm_b:
        return 0.0

    return dot_product / (norm_a * norm_b)


def retrieve_similar_feedback(
    question,
    embeddings,
    top_k=3,
    min_similarity=0.65
):
    records = get_feedback()

    if not records:
        return []

    query_embedding = embeddings.embed_query(question)

    matched_feedback = []

    for record in records:
        feedback_text = (
            f"Question: {record['question']}\n"
            f"Rewritten query: {record.get('rewritten_query') or ''}"
        )

        feedback_embedding = embeddings.embed_query(feedback_text)

        similarity = cosine_similarity(
            query_embedding,
            feedback_embedding
        )

        if similarity >= min_similarity:
            record["similarity"] = similarity
            matched_feedback.append(record)

    matched_feedback.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return matched_feedback[:top_k]


def format_feedback_context(feedback_records):
    if not feedback_records:
        return "No relevant historical user feedback is available."

    positive_examples = []
    negative_examples = []

    for record in feedback_records:
        example = (
            f"Question: {record['question']}\n"
            f"Previous answer: {record['answer']}\n"
            f"Similarity: {record['similarity']:.3f}"
        )

        if record["rating"] == "like":
            positive_examples.append(example)

        elif record["rating"] == "dislike":
            negative_examples.append(
                example
                + f"\nUser comment: {record.get('comment') or 'No comment provided'}"
            )

    sections = []

    if positive_examples:
        sections.append(
            "POSITIVELY RATED EXAMPLES:\n"
            + "\n\n".join(positive_examples)
        )

    if negative_examples:
        sections.append(
            "NEGATIVELY RATED EXAMPLES:\n"
            + "\n\n".join(negative_examples)
        )

    return "\n\n".join(sections)