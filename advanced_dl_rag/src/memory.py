
import json
import sqlite3
import numpy as np
from pathlib import Path
from datetime import datetime


PROJECT_ROOT = Path(__file__).resolve().parent
DB_PATH = PROJECT_ROOT / "data" / "memory.db"


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def initialize_memory_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                session_id TEXT,
                question TEXT,
                answer TEXT,
                created_at TEXT
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                memory_type TEXT,
                memory_content TEXT,
                embedding TEXT,
                created_at TEXT
            )
        """)

        for table in ("conversations", "memories"):
            columns = [
                row[1] for row in
                conn.execute(f"PRAGMA table_info({table})").fetchall()
            ]

            if "user_id" not in columns:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN user_id TEXT")

                if "session_id" in columns:
                    conn.execute(
                        f"UPDATE {table} SET user_id = session_id"
                    )


def save_conversation(user_id, session_id, question, answer):
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO conversations
            (user_id, session_id, question, answer, created_at)
            VALUES (?, ?, ?, ?, ?)
        """, (
            user_id,
            session_id,
            question,
            answer,
            datetime.now().isoformat()
        ))


def get_recent_conversations(user_id, limit=5):
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT question, answer
            FROM conversations
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
        """, (user_id, limit)).fetchall()

    return [
        {"question": row[0], "answer": row[1]}
        for row in reversed(rows)
    ]


def save_memory(user_id, memory_type, memory_content, embeddings):
    vector = embeddings.embed_query(memory_content)

    with get_connection() as conn:
        existing = conn.execute("""
            SELECT id FROM memories
            WHERE user_id = ? AND memory_content = ?
        """, (user_id, memory_content)).fetchone()

        if existing:
            return

        conn.execute("""
            INSERT INTO memories
            (user_id, memory_type, memory_content, embedding, created_at)
            VALUES (?, ?, ?, ?, ?)
        """, (
            user_id,
            memory_type,
            memory_content,
            json.dumps(vector),
            datetime.now().isoformat()
        ))


def retrieve_memories(
    user_id,
    query,
    embeddings,
    top_k=5,
    min_similarity=0.35
):
    query_vector = np.array(embeddings.embed_query(query))

    with get_connection() as conn:
        rows = conn.execute("""
            SELECT memory_type, memory_content, embedding
            FROM memories
            WHERE user_id = ?
        """, (user_id,)).fetchall()

    scored_memories = []

    for memory_type, content, stored_vector in rows:
        memory_vector = np.array(json.loads(stored_vector))

        denominator = (
            np.linalg.norm(query_vector)
            * np.linalg.norm(memory_vector)
        )

        if denominator == 0:
            continue

        similarity = float(
            np.dot(query_vector, memory_vector) / denominator
        )

        if similarity >= min_similarity:
            scored_memories.append({
                "type": memory_type,
                "content": content,
                "similarity": similarity
            })

    scored_memories.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return scored_memories[:top_k]


def format_memory_context(memories):
    if not memories:
        return "No relevant long-term memories."

    return "\n".join(
        f"- [{item['type']}] {item['content']}"
        for item in memories
    )


def build_scratchpad(chat_history, memories, question):
    recent_history = "\n".join(
        f"User: {item['question']}\nAssistant: {item['answer']}"
        for item in chat_history[-5:]
    )

    return f"""
Current question:
{question}

Recent conversation:
{recent_history or "No previous conversation."}

Relevant long-term memories:
{format_memory_context(memories)}
"""


def extract_and_save_memories(
    user_id,
    question,
    answer,
    llm,
    embeddings
):
    response = llm.invoke([
        (
            "system",
            """
Extract useful long-term user memories from the conversation.

Remember only information that can improve future interactions:
- Learning goals and interests
- Knowledge level and ongoing projects
- Explicit preferences
- Repeated difficulties or learning requirements

Do not store temporary questions, ordinary facts from the textbook,
or information that is not actually about the user.

Return ONLY valid JSON in this format:
[
    {
        "type": "preference",
        "content": "User prefers beginner-friendly explanations."
    }
]

If nothing useful should be remembered, return [].
Maximum 3 memories.
"""
        ),
        (
            "human",
            f"User question: {question}\nAssistant answer: {answer}"
        )
    ])

    content = response.content.strip()

    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    try:
        extracted = json.loads(content)
    except json.JSONDecodeError:
        return

    if not isinstance(extracted, list):
        return

    for item in extracted[:3]:
        if (
            isinstance(item, dict)
            and isinstance(item.get("type"), str)
            and isinstance(item.get("content"), str)
            and item["content"].strip()
        ):
            save_memory(
                user_id,
                item["type"],
                item["content"].strip(),
                embeddings
            )
