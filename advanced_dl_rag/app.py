
import streamlit as st
import time

from hybrid_retri import initialize_rag, answer_question
from feedback import initialize_feedback_db, save_feedback


st.set_page_config(
    page_title="Advanced DL RAG",
    page_icon="🧠",
    layout="wide"
)


@st.cache_resource
def load_rag():
    return initialize_rag()


def initialize_session():
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "dislike_message" not in st.session_state:
        st.session_state.dislike_message = None


def display_sources(sources):
    if not sources:
        st.info("No sources available.")
        return

    with st.expander(f"Retrieved Sources ({len(sources)})"):
        for index, source in enumerate(sources, start=1):
            metadata = source.get("metadata", {})

            source_name = metadata.get("source", "Unknown")
            page = metadata.get("page_label", "Unknown")
            asset_type = metadata.get("asset_type", "text")

            st.markdown(f"**Source {index}: {source_name}**")
            st.caption(
                f"Page: {page} | Type: {asset_type} | "
                f"Reranker score: {source.get('reranker_score', 0):.4f}"
            )

            if asset_type == "figure":
                image_path = metadata.get("image_path")

                if image_path:
                    try:
                        st.image(
                            image_path,
                            caption=f"Figure | Page {page}",
                            use_container_width=True
                        )
                    except Exception:
                        st.warning("Unable to display this figure.")

            st.write(source.get("text", ""))
            st.divider()


def display_timings(timings):
    with st.expander("Performance Metrics"):
        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Retrieval Time",
            f"{timings.get('total_retrieval', 0):.3f}s"
        )

        col2.metric(
            "Generation Time",
            f"{timings.get('generation', 0):.3f}s"
        )

        col3.metric(
            "Total Response Time",
            f"{timings.get('total_response', 0):.3f}s"
        )

        st.write("Detailed timings")

        for name, value in timings.items():
            if isinstance(value, (int, float)):
                if name.endswith("_count"):
                    st.write(f"**{name}:** {value}")
                else:
                    st.write(f"**{name}:** {value:.4f} seconds")


def handle_feedback(message, index):
    if message.get("feedback_saved"):
        st.caption("Thank you! Your feedback has been saved.")
        return

    col1, col2 = st.columns([1, 1])

    with col1:
        if st.button(
            "👍 Like",
            key=f"like_{index}",
            use_container_width=True
        ):
            save_feedback(
                question=message["question"],
                rewritten_query=message["rewritten_query"],
                answer=message["answer"],
                rating="like"
            )

            message["feedback_saved"] = True
            message["feedback_rating"] = "like"
            st.rerun()

    with col2:
        if st.button(
            "👎 Dislike",
            key=f"dislike_{index}",
            use_container_width=True
        ):
            st.session_state.dislike_message = index
            st.rerun()

    if st.session_state.dislike_message == index:
        comment = st.text_input(
            "What could be improved? (Optional)",
            key=f"comment_{index}"
        )

        if st.button(
            "Submit Feedback",
            key=f"submit_dislike_{index}"
        ):
            save_feedback(
                question=message["question"],
                rewritten_query=message["rewritten_query"],
                answer=message["answer"],
                rating="dislike",
                comment=comment.strip() or None
            )

            message["feedback_saved"] = True
            message["feedback_rating"] = "dislike"
            st.session_state.dislike_message = None
            st.rerun()


def main():
    initialize_feedback_db()
    initialize_session()

    st.title("🧠 Advanced Deep Learning RAG")
    st.caption(
        "Hybrid Retrieval | Reranking | Feedback-Aware Generation"
    )

    with st.sidebar:
        st.header("Settings")

        st.write("**Model:** openai/gpt-oss-120b")
        st.write("**Embeddings:** all-MiniLM-L6-v2")
        st.write("**Retriever:** Dense + BM25")
        st.write("**Reranker:** Cross-Encoder")
        st.write("**Feedback:** SQLite")

        st.divider()

        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.chat_history = []
            st.session_state.dislike_message = None
            st.rerun()

        st.caption(
            "Your feedback helps improve future responses."
        )

    try:
        with st.spinner("Loading RAG system..."):
            rag = load_rag()

    except Exception as error:
        st.error(f"Unable to initialize RAG: {error}")
        st.stop()

    for index, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.write(message["content"])

            else:
                st.markdown(message["answer"])

                display_timings(message["timings"])
                display_sources(message["sources"])
                handle_feedback(message, index)

    question = st.chat_input("Ask a question about Deep Learning...")

    if question:
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating answer..."):
                try:
                    result = answer_question(
                        question=question,
                        rag=rag,
                        chat_history=st.session_state.chat_history
                    )

                    st.markdown(result["answer"])

                    display_timings(result["timings"])
                    display_sources(result["sources"])

                    assistant_message = {
                        "role": "assistant",
                        "question": result["question"],
                        "rewritten_query": result["rewritten_query"],
                        "answer": result["answer"],
                        "sources": result["sources"],
                        "timings": result["timings"],
                        "feedback_saved": False
                    }

                    st.session_state.messages.append(
                        assistant_message
                    )

                    st.session_state.chat_history.append({
                        "question": result["question"],
                        "answer": result["answer"]
                    })

                    handle_feedback(
                        assistant_message,
                        len(st.session_state.messages) - 1
                    )

                except Exception as error:
                    st.error(f"Error generating response: {error}")


if __name__ == "__main__":
    main()
