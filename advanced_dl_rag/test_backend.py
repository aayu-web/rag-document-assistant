from hybrid_retri import initialize_rag, answer_question

rag = initialize_rag()

history = []

while True:
    question = input("\nQuestion: ").strip()

    if question.lower() == "exit":
        break

    result = answer_question(
        question=question,
        rag=rag,
        chat_history=history,
    )

    print("\nANSWER:")
    print(result["answer"])

    print("\nSOURCES:")
    for source in result["sources"]:
        print(source["metadata"])

    print("\nTIMINGS:")
    print(result["timings"])

    history.append({
        "question": question,
        "answer": result["answer"],
    })
