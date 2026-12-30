import chromadb

import ollama


def open_database(db_path="./vector_db", collection_name="pdf_chat"):
    client = chromadb.PersistentClient(path=db_path)
    return client.get_or_create_collection(name=collection_name, embedding_function=None)


def create_embedding(text):
    return ollama.embed(model="embeddinggemma", input=text).embeddings[0]


def find_relevant_chunks(collection, question, top_k=3):
    q_embedding = create_embedding(question)
    results = collection.query(
        query_embeddings=[q_embedding],
        n_results=min(top_k, collection.count()),
    )
    context = ""
    for text, meta in zip(results["documents"][0], results["metadatas"][0]):
        context += f"[Page {meta['page']}] {text}\n\n"
    return context


def ask_ai(question, context):
    response = ollama.chat(
        model="qwen3:1.7b",
        think=False,
        options={"temperature": 0},
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer using only the PDF text. "
                    "Keep it short and cite [Page X]. "
                    "If not found, say 'I could not find that in the PDF.'"
                ),
            },
            {"role": "user", "content": f"PDF text:\n{context}\nQuestion: {question}"},
        ],
    )
    return response.message.content


def main():
    collection = open_database()
    if collection.count() == 0:
        raise SystemExit("Run index.py first!")

    while True:
        question = input("\nAsk your PDF (type 'exit' to quit): ").strip()
        if question.lower() == "exit":
            break
        if not question:
            continue

        context = find_relevant_chunks(collection, question)
        answer = ask_ai(question, context)
        print("\n" + answer)


if __name__ == "__main__":
    main()
