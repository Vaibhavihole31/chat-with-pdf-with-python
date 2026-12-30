import chromadb
import ollama
from pypdf import PdfReader


def read_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    pages = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = " ".join((page.extract_text() or "").split())
        if text:
            pages.append((page_num, text))
    return pages


def split_into_chunks(pages, chunk_size=280, overlap=50):
    chunks = []
    for page_num, text in pages:
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append((page_num, text[start:end]))
            if end >= len(text):
                break
            start = end - overlap
    return chunks


def open_database(db_path="./vector_db", collection_name="pdf_chat"):
    client = chromadb.PersistentClient(path=db_path)
    return client.get_or_create_collection(name=collection_name, embedding_function=None)


def clear_old_chunks(collection):
    old_ids = collection.get(include=[])["ids"]
    if old_ids:
        collection.delete(ids=old_ids)


def create_embedding(text):
    return ollama.embed(model="embeddinggemma", input=text).embeddings[0]


def save_chunks(collection, chunks):
    for i, (page_num, text) in enumerate(chunks):
        embedding = create_embedding(text)
        collection.add(
            ids=[f"chunk_{i}"],
            documents=[text],
            embeddings=[embedding],
            metadatas=[{"page": page_num}],
        )
        print(f"Indexed {i + 1}/{len(chunks)}")


def main():
    pages = read_pdf("handbook.pdf")
    chunks = split_into_chunks(pages)
    collection = open_database()
    clear_old_chunks(collection)
    save_chunks(collection, chunks)
    print("Done!")


if __name__ == "__main__":
    main()
