# Student Notes — Chat With Your PDF Using RAG

**Road To Code Workshop**

These notes explain how to build a PDF chatbot using Python, Ollama, EmbeddingGemma, ChromaDB and Qwen3.

## Learning objectives

After reading these notes and completing the practical, you should be able to:

- Explain what Retrieval-Augmented Generation means.
- Explain why AI applications use chunking and embeddings.
- Explain the difference between a vector and a vector database.
- Build a PDF index with ChromaDB.
- Ask questions about the PDF using a local language model.
- Check whether an answer is supported by the source PDF.
- Explain the difference between RAG and fine-tuning.

## 1. What are we building

We will build a chatbot that reads a PDF and answers questions from its content.

Example:

```text
Question: Which database stores the book records?
Answer: MongoDB stores the book records. [Page 10]
```

The application should:

- Read text from a PDF.
- Find text related to a question.
- Send the related text to a language model.
- Return an answer with a page number.
- Say when the information is not available.

The project runs locally. It does not require a paid API key.

## 2. How AI answers a question

A Large Language Model, or LLM, is an AI model trained to understand and generate human language.

LLMs can:

- Answer questions.
- Write code.
- Summarize documents.
- Translate text.
- Generate responses.

However, an LLM does not automatically know the content of your PDF.

### Hallucination

A hallucination happens when an AI model gives an answer that sounds correct but is not supported by facts.

Example:

```text
Question: What is the minimum attendance?
Unsupported answer: 75%
Actual PDF value: 78%
```

We can reduce hallucinations by giving the model relevant information from the PDF.

### Context

Context is additional information supplied to the model.

Example:

```text
Context: Students must maintain at least 78% attendance.
Question: What is the minimum attendance?
Answer: 78%.
```

### Context window

The context window is the maximum amount of text a model can process in one request.

It is not practical to send every page of a long PDF for every question. The application therefore retrieves only a few relevant pieces.

## 3. What is RAG

RAG means Retrieval-Augmented Generation.

| Word | Meaning |
| --- | --- |
| Retrieval | Find relevant information. |
| Augmentation | Add the information to the model prompt. |
| Generation | Ask the language model to create the answer. |

RAG is useful because it gives an existing LLM information from an external source.

The source can be:

- A PDF.
- A website.
- A database.
- Company documents.
- College notes.
- Product documentation.

RAG does not retrain or change the model's learned parameters.

## 4. Ollama

Ollama is a tool for downloading and running AI models locally.

Ollama is not itself a language model. It runs models on a computer.

Install Ollama and open the Ollama application.

Download the two project models:

```bash
ollama pull embeddinggemma
ollama pull qwen3:1.7b
```

Check the models:

```bash
ollama list
```

| Model | Work |
| --- | --- |
| `embeddinggemma` | Converts text into vectors. |
| `qwen3:1.7b` | Generates final answers. |

## 5. Chunking

Chunking means dividing a large document into smaller pieces of text.

Each small piece is called a chunk.

Chunking helps because:

- Retrieval becomes more focused.
- The model receives less unrelated text.
- Large documents stay manageable.
- Relevant sections can be found faster.

### Chunk size

Chunk size controls how much text can exist in a chunk.

This project uses 280 characters per chunk:

```python
def split_into_chunks(pages, chunk_size=280, overlap=50):
```

### Chunk overlap

Chunk overlap is text repeated between consecutive chunks.

Example:

```text
Chunk 1:
I am learning Artificial Intelligence

Chunk 2:
Artificial Intelligence using Python

Overlap:
Artificial Intelligence
```

Overlap can preserve context when a sentence is divided between chunks.

This project uses 50 characters of overlap.

```python
start = end - overlap
```

## 6. Vectors

A vector is an ordered list of numbers.

Example:

```python
vector = [0.12, 0.45, 0.78, 0.91]
```

The number of values in a vector is called its dimension.

```text
[0.12, 0.45]                  2 dimensions
[0.12, 0.45, 0.78]            3 dimensions
[0.12, 0.45, 0.78, 0.91]      4 dimensions
```

Real embedding models may produce hundreds or thousands of values.

## 7. Embeddings

An embedding is a numerical vector that represents the meaning of text.

The process is:

```text
Text -> Embedding model -> Numerical vector
```

Text with similar meanings should usually have vectors that are close together.

Illustrative example:

| Text | Example embedding |
| --- | --- |
| I love programming | `[0.8, 0.6, 0.2]` |
| I enjoy coding | `[0.79, 0.62, 0.21]` |
| I love mangoes | `[0.1, 0.3, 0.9]` |

These numbers are simplified examples. A real embedding contains more dimensions.

The project creates embeddings with:

```python
ollama.embed(model="embeddinggemma", input=text)
```

The same embedding model is used for PDF chunks and questions.

## 8. Vector databases

A vector database stores embeddings and finds vectors near a query vector.

This project uses ChromaDB.

ChromaDB stores:

| Field | Purpose | Example |
| --- | --- | --- |
| ID | Uniquely identifies a chunk | `chunk_12` |
| Document | Stores readable chunk text | A passage from the PDF |
| Embedding | Stores the numerical meaning | `[0.12, -0.34, ...]` |
| Metadata | Stores extra information | `{"page": 5}` |

Metadata is data that describes another piece of data.

In this project, the page number is metadata. It allows the application to include a page citation in the answer.

ChromaDB data is stored in the `vector_db/` folder.

## 9. Semantic search

Semantic search finds information based on meaning, not exact keywords.

Example:

```text
PDF text: The assignment submission deadline is Sunday.
Question: When should I submit my homework?
```

The words are different, but the meaning is related.

### Keyword search

Keyword search looks for matching words or phrases.

### Semantic search

Semantic search:

1. Converts the question into an embedding.
2. Compares it with chunk embeddings.
3. Returns the closest chunks.

This process is called similarity search.

## 10. Top-K retrieval

Top-K retrieval returns the K most relevant records.

If `K = 3`, the application retrieves three chunks.

```python
def find_relevant_chunks(collection, question, top_k=3):
```

If the database contains fewer than three chunks, the project retrieves only the number of available chunks:

```python
n_results=min(top_k, collection.count())
```

Top-K finds the closest vectors, but it does not guarantee that every result contains the answer.

## 11. RAG architecture

### Phase 1 — Indexing

Indexing prepares a PDF for later searching.

```mermaid
flowchart TD
    PDF["PDF"] --> Extract["Extract text and page numbers"]
    Extract --> Chunk["Create text chunks"]
    Chunk --> Embed["Create embeddings"]
    Embed --> Chroma[("ChromaDB")]
    Chunk --> Metadata["Keep text and page number"]
    Metadata --> Chroma
```

Indexing is done by `index.py`.

It does not train or update Qwen3.

### Phase 2 — Retrieval and generation

```mermaid
flowchart TD
    Question["User question"] --> QEmbed["Create question embedding"]
    QEmbed --> Search["Search ChromaDB"]
    Search --> TopK["Retrieve top chunks"]
    TopK --> Prompt["Add context and question to prompt"]
    Prompt --> Qwen["Qwen3"]
    Qwen --> Answer["Final answer"]
```

Retrieval and generation are done by `chat.py`.

## 12. How `index.py` works

Run it once before starting the chat:

```bash
python index.py
```

### Read the PDF

`PdfReader` loads the PDF:

```python
reader = PdfReader(pdf_path)
```

The program extracts text for every page and keeps the page number.

### Split the text

Text is divided into 280-character chunks with 50-character overlap.

Each chunk also keeps its source page number.

### Open ChromaDB

The collection is stored in `vector_db/`:

```python
chromadb.PersistentClient(path=db_path)
```

### Remove old chunks

Before indexing a new PDF, `index.py` removes old chunk IDs from the collection.

This prevents text from two different PDFs from mixing together.

### Save the index

Each chunk is saved with:

- A unique ID.
- Its original text.
- Its embedding.
- Its page number.

The terminal prints progress:

```text
Indexed 1/41
Indexed 2/41
...
Done!
```

Run `index.py` again after replacing or changing `handbook.pdf`.

## 13. How `chat.py` works

Start the chatbot:

```bash
python chat.py
```

### Open the database

`chat.py` opens the collection created by `index.py`.

If the collection is empty, it asks you to run `index.py` first.

### Embed the question

The question is converted into an embedding using EmbeddingGemma.

```python
q_embedding = create_embedding(question)
```

### Search for relevant chunks

ChromaDB compares the question embedding with stored chunk embeddings.

### Create context

The matching chunks are formatted with their page numbers:

```python
context += f"[Page {meta['page']}] {text}\n\n"
```

### Ask Qwen3

The prompt includes:

1. Instructions for the model.
2. Retrieved PDF context.
3. The user's question.

The system prompt tells Qwen3 to:

- Use only the PDF text.
- Keep answers short.
- Include `[Page X]`.
- Say when the answer is not in the PDF.

### Stop the chat

Type:

```text
exit
```

The `while True` loop stops and the program exits.

## 14. RAG compared with fine-tuning

| RAG | Fine-tuning |
| --- | --- |
| Retrieves external information | Changes model parameters through training |
| Requires no model retraining | Requires additional training |
| PDF can be replaced and re-indexed | A model may need retraining for new knowledge |
| Good for document question answering | Useful for changing model behavior or capabilities |

This project uses RAG.

## 15. Practice questions

Use the 10-page Road To Code handbook.

### Test 1 — Direct questions

1. What is the minimum attendance?
2. Which database stores the book records?

### Test 2 — Paraphrased questions

3. How much attendance must a student maintain?
4. Where can I learn Git after class?

### Test 3 — Multiple facts

5. Which technologies are used to build the interface, server and database in the reading-list app?

### Test 4 — Questions outside the PDF

6. What is the course fee?
7. What is the hostel fee?

### Test 5 — Chunking check

8. How can a teammate review changes before merging?

Expected behavior: the answer should use source evidence and include a page number when the answer is available.

For unavailable questions, the model should say:

```text
I could not find that in the PDF.
```

## 16. Retrieval experiment

Open `chat.py` and find:

```python
def find_relevant_chunks(collection, question, top_k=3):
```

Change `top_k` or call the function with `top_k=1`.

Record:

| Question | K value | Retrieved pages | Answer | Is it supported? |
| --- | --- | --- | --- | --- |

Try a difficult question with `K = 3` and `K = 1`.

Explain what changed:

- Did the answer become more complete?
- Did irrelevant context increase or decrease?
- Did a required fact disappear?

## 17. Quick revision

| Term | Meaning |
| --- | --- |
| LLM | AI model that understands and generates human language |
| Hallucination | Incorrect or unsupported generated information |
| Context | Information supplied with a question |
| Context window | Maximum text a model can process |
| RAG | Retrieval, augmentation and generation |
| Ollama | Tool for running AI models locally |
| Chunk | Small section of document text |
| Chunk size | Maximum text contained in a chunk |
| Overlap | Text repeated between adjacent chunks |
| Vector | Ordered list of numbers |
| Dimension | Number of values in a vector |
| Embedding | Vector representing the meaning of text |
| Vector database | Database designed for storing and searching vectors |
| Metadata | Extra information describing a record |
| Semantic search | Search based on meaning |
| Top-K | Retrieval of K closest results |
| Indexing | Preparing documents for retrieval |

## 18. Assignment

Build a chatbot using your own PDF.

Choose one project idea:

- Chat with a resume.
- Chat with college notes.
- Chat with a syllabus.
- Chat with a project document.
- Chat with placement guidelines.
- Chat with a book or research article.

Requirements:

- Place the PDF beside `index.py` and name it `handbook.pdf`.
- Run `python index.py`.
- Run `python chat.py`.
- Test a direct question.
- Test a paraphrased question.
- Test a multi-fact question.
- Test a question with no answer in the PDF.
- Record retrieved pages and whether each answer is supported.
- Compare retrieval with `top_k=3` and `top_k=1`.

Do not upload private PDFs or the `vector_db/` folder to a public repository.
