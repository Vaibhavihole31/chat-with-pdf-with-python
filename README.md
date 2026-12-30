# Chat With Your PDF — Build Your First AI Application Using RAG

**Road To Code · Workshop project by Vaibhavi Hole**

This beginner-friendly project creates a local AI chatbot that answers questions from a PDF. It uses:

- **PyPDF** to extract text and page numbers
- **EmbeddingGemma** to convert text and questions into vectors
- **ChromaDB** to store and search document chunks
- **Qwen3 1.7B** to generate final answers
- **Ollama** to run both models locally

No paid API is required. After the packages and models are downloaded, indexing and chat can run locally.

## Table of contents

- [Project structure](#project-structure)
- [What you will build](#what-you-will-build)
- [Key concepts](#key-concepts)
- [System architecture](#system-architecture)
- [Setup](#setup)
- [Run the application](#run-the-application)
- [How the code works](#how-the-code-works)
- [Practice questions](#practice-questions)
- [Testing and assignment](#testing-and-assignment)
- [Troubleshooting](#troubleshooting)
- [Module lecture notes](#module-lecture-notes)
- [Further reading](#further-reading)

## Project structure

```text
rtc-chat-with-pdf/
├── index.py          # Reads handbook.pdf and builds the vector database
├── chat.py           # Searches the database and generates answers
├── handbook.pdf      # Source PDF used by the application
├── requirements.txt  # Exact Python package versions
├── README.md         # Project setup and complete documentation
├── MODULE_NOTES.md   # Detailed workshop lecture and theory notes
└── vector_db/        # Persistent local ChromaDB storage
```

The application uses two Python files:

| File | Responsibility | When to run |
| --- | --- | --- |
| `index.py` | Load the PDF, split text, create embeddings and populate ChromaDB | Once after setup and again after changing the PDF |
| `chat.py` | Embed questions, retrieve relevant chunks and generate answers | Every time you want to start the chat |

## What you will build

The final application accepts a natural-language question in the terminal and answers it using the content of `handbook.pdf`.

```text
Ask your PDF (type 'exit' to quit): Which database stores the book records?
MongoDB stores the book records. [Page 10]

Ask your PDF (type 'exit' to quit): exit
```

The application should:

- Search only the supplied PDF
- Cite the page when supporting evidence exists
- Say that it cannot find the answer when evidence is unavailable
- Use local models through Ollama
- Preserve the indexed data for repeated questions

## Key concepts

### Large Language Model

A **Large Language Model (LLM)** is trained on large amounts of text and generates human-like language. It can answer questions, summarize information, write code and translate text.

The project uses:

- `embeddinggemma` for text embeddings
- `qwen3:1.7b` for answer generation

The LLM is not being trained or fine-tuned by this project.

### Ollama

**Ollama** downloads and runs AI models on a local computer. Ollama is not itself a language model. It is the local runtime used to execute models.

The Python package communicates with the Ollama application through the local Ollama server.

### Hallucination

A **hallucination** occurs when an AI model generates incorrect or unsupported information that sounds plausible.

Example:

| Question | Unsupported answer | PDF fact |
| --- | --- | --- |
| What is the minimum attendance? | 75% | 78% |

RAG reduces unsupported answers by supplying relevant document evidence before response generation.

### Context and context window

**Context** is additional information supplied to a model. A **context window** is the maximum amount of text and generated output a model can process in one interaction.

Instead of sending an entire PDF, this application retrieves only the most relevant chunks and includes those in the prompt.

### Retrieval-Augmented Generation

**Retrieval-Augmented Generation (RAG)** combines external document retrieval with language-model generation.

| RAG stage | Meaning | Project implementation |
| --- | --- | --- |
| Retrieval | Find relevant information | ChromaDB semantic search |
| Augmentation | Add evidence to the prompt | Retrieved text and page metadata |
| Generation | Produce the final response | Qwen3 through Ollama |

RAG does not change the model's learned weights. It supplies external information during a request.

### Chunking

**Chunking** divides a large document into smaller pieces of text called chunks.

The code uses:

| Setting | Value | Meaning |
| --- | --- | --- |
| Chunk size | 280 characters | Maximum text in a chunk |
| Overlap | 50 characters | Text repeated between consecutive chunks |
| Step size | 230 characters | Distance between the start positions of chunks |

Chunk overlap helps preserve context when a sentence or phrase is split across a boundary.

### Vectors and dimensions

A **vector** is an ordered list of numbers:

```python
vector = [0.12, 0.45, 0.78, 0.91]
```

The number of values is the vector's **dimension**. For example, a four-value vector has four dimensions.

### Embeddings

An **embedding** is a numerical vector representation of data that captures meaning. An **embedding model** converts text into this numerical representation.

```text
"I love programming"  ->  [0.8, 0.6, 0.2]
"I enjoy coding"      ->  [0.79, 0.62, 0.21]
"I love mangoes"      ->  [0.1, 0.3, 0.9]
```

The numbers above are simplified examples. Similar meanings usually have nearby vectors, while unrelated meanings are farther apart.

Both the PDF chunks and user questions must use the same embedding model so their vectors can be compared.

### Vector database

A **vector database** stores embeddings and efficiently finds vectors close to a query vector.

This project uses **ChromaDB** with persistent storage in `vector_db/`.

Each stored record contains:

| Field | Example | Purpose |
| --- | --- | --- |
| ID | `chunk_12` | Unique record identifier |
| Document | `Minimum attendance is 78%` | Original text returned to the chat prompt |
| Embedding | `[0.12, -0.34, ...]` | Numerical representation used for search |
| Metadata | `{"page": 1}` | Page information for citation |

### Metadata

**Metadata** is additional information that describes a document chunk.

```python
{"page": 1}
```

The page metadata is included by `index.py` and used by `chat.py` to format `[Page X]` citations.

### Semantic search and similarity

**Semantic search** finds information by meaning instead of exact keyword matching. It can match related concepts with different words.

Example:

```text
PDF text: The assignment submission deadline is Sunday.
Question: When should I submit my homework?
```

The words differ, but the concepts are related.

**Similarity search** compares the question embedding with stored chunk embeddings and returns the closest matches.

### Top-K retrieval

**Top-K retrieval** returns the K most relevant records for a query.

```python
n_results=min(top_k, collection.count())
```

The project requests three passages by default:

```python
def find_relevant_chunks(collection, question, top_k=3):
```

If the database contains fewer than three chunks, the code requests the available count to avoid asking ChromaDB for too many results.

## System architecture

### Phase 1 — Indexing

```mermaid
flowchart TD
    PDF["PDF: handbook.pdf"] --> Extract["Extract text and page numbers"]
    Extract --> Chunk["Split text into chunks"]
    Chunk --> Embed["Create chunk embeddings"]
    Chunk --> Text["Keep original text"]
    Chunk --> Page["Keep page metadata"]
    Embed --> Chroma[("ChromaDB: vector_db")]
    Text --> Chroma
    Page --> Chroma
```

Indexing happens in `index.py`:

1. `read_pdf()` extracts text and page numbers.
2. `split_into_chunks()` creates overlapping chunks.
3. `open_database()` opens or creates the persistent collection.
4. `clear_old_chunks()` removes chunks from the previous PDF.
5. `create_embedding()` calls EmbeddingGemma.
6. `save_chunks()` stores IDs, text, embeddings and page metadata.

Indexing does not train or update the language model.

### Phase 2 — Retrieval and generation

```mermaid
flowchart TD
    Question["User question"] --> QEmbed["Create question embedding"]
    QEmbed --> Search["Search ChromaDB"]
    Search --> TopK["Top 3 text chunks"]
    TopK --> Context["Build context with page numbers"]
    Question --> Prompt["Build augmented prompt"]
    Context --> Prompt
    Instructions["System instructions"] --> Prompt
    Prompt --> LLM["Qwen3 1.7B"]
    LLM --> Answer["Answer with page citation"]
```

Question answering happens in `chat.py`:

1. `open_database()` opens the same collection used by `index.py`.
2. `create_embedding()` embeds the question.
3. `find_relevant_chunks()` performs semantic retrieval.
4. Retrieved text is formatted with `[Page X]` markers.
5. `ask_ai()` sends the context and question to Qwen3.
6. The answer is printed in the terminal.

### RAG versus fine-tuning

| RAG | Fine-tuning |
| --- | --- |
| Retrieves external knowledge | Updates model parameters through training |
| Requires no model retraining | Requires additional training data and computation |
| A PDF can be replaced and re-indexed | New knowledge may require retraining |
| Useful for document question answering | Useful for changing model behavior or capabilities |

This project uses RAG, not fine-tuning.

## Setup

### 1. Install prerequisites

Install:

- [Python](https://www.python.org/downloads/)
- [Ollama](https://ollama.com/download)

Open Ollama after installation so the local model server is running.

### 2. Open the project

```bash
cd rtc-chat-with-pdf
code .
```

Run the following commands from the folder containing `index.py`, `chat.py` and `handbook.pdf`.

### 3. Create a virtual environment

**macOS/Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows Command Prompt**

```bat
py -m venv .venv
.venv\Scripts\activate.bat
```

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

When a new terminal is opened, activate the environment again.

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

You can recreate the environment manually with:

```bash
python -m pip install pypdf ollama chromadb
```

The pinned versions are recorded in `requirements.txt`.

### 5. Download the models

```bash
ollama pull embeddinggemma
ollama pull qwen3:1.7b
ollama list
```

Both model names should appear in `ollama list`.

## Run the application

Place the PDF beside the Python files and name it `handbook.pdf`.

### Build the vector database

```bash
python index.py
```

Expected behavior:

- Text is extracted from every page.
- Each page is divided into 280-character chunks.
- Consecutive chunks overlap by 50 characters.
- Embeddings are sent to ChromaDB.
- The terminal prints `Indexed X/Y` for every saved chunk.
- The process ends with `Done!`.

Run `index.py` again after replacing or changing `handbook.pdf`. It clears old saved chunks before indexing the new document.

### Start the chat

```bash
python chat.py
```

Enter questions at the prompt. Type `exit` to stop:

```text
Ask your PDF (type 'exit' to quit): What is the minimum attendance?
Minimum attendance is 78%. [Page 1]

Ask your PDF (type 'exit' to quit): exit
```

The application prints generated text; always verify important answers against the cited PDF page.

## How the code works

### PDF loading

```python
reader = PdfReader(pdf_path)
```

`PdfReader` loads the PDF. `reader.pages` contains the individual pages. For each page, `extract_text()` extracts text and a whitespace normalization step joins it into one clean line.

### Chunking

```python
end = start + chunk_size
chunks.append((page_num, text[start:end]))
start = end - overlap
```

The overlap makes the next chunk start before the previous chunk ends:

```text
Chunk 1: characters 0–280
Chunk 2: characters 230–510
```

The code processes every PDF page independently, so page metadata remains accurate.

### Embedding generation

```python
ollama.embed(model="embeddinggemma", input=text).embeddings[0]
```

This call returns the numeric embedding for a chunk or question.

### Persistent database

```python
chromadb.PersistentClient(path=db_path)
client.get_or_create_collection(
    name=collection_name,
    embedding_function=None,
)
```

`embedding_function=None` tells ChromaDB that the application provides embeddings explicitly instead of a ChromaDB embedding function.

### Retrieval

```python
results = collection.query(
    query_embeddings=[q_embedding],
    n_results=min(top_k, collection.count()),
)
```

The question embedding is compared with stored embeddings. ChromaDB returns matching text and metadata.

### Answer generation

The system prompt instructs Qwen3 to:

- Use only the retrieved PDF text
- Keep the answer short
- Include `[Page X]`
- Return a not-found response when the evidence is absent

```python
response = ollama.chat(
    model="qwen3:1.7b",
    think=False,
    options={"temperature": 0},
)
```

The prompt combines the retrieved context, original question and system instructions.

## Practice questions

Try these questions with the 10-page Road To Code practice handbook:

1. How does Engineering 2.0 unlock advanced tracks?
2. What should I include when asking a mentor about a bug?
3. Where can I revise Git after class?
4. How can I turn a book title into a clickable link?
5. My book cards touch each other. Should I change the padding or the outside spacing?
6. What happens when I clear the book search field?
7. Why does Python give me `"123"` when I add `"12"` and `"3"`?
8. Which loop reads each PDF page once, and which keeps the chat running?
9. How can a teammate review changes before merging?
10. Which parts of the reading-list app handle the interface, server and database?
11. What is the course fee at Road To Code?

<details>
<summary><strong>Show expected answers and page numbers</strong></summary>

| # | Expected answer | Page |
| --- | --- | --- |
| 1 | Earn skill badges to unlock advanced tracks. | 1 |
| 2 | Share a small example, input, expected result and actual result. | 2 |
| 3 | Open the Git and GitHub section of Spaceship. | 3 |
| 4 | Use an anchor element with the destination in `href`. | 4 |
| 5 | Adjust margin or layout gap. Padding changes space inside a card. | 5 |
| 6 | All ten titles become visible again. | 6 |
| 7 | Both inputs are strings. Use `int()` for numeric addition. | 7 |
| 8 | Use `for` for each PDF page and `while` for the chat loop. | 8 |
| 9 | Open a pull request on GitHub. | 9 |
| 10 | React handles the interface, Node.js the server and MongoDB storage. | 10 |
| 11 | The handbook does not give a fee. | No supporting page |

</details>

## Testing and assignment

Test these question categories:

1. A direct question.
2. A paraphrased question.
3. A question that combines two facts.
4. A question unrelated to the PDF.
5. A question whose answer is split across adjacent chunks.

Record:

| Question | Retrieved pages | Generated answer | Source supported? |
| --- | --- | --- | --- |

Experiment by changing `top_k=3` to `top_k=1`, then compare a difficult question. Fewer chunks may reduce irrelevant context but can also omit necessary evidence.

Project ideas:

- Chat with a resume
- Chat with college syllabus or exam notes
- Chat with project documentation
- Chat with placement guidelines
- Chat with your own book or research notes

## Troubleshooting

| Problem | What to try |
| --- | --- |
| `ollama` command is not found | Install or reopen Ollama, then reopen the terminal |
| Python cannot connect to Ollama | Start Ollama and, if needed, run `ollama serve` in another terminal |
| A model is missing | Run `ollama list`, then pull the missing model |
| A package cannot be imported | Activate `.venv` and run `pip install -r requirements.txt` |
| `handbook.pdf` is not found | Run the command from the project directory and check the filename |
| The PDF has only images | Apply OCR to create a text-based PDF |
| The app uses an older PDF | Run `python index.py` again after replacing `handbook.pdf` |
| An answer appears unsupported | Check the retrieved PDF text and page before changing the prompt |

If evidence is missing, inspect document extraction and chunk boundaries. If evidence is present but the answer is wrong, inspect retrieval and prompt instructions.

## Module lecture notes

Detailed Hindi-English workshop notes are available in [MODULE_NOTES.md](MODULE_NOTES.md).

The module covers:

- Session introduction and live demonstration
- Hallucination, context and context windows
- RAG retrieval, augmentation and generation
- LLMs and Ollama
- Chunking and chunk overlap
- Vectors, dimensions and embeddings
- ChromaDB and metadata
- Semantic search and Top-K retrieval
- Two-phase indexing and question-answer architecture
- Current two-file implementation
- Revision, RAG versus fine-tuning and assignment

## Security and privacy

- Do not upload private PDFs to public repositories.
- Keep `vector_db/` private because it contains extracted document text.
- Add `.venv/`, `__pycache__/` and `vector_db/` to `.gitignore`.
- Verify answers for important or sensitive documents against the source pages.

## Further reading

- [Road To Code](https://roadtocode.org/)
- [Spaceship Learning Platform](https://spaceship.roadtocode.org/)
- [PyPDF documentation](https://pypdf.readthedocs.io/)
- [Ollama documentation](https://docs.ollama.com/)
- [ChromaDB documentation](https://docs.trychroma.com/)
