# Chat With Your PDF: Complete RAG Topic Notes

## 1. Introduction to the Project

This project creates a chatbot that answers questions from a PDF. The chatbot does not read the complete PDF for every question. Instead, it prepares the document first, searches for the most relevant sections, and sends those sections to a language model along with the user's question.

The project uses several technologies:

- PyPDF reads the PDF and extracts text.
- Ollama runs the embedding and language models locally.
- EmbeddingGemma converts text into numerical vectors.
- ChromaDB stores and searches the vectors.
- Qwen3 1.7B generates the final answer.

The application should search only the supplied PDF, cite a page number when evidence exists, and clearly indicate that an answer could not be found when the PDF does not contain the required information.

## 2. How Large Language Models Work

A Large Language Model, or LLM, is a program trained on large amounts of text to recognize language patterns and generate useful responses. An LLM can answer questions, summarize text, translate language and generate code.

An LLM does not automatically know the contents of a private PDF or a document supplied after the model was trained. For example, a model may not know the attendance percentage in the workshop handbook until that information is provided in the conversation.

This means that the model alone is not enough for reliable document question answering. Relevant information must be retrieved from the document and supplied to the model as context.

## 3. Hallucination

A hallucination occurs when an AI model produces an answer that sounds confident but is incorrect or unsupported by available evidence.

For example, if a PDF states that minimum attendance is 78 percent, a model that answers 75 percent is hallucinating. The model may produce a plausible number even though the number is not in the source.

Hallucinations cannot be completely prevented, but a retrieval-based application can reduce them by providing source text and instructing the model to answer only from that text.

The final answer should still be checked against the source because retrieval and generation can both contain errors.

## 4. Context and Context Window

Context is additional information supplied to a model with a question. In this project, the context contains the PDF passages retrieved by ChromaDB.

A context window is the maximum amount of text and generated output that a model can process in one request. It is limited by the model's capacity.

Sending an entire PDF to the model for every question would be inefficient and may exceed the context window. The application therefore divides the PDF into chunks and retrieves only the most relevant chunks for a particular question.

## 5. Retrieval-Augmented Generation

Retrieval-Augmented Generation, commonly called RAG, combines external document retrieval with language-model generation.

RAG has three main stages:

### Retrieval

Retrieval finds document information that is related to the question. In this project, the question and PDF chunks are converted into embeddings, and ChromaDB searches for the closest matching vectors.

### Augmentation

Augmentation adds retrieved information to the model prompt. The PDF text and page numbers become context for the question.

### Generation

Generation asks the language model to produce an answer using the retrieved context.

RAG gives an existing model access to relevant external information without retraining or changing the model's learned parameters.

RAG is useful for PDFs, websites, databases, company documents, college notes and technical documentation.

## 6. Ollama

Ollama is a local runtime for downloading and running AI models. It is not a language model itself.

The Ollama application provides a local server that Python communicates with. It allows the project to use AI models without sending document content to a public API.

This project uses two models:

| Model | Work |
| --- | --- |
| EmbeddingGemma | Converts PDF text and questions into embeddings |
| Qwen3 1.7B | Generates the final answer |

EmbeddingGemma and Qwen3 perform different tasks. The embedding model represents meaning as numbers, while the language model reads a prompt and generates natural-language text.

Both models must be downloaded before they can be used. Ollama should remain open or available through its local server while the application runs.

## 7. PDF Loading and Text Extraction

PDF loading begins by opening handbook.pdf with PyPDF. The reader provides access to individual pages.

Text extraction reads the textual content of each page and also allows the application to keep the source page number. Page number metadata is important because it allows an answer to include a citation.

Extracted text should be normalized so repeated whitespace and line breaks do not create unnecessary formatting differences.

PDF text extraction works best when the PDF contains real text. If a PDF contains only photographs or scanned images, the text may not be available. Optical character recognition is required before that type of document can be indexed effectively.

## 8. Chunking

A chunk is a small section of document text. Chunking divides a large PDF into manageable pieces before embeddings are created.

Chunking is necessary because:

- Smaller passages are easier to retrieve precisely.
- Each retrieval result can contain focused evidence.
- Large documents may exceed the model context window.
- Irrelevant text can be excluded from the final prompt.
- Search operations can identify the section most related to a question.

This project uses 280-character chunks. A 280-character limit does not split a page based on paragraphs or headings. It creates approximately fixed-size sections of text.

## 9. Chunk Overlap

Chunk overlap means that the end of one chunk also appears near the beginning of the next chunk.

The project uses 50-character overlap. If the first chunk ends at character 280, the next chunk can begin at character 230. This creates a shared 50-character region.

Overlap helps preserve context when a sentence or important phrase is divided at a chunk boundary.

For example, the first chunk may end with the phrase Artificial Intelligence, and the next chunk may continue with using Python. If the overlap were not present, the idea might be split between chunks and become harder to understand or retrieve.

Overlap is useful, but it does not guarantee that every important detail remains complete. Chunk size and overlap are configuration choices that affect retrieval quality.

## 10. Vectors

A vector is an ordered list of numbers. The number of values in a vector is called its dimension.

A vector containing two values has two dimensions. A vector containing four values has four dimensions. Real embedding models may create vectors with hundreds or thousands of values.

A vector is useful because it gives the computer a numerical representation of text. Once text has been converted into a vector, the computer can compare the vector with other vectors and estimate how similar their meanings are.

The simplified numbers in an embedding example do not have to match real model output. They only illustrate that text is represented numerically.

## 11. Embeddings

An embedding is a vector that represents the meaning of text.

Text with related meanings generally has embeddings that are close together. Text with unrelated meanings generally has embeddings that are farther apart.

For example, a question about student attendance may have a vector that is close to a PDF passage containing a minimum attendance percentage. A question about sports may produce a vector that is farther away from that passage.

The PDF chunks and user questions must use the same embedding model. If they use different models or incompatible representations, their vectors cannot be compared reliably.

This project uses EmbeddingGemma to create embeddings for both chunks and questions.

## 12. Vector Databases

A vector database stores embeddings and efficiently finds vectors that are close to a query vector.

This project uses ChromaDB as a persistent vector database. Persistent means that the stored data remains available after the Python application closes.

ChromaDB stores these fields for each chunk:

| Field | Purpose |
| --- | --- |
| ID | Uniquely identifies a chunk |
| Document | Stores the original readable chunk text |
| Embedding | Stores the numerical representation of the chunk |
| Metadata | Stores additional information such as page number |

Metadata is data that describes another piece of stored data. The page number is metadata in this project. It is used to add page citations to the answer.

The database is stored in the vector_db directory. It contains extracted document text and should not be uploaded to a public repository.

## 13. Similarity Search

Similarity search compares a query embedding with stored chunk embeddings.

The question is embedded using the same model used for document chunks. ChromaDB compares the question vector with each stored vector and returns the closest matches.

Similarity is based on meaning rather than exact keyword matching. A question can use different words from the PDF while still having a similar meaning.

For example, the PDF may state that the assignment submission deadline is Sunday. The question may ask when homework should be submitted. The words differ, but the concepts are related.

Similarity search finds likely matches. It does not verify whether the retrieved passage contains the complete or correct answer.

## 14. Semantic Search

Semantic search retrieves information according to meaning instead of exact word matching.

Keyword search looks for matching words or phrases. Semantic search converts both the question and document text into embeddings, then compares the embeddings.

Semantic search can connect:

- Homework and assignment.
- Minimum attendance and attendance requirement.
- Student records and book database records.
- Submit changes and create a pull request.

Semantic search is useful when the question is expressed differently from the source text. It can also retrieve incorrect passages when the wording or context is ambiguous.

## 15. Top-K Retrieval

Top-K retrieval asks the database to return the K records most similar to the question.

The project uses three by default. The application asks for three relevant passages and combines them into the prompt context.

If the database contains fewer than three chunks, the application requests the number of available records rather than a larger count.

Top-K is a tradeoff:

- A smaller K gives the model less text and may reduce unrelated context.
- A smaller K may omit a fact needed to answer the question.
- A larger K gives the model more evidence.
- A larger K may include unrelated or contradictory passages.

Top-K retrieval can select the closest vectors without ensuring that every selected chunk supports the answer.

## 16. Phase 1: Indexing

The indexing phase prepares the PDF before questions are asked. It is run when the PDF is added or replaced and does not need to be repeated for every question.

Once the PDF has been indexed, a single document can support many questions. Indexing is an offline preparation step that creates the searchable document representation used by the application.

The five main indexing steps are:

### 1. Load the PDF

The application opens handbook.pdf using PyPDF. The PDF reader provides access to the individual pages.

Loading is also the first point at which a PDF-specific filename or path can become a problem. The PDF must exist in the project location and be readable before indexing can continue.

### 2. Extract text

The application reads the text from each page and keeps the corresponding page number. Keeping the page number is important because it becomes citation metadata in the final answer.

If a page contains no readable text, an image-only page may need OCR before it can be indexed.

### 3. Create chunks

The text from each page is divided into overlapping pieces. This project uses chunks of 280 characters with 50-character overlap.

The same page can produce several chunks. The overlap helps a passage remain understandable when a sentence or phrase crosses a chunk boundary.

### 4. Create embeddings

EmbeddingGemma converts each chunk into a numerical vector. Similar text generally receives embeddings that are close to one another.

The embedding represents the meaning of the chunk; it is separate from the original readable text.

### 5. Save in ChromaDB

ChromaDB stores the complete indexed record. Each record contains:

- A unique chunk ID.
- The original chunk text.
- The chunk embedding.
- The source page number.

Before new chunks are saved, old chunk IDs are removed. This is important when handbook.pdf is replaced, because it prevents the database from mixing text from different PDF versions.

After indexing, the application is ready to answer questions without repeating PDF loading, text extraction, chunk creation and embedding generation.

## 17. Phase 2: Answering a Question

The answering phase begins for each new question. It uses the saved index to retrieve relevant PDF passages and then sends those passages to the language model.

The five main answering steps are:

### 1. Ask a question

The user enters a natural-language question. For example, the question might be: Can five friends work on one project?

The question should describe the information that the user wants. The application does not need to see every PDF page to begin searching.

### 2. Embed the question

The application sends the question to the same EmbeddingGemma model used during indexing. This creates a question vector in the same embedding representation as the PDF chunks.

Using a different embedding model or an incompatible representation would make the similarity comparison unreliable.

### 3. Retrieve passages

ChromaDB compares the question embedding with the stored chunk embeddings. It returns the closest matches, which the application limits to the top three passages by default.

The retrieved passages include their original text and page metadata. Retrieval does not by itself generate an answer. It identifies likely source evidence.

### 4. Build the prompt

The application combines the model instructions, retrieved PDF passages and the user's question into one prompt.

The instructions tell the model to use only the retrieved PDF text, keep the answer short and include a page citation. The retrieved passages act as context, while the question tells the model what to extract or explain.

### 5. Generate the answer

Qwen3 reads the prompt and generates a response using the retrieved context. The application displays the answer to the user.

For example, if the retrieved passage from page 3 states the team limit, the answer should state the team limit and cite page 3. The answer must not add unsupported details.

Finally, the user should verify the generated response against the cited page. A retrieval match may be close by meaning but still not contain the complete answer.

## 18. Text and Metadata in ChromaDB

Each stored chunk includes both the original document text and its embedding.

The original text is returned during retrieval and becomes part of the model prompt. The embedding is used to compare the chunk with a question. The metadata stores the source page number.

This separation allows the application to:

- Search numerically through embeddings.
- Display readable source text to the model.
- Cite the page containing the supporting passage.

An embedding without the original text would be difficult to interpret and could not provide direct evidence. Metadata without page storage would make accurate citations difficult.
