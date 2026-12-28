# Advanced RAG — LangChain + LangGraph

A document-question-answering application designed for PDF and TXT files. It uses LangChain for document ingestion, chunking, embeddings and retrieval, and LangGraph to coordinate a multi-step RAG workflow.

## Features

- PDF and TXT document ingestion
- Recursive text splitting with configurable chunk size and overlap
- Google Gemini embeddings with a FAISS vector store
- Semantic similarity retrieval
- LangGraph workflow with query rewriting, retrieval, relevance grading and answer generation
- Source references (file, page and chunk metadata)
- Conversation history for follow-up questions
- Streamlit user interface
- Preview mode for checking the interface without making Gemini API requests

> **Important status note:** Preview mode is a UI demonstration. It does not embed documents, retrieve real passages, or generate model answers. Use Gemini live mode to execute the RAG pipeline. Do not claim the live pipeline is tested until you have successfully processed a sample document and checked its citations.

## Architecture

See [`docs/architecture.png`](docs/architecture.png).

## Technology stack

- Python
- Streamlit
- LangChain
- LangGraph
- Google Gemini (chat and embeddings)
- FAISS
- PyPDF

## Project structure

```text
.
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── src/
│   ├── config.py
│   ├── ingestion/
│   │   ├── loader.py
│   │   └── vector_store.py
│   ├── retrieval/
│   │   └── retriever.py
│   └── graph/
│       ├── state.py
│       ├── nodes.py
│       └── workflow.py
├── docs/
│   └── architecture.png
├── sample_documents/
└── notebooks/
```

The exact files in your repository may vary; keep this tree aligned with the source files you actually commit.

## Workflow

1. The user uploads PDF or TXT documents.
2. LangChain loaders extract document text and metadata.
3. A recursive text splitter creates overlapping chunks.
4. Gemini embeddings convert chunks into vectors.
5. FAISS stores the vectors for similarity search.
6. The user submits a question.
7. LangGraph rewrites the question using recent conversation history.
8. The retriever performs semantic search against FAISS.
9. A relevance-check node decides whether the retrieved passages can answer the question.
10. If relevant, the answer node generates a grounded response with source references. Otherwise, the fallback node explains that the documents do not contain enough relevant information.

## Setup

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_REPOSITORY_FOLDER>
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Gemini

Set your API key as an environment variable. Do not commit the key.

Windows PowerShell:

```powershell
$env:GOOGLE_API_KEY = "YOUR_GEMINI_API_KEY"
```

macOS / Linux:

```bash
export GOOGLE_API_KEY="YOUR_GEMINI_API_KEY"
```

Alternatively, use Colab Secrets with the secret name `GOOGLE_API_KEY`.

### 5. Run the application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit.

## Preview mode and live RAG mode

- **Preview UI (no API calls):** demonstrates the Streamlit layout and simulated chat only. It does not run ingestion, embeddings, FAISS retrieval or LangGraph answer generation.
- **Gemini live mode:** uses the Gemini API for embeddings and model calls. Processing documents and asking questions may consume API quota.

Only describe the live RAG workflow as verified after testing it with a real PDF/TXT document and confirming the returned source references.

## Sample documents and testing

Add small, non-confidential PDF and TXT examples under `sample_documents/`. Test at least:

- A question whose answer is explicitly present in a sample document.
- A follow-up question that depends on the previous turn.
- An unrelated question that should trigger the relevance fallback.
- An unsupported file type, which should be rejected with a clear error.

Do not upload copyrighted, private, or personally identifying documents without permission.

## API key and repository security

- Never commit `.env`, API keys, service credentials, or Streamlit secrets.
- Keep `.env.example` as a placeholder-only template.
- Review notebook outputs before committing notebooks; outputs can accidentally contain secrets.
- If a key is ever committed, revoke/rotate it immediately. Deleting it in a later commit does not remove it from Git history.

## Limitations

- FAISS index files are generated artifacts and are excluded from Git by default.
- Conversation history stored in Streamlit session state is temporary and is not durable across sessions.
- Colab + LocalTunnel is suitable for temporary demonstrations, not production hosting.

## License

Add a license if you intend to publish or reuse this project under specific terms.
