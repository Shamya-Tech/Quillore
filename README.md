# Quillore – Research Workspace

**Think Clearly. Learn Deeply.**

Quillore is an offline, RAG-based PDF research assistant that helps users explore academic documents, ask questions, understand concepts, and find supporting evidence directly from their uploaded PDFs.

## Features

- **PDF Upload:** Upload and manage multiple academic PDF documents.
- **Question Answering:** Ask natural-language questions about uploaded documents.
- **Hybrid Search:** Combines semantic search and BM25 keyword retrieval.
- **AI-Powered Responses:** Uses a locally running LLM through Ollama.
- **Source Citations:** Displays document names and page numbers supporting answers.
- **Evidence Highlighting:** View supporting passages highlighted in the original PDF.
- **Concept Mapping:** Generate interactive concept networks from PDF content.
- **Offline Processing:** Runs locally without requiring cloud-based AI APIs.

## Technology Stack

- Python
- Streamlit
- Ollama
- Llama 3.2 (1B)
- Nomic Embed Text
- ChromaDB
- PyMuPDF
- BM25
- PyVis

## Project Structure

```text
Quillore/
├── app.py
├── answer.py
├── ingestion.py
├── retrieval.py
├── bm25_search.py
├── pdf_highlighter.py
├── topology.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Quillore.git
cd Quillore
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Ollama

Download and install Ollama from:

https://ollama.com/

### 5. Download the required models

```bash
ollama pull llama3.2:1b
ollama pull nomic-embed-text
```

Make sure Ollama is running.

### 6. Run Quillore

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## How It Works

1. Users upload PDF documents.
2. Quillore extracts text and divides it into smaller chunks.
3. Nomic Embed Text generates embeddings for the extracted content.
4. ChromaDB stores the document chunks and embeddings.
5. BM25 and semantic search retrieve relevant passages for user questions.
6. Llama 3.2 generates answers using the retrieved evidence.
7. Quillore displays answers with source citations and supporting PDF passages.

## Notes

- Uploaded PDFs and the local ChromaDB database are stored locally.
- The application requires Ollama and the specified models to be installed.
- Answers are generated from retrieved document content. If sufficient evidence is unavailable, Quillore indicates that it cannot answer the question.

## Author

Developed as a RAG-based document research assistant project.