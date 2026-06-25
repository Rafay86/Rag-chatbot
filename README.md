# AI Document Assistant (RAG Chatbot)

A complete, production-ready Retrieval-Augmented Generation (RAG) chatbot command-line pipeline. This codebase is ready to be pushed to GitHub. It automates semantic ingestion and interactive query answering over custom documents (PDF, DOCX, and TXT) using advanced retrieval, vector indexing, Cohere re-ranking, and OpenAI LLM generation with memory.

## Features

- **Multi-format Ingestion**: Scans a directory and automatically parses `.pdf`, `.docx`, and `.txt` files.
- **Semantic Text Splitting**: Uses LangChain's recursive splitters to break documents into chunks with optimal context overlap.
- **Pinecone Vector Storage**: Embeds chunks using OpenAI's `text-embedding-3-small` and stores them in a Pinecone vector index.
- **Advanced Context Retrieval**: Employs a Contextual Compression Retriever with **Cohere Re-ranker** (`rerank-english-v3.0`), sorting the top 15 vector matches and sending only the top 4 most relevant chunks to the LLM.
- **Conversational Memory**: Utilizes a rolling conversational window memory (`ConversationBufferWindowMemory`) to retain chat history over multiple interaction turns.
- **Source Attribution**: Attributes the exact document and page/section numbers from which the information was extracted.

---

## Directory Structure

```text
rag-chatbot/
│
├── data/                  # Place PDF, DOCX, TXT documents here for ingestion
├── .env.example           # Template for environment keys
├── requirements.txt       # Python library dependencies
├── ingest.py              # Loads documents, splits them, and stores in Pinecone
├── query.py               # Implements the RAG search + Cohere re-rank + QA chain
└── main.py                # Main entry point: CLI for ingestion and chat loop
```

---

## Setup & Installation

### 1. Set Up Python Virtual Environment
Navigate to the directory and create/activate a virtual environment:

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies
Install all package requirements:

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your API credentials:

```bash
cp .env.example .env
```

Open `.env` and fill in:
* `OPENAI_API_KEY`: Your OpenAI developer key.
* `PINECONE_API_KEY`: Your Pinecone project key.
* `PINECONE_INDEX_NAME`: The name of the Pinecone vector index you want to use.
* `COHERE_API_KEY`: Your Cohere developer key (required for document re-ranking).

---

## How to Use

### 1. Place Documents
Create a folder named `data` in the directory and place your `.pdf`, `.docx`, and `.txt` documents inside it.

### 2. Run the CLI
Start the application:

```bash
python main.py
```

Choose an option from the prompt:
- **Option 1**: Ingests, embeds, and indexes your documents in Pinecone.
- **Option 2**: Starts the interactive chatbot. Type your questions, view responses, and inspect source document attributions.
