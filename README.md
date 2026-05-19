# RAG Question Answering

A small RAG pipeline that answers questions about a set of documents.
I built it to learn how retrieval augmented generation works end to end.

## Stack

- Python 3.11
- LangChain
- HuggingFace embeddings, `all-MiniLM-L6-v2`
- ChromaDB as the vector store
- `google/flan-t5-base` as the local LLM
- FastAPI for the server
- Streamlit for the UI
- `uv` for dependency management

## How it works

1. Files in `data/` are loaded. The loader supports `.txt` and `.pdf`.
2. Each file is split into small chunks of around 500 characters.
3. Each chunk is turned into a vector with the embedding model.
4. The vectors are saved in ChromaDB on disk.
5. When the user asks a question, the top 3 most similar chunks are retrieved.
6. The chunks plus the question are sent to the LLM.
7. The answer is returned with the names of the source files.

## Project layout

```
RAG_project/
├── app/
│   ├── config.py     settings, model names, chunk size, top_k
│   ├── ingest.py     loads documents and builds the chroma index
│   ├── rag.py        the retrieval and llm pipeline
│   ├── api.py        fastapi server
│   └── ui.py         streamlit ui
├── data/             documents to index
├── docs/             screenshots
├── scripts/
│   └── download_data.py   downloads 5 papers from arxiv
└── pyproject.toml
```

## Install

```bash
uv sync
```

This creates a `.venv` with Python 3.11 and installs everything listed in
`pyproject.toml`.

## Get some data

You can either drop your own `.txt` or `.pdf` files in `data/`, or run the
script that downloads 5 well known machine learning papers from arXiv:

```bash
uv run python scripts/download_data.py
```

## Build the index

```bash
uv run python -m app.ingest
```

This reads the files, splits them, embeds them and saves them to `chroma_db/`.
The first run also downloads the embedding model from HuggingFace.

## Run the API

```bash
uv run uvicorn app.api:app --reload
```

The API is then available on `http://localhost:8000`. There is a health check
at `/` and the question endpoint is `POST /ask`.

Quick test from the terminal:

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d '{"question": "What is the architecture of the Transformer?"}'
```

## Run the UI

In another terminal:

```bash
uv run streamlit run app/ui.py
```

The UI opens on `http://localhost:8501`.

## Example

Question: *What is the architecture of the Transformer?*

The retriever finds the relevant chunks of the paper "Attention Is All You Need"
and the LLM answers using only that context. The sources panel shows which
files were used.

![demo](docs/demo.png)

## Limits

- `flan-t5-base` is small, around 250M parameters, so the answers are short
  and not always perfect.
- PDF parsing can introduce small artifacts like broken hyphens.
- Everything runs on CPU. The first run downloads roughly 1 GB of models.

## Ideas for later

- Swap the local LLM for a bigger one through the HuggingFace Inference API.
- Use a layout aware PDF loader to get cleaner text.
- Add a reranker on top of the retrieved chunks.
- Add a small evaluation set to compare different chunk sizes and top_k values.
