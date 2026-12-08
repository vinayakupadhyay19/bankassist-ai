# BankAssist AI

A small banking assistant built with Python and FastAPI. All documents and data are fictional.

- **Policy Q&A (RAG):** retrieves policy sections and answers with citations. Refuses when nothing matches.
- **NL-to-SQL:** turns questions into SQL, then runs it under strict database-level limits.
- **Cheque validation:** deterministic checks on cheque fields.

## Run

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements-dev.txt
    uvicorn app.main:app --reload

Open http://localhost:8000 (demo page) or http://localhost:8000/docs (Swagger).

## Two modes

| | Without a model (default) | With Llama via Ollama |
|---|---|---|
| Q&A | Quotes the best matching section | Generates a cited answer |
| NL-to-SQL | A few fixed question patterns | Free-form questions |

    ollama pull llama3.1
    OLLAMA_URL=http://localhost:11434 uvicorn app.main:app

With Docker: `docker compose up --build`. To reach Ollama on the host, set
`OLLAMA_URL=http://host.docker.internal:11434` (Ollama must listen on an address the container can reach).

## Design

    question -> TF-IDF retriever -> top sections -> Llama (or quote) -> answer + sources
    question -> Llama (or template) -> SQL -> guarded SQLite -> rows

SQL guardrails: read-only connection, allow-list authorizer for tables and functions,
single statement only, 2 second timeout, 100 row cap.

## Test

    pytest -q
    python -m scripts.evaluate

The LLM path is tested against a stub server, not a real model.

## Limitations and next steps

- Retrieval is lexical (TF-IDF), so synonyms can be missed. Next: embeddings and a vector database.
- The evaluation set has only 8 questions on 8 sections.
- No authentication. Do not expose it publicly or use real data.
- Generated SQL can be safe but still wrong; the response shows it so you can check.
