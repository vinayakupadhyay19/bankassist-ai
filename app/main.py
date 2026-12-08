import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import cheque, db, llm, nl2sql, rag

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.getenv("DB_PATH", ROOT / "var" / "bank.db"))

db.build(DB_PATH)
retriever = rag.Retriever(rag.load_chunks(ROOT / "data" / "docs"))
model = llm.from_env()
app = FastAPI(title="BankAssist AI", version="1.0.0")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "app" / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "llm": model.model if model else None, "chunks": len(retriever.chunks)}


@app.post("/api/ask")
def ask(q: Question):
    return rag.answer(q.question, retriever, model)


@app.post("/api/query")
def query(q: Question):
    try:
        return nl2sql.run(nl2sql.to_sql(q.question, model), DB_PATH)
    except nl2sql.UnsafeQuery as exc:
        raise HTTPException(422, str(exc))
    except llm.LLMError as exc:
        raise HTTPException(502, str(exc))


@app.post("/api/cheque/validate")
def validate_cheque(c: cheque.Cheque):
    return cheque.validate(c)
