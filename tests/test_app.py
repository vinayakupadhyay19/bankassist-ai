import json
import threading
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient

from app import main, nl2sql, rag
from app.llm import LLMError, Ollama

client = TestClient(main.app)


def test_answer_cites_correct_section():
    body = client.post("/api/ask", json={"question": "When is a cheque stale?"}).json()
    assert body["sources"][0]["section"] == "Stale cheques"
    assert "90 days" in body["answer"]


def test_unrelated_question_is_refused():
    body = client.post("/api/ask", json={"question": "Best pizza topping?"}).json()
    assert body["answer"] == rag.NO_ANSWER


def test_template_query():
    body = client.post("/api/query", json={"question": "How many customers are there?"}).json()
    assert body["rows"] == [[50]]


@pytest.mark.parametrize("question", ["deceased list", "total balance by city",
                                      "highest balance", "monthly transactions"])
def test_every_template_runs(question):
    assert client.post("/api/query", json={"question": question}).json()["rows"]


def test_unknown_question_without_llm():
    assert client.post("/api/query", json={"question": "weather today"}).status_code == 422


@pytest.mark.parametrize("sql", [
    "DELETE FROM customers",
    "DROP TABLE accounts",
    "UPDATE accounts SET balance = 0",
    "SELECT 1; DELETE FROM customers",
    "SELECT * FROM sqlite_master",
    "PRAGMA table_info(customers)",
    "ATTACH DATABASE '/tmp/x.db' AS x",
    "SELECT load_extension('x')",
    "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM r) SELECT count(*) FROM r",
    "-- nothing",
])
def test_unsafe_sql_is_rejected(sql):
    with pytest.raises(nl2sql.UnsafeQuery):
        nl2sql.run(sql, main.DB_PATH)


def test_row_limit():
    result = nl2sql.run("SELECT * FROM transactions", main.DB_PATH)
    assert len(result["rows"]) == nl2sql.MAX_ROWS and result["truncated"]


def test_cheque_validation():
    good = {"cheque_number": "123456", "ifsc": "ABCD0123456", "cheque_date": str(date.today()),
            "amount": "10.50", "payee": "Asha", "signed": True}
    assert client.post("/api/cheque/validate", json=good).json()["valid"]
    bad = {**good, "cheque_date": str(date.today() - timedelta(days=91)), "signed": False}
    assert len(client.post("/api/cheque/validate", json=bad).json()["errors"]) == 2


@pytest.fixture
def fake_ollama():
    """Stands in for a real Ollama server and replies with a fixed string."""
    reply = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"response": reply["text"]}).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield reply, Ollama(f"http://127.0.0.1:{server.server_port}", "llama3.1")
    server.shutdown()


def test_llm_sql_is_unfenced_and_executed(fake_ollama):
    reply, model = fake_ollama
    reply["text"] = "```sql\nSELECT COUNT(*) FROM accounts\n```"
    assert nl2sql.run(nl2sql.to_sql("count accounts", model), main.DB_PATH)["rows"] == [[50]]


def test_llm_rag_answer(fake_ollama):
    reply, model = fake_ollama
    reply["text"] = "After 90 days [1]."
    assert rag.answer("When is a cheque stale?", main.retriever, model)["mode"] == "llm"


def test_llm_outage_falls_back():
    model = Ollama("http://127.0.0.1:1", "llama3.1", timeout=1)
    with pytest.raises(LLMError):
        model.generate("s", "p")
    assert rag.answer("When is a cheque stale?", main.retriever, model)["mode"] == "extractive"
