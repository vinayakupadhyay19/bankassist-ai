"""Natural language to SQL. Model output is untrusted, so the database enforces safety."""
import re
import sqlite3
import time
from pathlib import Path

from .db import SCHEMA

MAX_ROWS = 100
TIMEOUT_SECONDS = 2.0
TABLES = {"customers", "accounts", "transactions"}
FUNCTIONS = {"count", "sum", "avg", "min", "max", "round", "total", "coalesce",
             "upper", "lower", "length", "substr", "date", "strftime", "like"}
SYSTEM = ("Write one SQLite SELECT statement for the question. Return only SQL, "
          "no explanation. Schema:\n" + SCHEMA)

# Used when no LLM is configured: (pattern, SQL)
TEMPLATES = [
    (r"how many customers", "SELECT COUNT(*) AS customers FROM customers"),
    (r"(deceased|fraud)", "SELECT id, name, city, status FROM customers "
                          "WHERE status <> 'ACTIVE' ORDER BY id"),
    (r"total balance.*(city|cities)", "SELECT c.city, ROUND(SUM(a.balance), 2) AS total_balance "
        "FROM customers c JOIN accounts a ON a.customer_id = c.id GROUP BY c.city ORDER BY total_balance DESC"),
    (r"(top|highest).*balance", "SELECT c.name, a.type, a.balance FROM accounts a "
        "JOIN customers c ON c.id = a.customer_id ORDER BY a.balance DESC LIMIT 5"),
    (r"(monthly|per month).*transaction", "SELECT strftime('%Y-%m', txn_date) AS month, COUNT(*) AS txns, "
        "ROUND(SUM(amount), 2) AS volume FROM transactions GROUP BY month ORDER BY month"),
]


class UnsafeQuery(ValueError):
    pass


def to_sql(question: str, llm=None) -> str:
    if llm:
        raw = llm.generate(SYSTEM, question)
        fenced = re.search(r"```(?:sql)?\s*(.*?)```", raw, re.S | re.I)
        return (fenced.group(1) if fenced else raw).strip()
    for pattern, sql in TEMPLATES:
        if re.search(pattern, question, re.I):
            return sql
    raise UnsafeQuery("No template matches this question. Set OLLAMA_URL for free-form questions.")


def _authorize(action, arg1, arg2, _db, _source):
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ and arg1 in TABLES:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and arg2.lower() in FUNCTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def run(sql: str, db_path: Path) -> dict:
    """Read-only connection + allow-list authorizer + time and row limits."""
    con = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        con.set_authorizer(_authorize)
        deadline = time.monotonic() + TIMEOUT_SECONDS
        con.set_progress_handler(lambda: time.monotonic() > deadline, 1000)
        cur = con.execute(sql)  # sqlite3 rejects multiple statements
        if cur.description is None:
            raise UnsafeQuery("Only SELECT queries are allowed")
        rows = cur.fetchmany(MAX_ROWS + 1)
        return {"sql": sql, "columns": [d[0] for d in cur.description],
                "rows": [list(r) for r in rows[:MAX_ROWS]], "truncated": len(rows) > MAX_ROWS}
    except (sqlite3.Error, sqlite3.Warning) as exc:
        raise UnsafeQuery(f"Query rejected: {exc}") from exc
    finally:
        con.close()
