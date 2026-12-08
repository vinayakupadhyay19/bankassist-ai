"""Synthetic banking database. All data is randomly generated."""
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

SCHEMA = """
CREATE TABLE customers(id INTEGER PRIMARY KEY, name TEXT, city TEXT,
    status TEXT CHECK(status IN ('ACTIVE','DECEASED','FRAUD_FLAG')));
CREATE TABLE accounts(id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id),
    type TEXT CHECK(type IN ('SAVINGS','CURRENT')), balance REAL);
CREATE TABLE transactions(id INTEGER PRIMARY KEY, account_id INTEGER REFERENCES accounts(id),
    amount REAL, direction TEXT CHECK(direction IN ('CREDIT','DEBIT')), txn_date TEXT);
CREATE INDEX idx_txn_account_date ON transactions(account_id, txn_date);
"""


def build(path: Path) -> Path:
    rng = random.Random(42)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    cities = ["Lucknow", "Pune", "Mumbai", "Delhi", "Chennai"]
    for cid in range(1, 51):
        status = "DECEASED" if cid % 17 == 0 else "FRAUD_FLAG" if cid % 13 == 0 else "ACTIVE"
        con.execute("INSERT INTO customers VALUES(?,?,?,?)",
                    (cid, f"Customer {cid:03d}", rng.choice(cities), status))
        con.execute("INSERT INTO accounts VALUES(?,?,?,?)",
                    (cid, cid, rng.choice(["SAVINGS", "CURRENT"]), round(rng.uniform(1000, 500000), 2)))
    for tid in range(1, 1001):
        con.execute("INSERT INTO transactions VALUES(?,?,?,?,?)",
                    (tid, rng.randint(1, 50), round(rng.uniform(100, 50000), 2),
                     rng.choice(["CREDIT", "DEBIT"]),
                     str(date(2026, 1, 1) + timedelta(days=rng.randint(0, 300)))))
    con.commit()
    con.close()
    return path
