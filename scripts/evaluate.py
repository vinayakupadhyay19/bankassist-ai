"""Retrieval accuracy on a small hand-written question set. Run: python -m scripts.evaluate"""
from pathlib import Path

from app.rag import Retriever, load_chunks

CASES = [
    ("When is a cheque considered stale?", "Stale cheques"),
    ("Can I deposit a post-dated cheque early?", "Post-dated cheques"),
    ("What happens if the signature does not match?", "Signature mismatch"),
    ("What happens to accounts of a deceased customer?", "Deceased customers"),
    ("How are fraud flagged transfers handled?", "Fraud flagged accounts"),
    ("Who approves removing a restriction?", "Removing a restriction"),
    ("Which documents are required to open an account?", "Documents required"),
    ("How often is KYC re-verified?", "Periodic re-verification"),
]

if __name__ == "__main__":
    r = Retriever(load_chunks(Path(__file__).resolve().parent.parent / "data" / "docs"))
    passed = 0
    for question, expected in CASES:
        hits = r.search(question)
        ok = bool(hits) and hits[0][0].section == expected
        passed += ok
        print("PASS" if ok else "FAIL", question)
    print(f"top-1 accuracy: {passed}/{len(CASES)}")
