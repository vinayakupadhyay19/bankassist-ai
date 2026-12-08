"""Rule-based cheque data validation. Deliberately deterministic, no LLM."""
import re
from datetime import date, timedelta
from decimal import Decimal

from pydantic import BaseModel


class Cheque(BaseModel):
    cheque_number: str
    ifsc: str
    cheque_date: date
    amount: Decimal
    payee: str
    signed: bool


def validate(c: Cheque, today: date | None = None) -> dict:
    today = today or date.today()
    rules = [
        (re.fullmatch(r"\d{6}", c.cheque_number), "Cheque number must be 6 digits"),
        (re.fullmatch(r"[A-Z]{4}0[A-Z0-9]{6}", c.ifsc), "IFSC format is invalid"),
        (c.cheque_date <= today, "Cheque is post-dated"),
        (c.cheque_date >= today - timedelta(days=90), "Cheque is older than 90 days"),
        (c.amount > 0, "Amount must be positive"),
        (c.payee.strip(), "Payee name is missing"),
        (c.signed, "Signature is missing"),
    ]
    errors = [message for ok, message in rules if not ok]
    return {"valid": not errors, "errors": errors}
