"""Optional Llama access through Ollama. Disabled unless OLLAMA_URL is set."""
import os

import httpx


class LLMError(RuntimeError):
    pass


class Ollama:
    def __init__(self, url: str, model: str, timeout: float = 120.0):
        self.url, self.model, self.timeout = url.rstrip("/"), model, timeout

    def generate(self, system: str, prompt: str) -> str:
        try:
            r = httpx.post(
                f"{self.url}/api/generate",
                json={"model": self.model, "system": system, "prompt": prompt,
                      "stream": False, "options": {"temperature": 0}},
                timeout=self.timeout,
            )
            r.raise_for_status()
            return r.json()["response"].strip()
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc


def from_env() -> Ollama | None:
    url = os.getenv("OLLAMA_URL")
    return Ollama(url, os.getenv("OLLAMA_MODEL", "llama3.1")) if url else None
