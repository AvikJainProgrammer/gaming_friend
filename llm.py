"""Ollama LLM client for Gaming Friend."""

import httpx

OLLAMA_BASE = "http://localhost:11434"


def chat(messages: list[dict], model: str = "llama3.2:1b") -> str:
    """Send messages to Ollama and return the assistant's reply."""
    response = httpx.post(
        f"{OLLAMA_BASE}/api/chat",
        json={"model": model, "messages": messages, "stream": False},
        timeout=60.0,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]
