"""Cliente do Ollama (LLM local) com medição de latência e tokens."""

import time
from dataclasses import dataclass, field

import httpx

from .config import config


@dataclass
class RespostaLLM:
    mensagem: dict
    latencia_ms: int
    tokens_entrada: int = 0
    tokens_saida: int = 0
    chamadas_ferramenta: list[dict] = field(default_factory=list)


class LLMIndisponivel(RuntimeError):
    """O Ollama não respondeu."""


def chat(mensagens: list[dict], ferramentas: list[dict] | None = None, formato: dict | None = None) -> RespostaLLM:
    cfg = config()
    corpo = {
        "model": cfg.ollama_modelo,
        "messages": mensagens,
        "stream": False,
        "options": {"temperature": 0, "num_ctx": 8192},
    }
    if ferramentas:
        corpo["tools"] = ferramentas
    if formato:
        corpo["format"] = formato
    inicio = time.perf_counter()
    try:
        r = httpx.post(f"{cfg.ollama_url}/api/chat", json=corpo, timeout=cfg.ollama_timeout_s)
        r.raise_for_status()
    except httpx.HTTPError as erro:
        raise LLMIndisponivel(f"Ollama em {cfg.ollama_url}: {erro}") from erro
    dados = r.json()
    mensagem = dados["message"]
    return RespostaLLM(
        mensagem=mensagem,
        latencia_ms=int((time.perf_counter() - inicio) * 1000),
        tokens_entrada=dados.get("prompt_eval_count", 0),
        tokens_saida=dados.get("eval_count", 0),
        chamadas_ferramenta=mensagem.get("tool_calls") or [],
    )


def disponivel() -> bool:
    try:
        r = httpx.get(f"{config().ollama_url}/api/tags", timeout=5)
        return r.status_code == 200
    except httpx.HTTPError:
        return False
