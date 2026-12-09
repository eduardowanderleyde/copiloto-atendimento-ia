"""Observabilidade com MLflow Tracing. Se o MLflow estiver fora do ar, o agente segue funcionando."""

import logging
import time
from contextlib import contextmanager

import httpx

from .config import config

log = logging.getLogger("copiloto")
_ativo = False
_ultima_tentativa = 0.0
INTERVALO_RECONEXAO_S = 60


def garantir() -> bool:
    """Tenta (re)ligar o tracing no máximo uma vez por minuto, sem travar as requisições."""
    if _ativo or time.monotonic() - _ultima_tentativa < INTERVALO_RECONEXAO_S:
        return _ativo
    return iniciar()


def iniciar() -> bool:
    """Liga o tracing se o servidor do MLflow responder."""
    global _ativo, _ultima_tentativa
    _ultima_tentativa = time.monotonic()
    uri = config().mlflow_tracking_uri
    try:
        httpx.get(f"{uri}/health", timeout=3).raise_for_status()
    except httpx.HTTPError:
        log.warning("MLflow indisponível em %s: tracing desligado", uri)
        _ativo = False
        return False
    import mlflow

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(config().mlflow_experimento)
    _ativo = True
    return True


def ativo() -> bool:
    return _ativo


class _SpanNulo:
    def set_inputs(self, *_):
        pass

    def set_outputs(self, *_):
        pass

    def set_attributes(self, *_):
        pass


@contextmanager
def span(nome: str, tipo: str = "UNKNOWN"):
    """Abre um span do MLflow (ou um span vazio, se o tracing estiver desligado)."""
    if not _ativo:
        yield _SpanNulo()
        return
    import mlflow

    with mlflow.start_span(name=nome, span_type=tipo) as s:
        yield s
