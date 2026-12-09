"""Guardrails: SQL só de leitura, máscara de dados pessoais e limite de requisições."""

import re
import time
from collections import defaultdict, deque

PROIBIDAS = re.compile(
    r"\b(insert|update|delete|drop|create|alter|attach|detach|copy|pragma|install|load|export|import|"
    r"call|set|reset|vacuum|checkpoint|truncate|replace|grant|revoke|begin|commit|rollback)\b",
    re.IGNORECASE,
)
FUNCOES_DE_ARQUIVO = re.compile(r"\b(read_\w+|glob|delta_scan|parquet_scan)\s*\(", re.IGNORECASE)


class SQLBloqueado(ValueError):
    """SQL recusado pelos guardrails."""


def validar_sql(sql: str, max_linhas: int = 50) -> str:
    """Aceita só um SELECT/WITH de leitura e devolve a consulta com limite de linhas."""
    limpo = re.sub(r"--[^\n]*|/\*.*?\*/", " ", sql, flags=re.DOTALL).strip().rstrip(";").strip()
    if not limpo:
        raise SQLBloqueado("consulta vazia")
    if ";" in limpo:
        raise SQLBloqueado("só é permitida uma consulta por vez")
    if not re.match(r"^(select|with)\b", limpo, re.IGNORECASE):
        raise SQLBloqueado("só consultas de leitura (SELECT) são permitidas")
    if m := PROIBIDAS.search(limpo):
        raise SQLBloqueado(f"comando não permitido: {m.group(1).upper()}")
    if FUNCOES_DE_ARQUIVO.search(limpo):
        raise SQLBloqueado("leitura de arquivos não é permitida")
    return f"SELECT * FROM ({limpo}) AS consulta LIMIT {int(max_linhas)}"


_PII = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[e-mail]"),
    (re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b"), "[cpf]"),
    (re.compile(r"\(?\b\d{2}\)?\s?9?\d{4}-?\d{4}\b"), "[telefone]"),
]


def mascarar_pii(texto: str) -> str:
    """Esconde e-mail, CPF e telefone antes de devolver texto ao usuário."""
    for padrao, troca in _PII:
        texto = padrao.sub(troca, texto)
    return texto


class LimiteDeRequisicoes:
    """Janela deslizante de 60 s por chave (ex.: IP do cliente)."""

    def __init__(self, por_minuto: int):
        self.por_minuto = por_minuto
        self._historico: dict[str, deque] = defaultdict(deque)

    def permitir(self, chave: str, agora: float | None = None) -> bool:
        agora = time.monotonic() if agora is None else agora
        fila = self._historico[chave]
        while fila and agora - fila[0] > 60:
            fila.popleft()
        if len(fila) >= self.por_minuto:
            return False
        fila.append(agora)
        return True
