"""API do Copiloto (FastAPI). Documentação interativa em /docs."""

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from . import agente, busca, dados, ferramentas, llm, observabilidade
from .config import config
from .guardrails import LimiteDeRequisicoes
from .indexar import indexar

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("copiloto")


@asynccontextmanager
async def ciclo_de_vida(_: FastAPI):
    dados.conexao()  # carrega as tabelas Delta em memória
    if busca.total_indexado() == 0:
        log.info("Coleção vazia: indexando reclamações (cerca de 1 minuto)...")
        indexar()
    observabilidade.iniciar()
    yield


app = FastAPI(
    title="Copiloto de Atendimento",
    description="Agente de IA com RAG sobre ~96 mil pedidos da Olist: responde perguntas usando SQL e reclamações.",
    version="1.0.0",
    lifespan=ciclo_de_vida,
)
_limite = LimiteDeRequisicoes(config().limite_requisicoes_por_minuto)


def limitar(request: Request) -> None:
    if not _limite.permitir(request.client.host if request.client else "anonimo"):
        raise HTTPException(429, "Muitas requisições: tente de novo em 1 minuto.")


class Pergunta(BaseModel):
    pergunta: str = Field(..., min_length=3, max_length=1000, examples=["Por que a nota em Alagoas é tão baixa?"])


class Busca(BaseModel):
    consulta: str = Field(..., min_length=2, max_length=500, examples=["produto chegou quebrado"])
    uf: str | None = Field(None, examples=["SP"])
    categoria: str | None = None
    apenas_atrasados: bool | None = None


class Texto(BaseModel):
    texto: str = Field(..., min_length=3, max_length=3000, examples=["Comprei 2 unidades e só veio 1"])


@app.get("/saude")
def saude() -> dict:
    return {
        "status": "ok",
        "llm": {"disponivel": llm.disponivel(), "modelo": config().ollama_modelo},
        "rag": {"reclamacoes_indexadas": busca.total_indexado()},
        "tabelas": list(dados.TABELAS),
        "tracing_mlflow": observabilidade.ativo(),
    }


@app.post("/perguntar", dependencies=[Depends(limitar)])
def perguntar(corpo: Pergunta) -> dict:
    observabilidade.garantir()
    try:
        return agente.responder(corpo.pergunta).dict()
    except llm.LLMIndisponivel as erro:
        raise HTTPException(503, f"LLM indisponível: {erro}") from erro


@app.post("/buscar", dependencies=[Depends(limitar)])
def buscar(corpo: Busca) -> dict:
    return {"resultados": busca.buscar(corpo.consulta, corpo.uf, corpo.categoria, corpo.apenas_atrasados)}


@app.post("/classificar", dependencies=[Depends(limitar)])
def classificar(corpo: Texto) -> dict:
    try:
        return ferramentas.classificar_reclamacao(corpo.texto)
    except llm.LLMIndisponivel as erro:
        raise HTTPException(503, f"LLM indisponível: {erro}") from erro
