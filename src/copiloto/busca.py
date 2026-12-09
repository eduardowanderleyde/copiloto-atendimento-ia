"""RAG: busca semântica nas reclamações (embeddings do Hugging Face + Qdrant)."""

from functools import lru_cache

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

from .config import config


@lru_cache
def modelo_embeddings() -> TextEmbedding:
    """Modelo multilíngue (PT-BR) do Hugging Face, rodando em ONNX na CPU."""
    return TextEmbedding(config().modelo_embeddings)


@lru_cache
def cliente() -> QdrantClient:
    return QdrantClient(url=config().qdrant_url, timeout=30)


def vetorizar(textos: list[str]) -> list[list[float]]:
    return [v.tolist() for v in modelo_embeddings().embed(textos, batch_size=64)]


def total_indexado() -> int:
    if not cliente().collection_exists(config().colecao):
        return 0
    return cliente().count(config().colecao).count


def buscar(
    consulta: str,
    uf: str | None = None,
    categoria: str | None = None,
    apenas_atrasados: bool | None = None,
    motivo: str | None = None,
    k: int = 6,
) -> list[dict]:
    """Devolve as k reclamações mais parecidas com a consulta, com filtros opcionais."""
    filtros = []
    if uf:
        filtros.append(models.FieldCondition(key="uf", match=models.MatchValue(value=uf.upper())))
    if categoria:
        filtros.append(models.FieldCondition(key="categoria", match=models.MatchValue(value=categoria)))
    if apenas_atrasados is not None:
        filtros.append(models.FieldCondition(key="atrasou", match=models.MatchValue(value=apenas_atrasados)))
    if motivo:
        filtros.append(models.FieldCondition(key="motivo", match=models.MatchValue(value=motivo)))

    resposta = cliente().query_points(
        collection_name=config().colecao,
        query=vetorizar([consulta])[0],
        query_filter=models.Filter(must=filtros) if filtros else None,
        limit=k,
        with_payload=True,
    )
    return [{"score": round(p.score, 3), **p.payload} for p in resposta.points]
