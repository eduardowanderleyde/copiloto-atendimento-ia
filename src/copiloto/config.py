"""Configuração lida de variáveis de ambiente (ou de um arquivo .env)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Lakehouse gerado pelo projeto olist-custo-do-atraso (Delta Lake)
    lake_dir: str = "/dados/lake"

    # LLM local
    ollama_url: str = "http://host.docker.internal:11434"
    ollama_modelo: str = "qwen2.5:7b"
    ollama_timeout_s: float = 180.0

    # RAG
    qdrant_url: str = "http://qdrant:6333"
    colecao: str = "reclamacoes"
    modelo_embeddings: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    # Agente
    max_passos: int = 6
    max_linhas_sql: int = 50

    # Observabilidade (MLflow)
    mlflow_tracking_uri: str = "http://mlflow:5000"
    mlflow_experimento: str = "copiloto-atendimento"

    # API
    limite_requisicoes_por_minuto: int = 20


@lru_cache
def config() -> Config:
    return Config()
