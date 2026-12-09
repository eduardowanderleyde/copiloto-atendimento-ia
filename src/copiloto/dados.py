"""Acesso de leitura às tabelas do lakehouse (Delta Lake) via DuckDB, sem Spark."""

import os
from functools import lru_cache

import duckdb
from deltalake import DeltaTable

from .config import config
from .guardrails import validar_sql

# Tabelas que o agente pode consultar, com uma descrição para o LLM entender o que tem em cada uma
TABELAS = {
    "pedidos": ("prata/pedidos_entregues", "um pedido entregue por linha (2016-2018)"),
    "por_uf": ("ouro/por_uf", "indicadores por UF do cliente"),
    "por_categoria": ("ouro/por_categoria", "indicadores por categoria de produto (>= 300 pedidos)"),
    "por_faixa_atraso": ("ouro/impacto_por_faixa", "nota, reclamação e recompra por faixa de atraso"),
    "por_rota": ("ouro/por_rota", "vendedor e cliente na mesma UF ou não"),
    "por_vendedor": ("ouro/por_vendedor", "indicadores por vendedor"),
    "pesquisa_x_entrega": ("ouro/pesquisa_x_entrega", "nota de quem avaliou antes x depois de receber"),
    "resumo": ("ouro/resumo_custo_atraso", "números principais do estudo (1 linha)"),
}

COLUNAS_OCULTAS = {"_ingerido_em", "comentario", "cliente_id"}  # texto livre e identificador ficam no RAG


@lru_cache
def conexao() -> duckdb.DuckDBPyConnection:
    """Carrega as tabelas Delta em memória e fecha o acesso a arquivos e extensões."""
    con = duckdb.connect(":memory:")
    for nome, (caminho, _) in TABELAS.items():
        tabela = DeltaTable(os.path.join(config().lake_dir, caminho)).to_pyarrow_table()
        colunas = [c for c in tabela.column_names if c not in COLUNAS_OCULTAS]
        con.register(f"_{nome}", tabela.select(colunas))
        con.execute(f"CREATE TABLE {nome} AS SELECT * FROM _{nome}")
        con.unregister(f"_{nome}")
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")
    return con


def esquema() -> str:
    """Descrição das tabelas e colunas, usada no prompt da ferramenta de SQL."""
    con = conexao()
    linhas = []
    for nome, (_, descricao) in TABELAS.items():
        cols = con.execute(
            "SELECT column_name, data_type FROM information_schema.columns WHERE table_name = ?", [nome]
        ).fetchall()
        partes = []
        for c, t in cols:
            parte = f"{c} {t.lower()}"
            if t.upper() == "VARCHAR":
                valores = con.execute(f'SELECT DISTINCT "{c}" FROM {nome} WHERE "{c}" IS NOT NULL LIMIT 13').fetchall()
                if len(valores) <= 12:  # poucos valores: mostra os válidos para o LLM filtrar certo
                    parte += " [" + ", ".join(sorted(f"'{v[0]}'" for v in valores)) + "]"
            partes.append(parte)
        linhas.append(f"- {nome} ({descricao}): " + ", ".join(partes))
    return "\n".join(linhas)


def consultar(sql: str) -> list[dict]:
    """Executa um SELECT validado pelos guardrails e devolve as linhas como dicionários."""
    seguro = validar_sql(sql, config().max_linhas_sql)
    cursor = conexao().cursor()  # cursor próprio: seguro para várias requisições ao mesmo tempo
    resultado = cursor.execute(seguro)
    colunas = [d[0] for d in resultado.description]
    return [dict(zip(colunas, linha, strict=True)) for linha in resultado.fetchall()]


def existe_tabela(caminho: str) -> bool:
    """Uma tabela Delta existe se tem a pasta _delta_log (o deltalake não lida bem com caminho ausente)."""
    return os.path.isdir(os.path.join(caminho, "_delta_log"))


def reclamacoes() -> list[dict]:
    """Reclamações escritas (nota 1-2) com o motivo classificado pela IA, quando existir."""
    base = os.path.join(config().lake_dir, "ouro")
    df = DeltaTable(f"{base}/reclamacoes").to_pandas()
    classificadas = f"{base}/reclamacoes_classificadas"
    # a etapa de IA do projeto 1 é opcional: sem ela, o motivo fica vazio
    if existe_tabela(classificadas):
        motivos = DeltaTable(classificadas).to_pandas()[["pedido_id", "motivo"]]
        df = df.merge(motivos, on="pedido_id", how="left")
    else:
        df["motivo"] = None
    df["motivo"] = df["motivo"].astype(object).where(df["motivo"].notna(), None)
    return df.to_dict("records")
