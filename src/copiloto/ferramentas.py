"""As ferramentas que o agente pode usar: SQL nos dados, RAG nas reclamações e classificação."""

import json
from collections.abc import Callable
from functools import lru_cache
from typing import Any

from . import busca, dados, llm
from .guardrails import SQLBloqueado

MOTIVOS = {
    "atraso": "a entrega demorou ou passou do prazo, mas o produto chegou",
    "nao_recebido": "o cliente diz que não recebeu o pedido (ou nenhum item)",
    "incompleto": "chegou só parte do pedido, faltou item ou unidade",
    "produto_errado": "chegou produto diferente do comprado (modelo, cor, tamanho)",
    "defeito_qualidade": "produto quebrado, com defeito, avariado ou de má qualidade",
    "atendimento": "problema com vendedor, troca, devolução, reembolso ou suporte",
    "outro": "qualquer outro motivo ou texto sem motivo claro",
}


def consultar_dados(sql: str) -> dict:
    try:
        linhas = dados.consultar(sql)
    except SQLBloqueado as erro:
        return {"erro": f"consulta bloqueada pelos guardrails: {erro}"}
    except Exception as erro:  # erro de SQL volta para o LLM corrigir
        return {"erro": f"erro no SQL: {erro}"}
    return {"linhas": linhas, "total": len(linhas)}


ESTADOS = {
    "acre": "AC", "alagoas": "AL", "amapa": "AP", "amazonas": "AM", "bahia": "BA", "ceara": "CE",
    "distrito federal": "DF", "espirito santo": "ES", "goias": "GO", "maranhao": "MA", "mato grosso": "MT",
    "mato grosso do sul": "MS", "minas gerais": "MG", "para": "PA", "paraiba": "PB", "parana": "PR",
    "pernambuco": "PE", "piaui": "PI", "rio de janeiro": "RJ", "rio grande do norte": "RN",
    "rio grande do sul": "RS", "rondonia": "RO", "roraima": "RR", "santa catarina": "SC",
    "sao paulo": "SP", "sergipe": "SE", "tocantins": "TO",
}  # fmt: skip


def _sem_acento(texto: str) -> str:
    import unicodedata

    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn").lower().strip()


def normalizar_uf(valor: str | None) -> str | None:
    """Aceita 'AL', 'al' ou 'Alagoas'. Devolve a sigla ou None."""
    if not valor:
        return None
    if len(valor.strip()) == 2 and valor.strip().upper() in ESTADOS.values():
        return valor.strip().upper()
    return ESTADOS.get(_sem_acento(valor))


@lru_cache
def categorias() -> frozenset[str]:
    return frozenset(r["categoria"] for r in dados.consultar("SELECT DISTINCT categoria FROM pedidos"))


def buscar_reclamacoes(
    consulta: str = "", uf: str | None = None, categoria: str | None = None, apenas_atrasados: bool | None = None
) -> dict:
    avisos = []
    # modelos pequenos às vezes trocam os campos: corrige em vez de falhar
    if categoria and categoria not in categorias():
        if (sigla := normalizar_uf(categoria)) and not uf:
            uf = sigla
            avisos.append(f"'{categoria}' é um estado: usei uf={sigla}")
        else:
            avisos.append(f"categoria '{categoria}' não existe e foi ignorada")
        categoria = None
    if uf:
        sigla = normalizar_uf(uf)
        if not sigla:
            avisos.append(f"UF '{uf}' não reconhecida e foi ignorada")
        uf = sigla
    if not consulta.strip():
        consulta = "reclamação do cliente sobre o pedido"
        avisos.append("consulta vazia: usei uma busca genérica")

    achados = busca.buscar(consulta, uf=uf, categoria=categoria, apenas_atrasados=apenas_atrasados)
    return {
        **({"avisos": avisos} if avisos else {}),
        "filtros_usados": {"uf": uf, "categoria": categoria, "apenas_atrasados": apenas_atrasados},
        "reclamacoes": [
            {
                "id": a["pedido_id"][:8],
                "texto": a["texto"][:300],
                "uf": a["uf"],
                "nota": a["nota"],
                "dias_atraso": a["dias_atraso"],
                "categoria": a["categoria"],
            }
            for a in achados
        ],
    }


def classificar_reclamacao(texto: str) -> dict:
    lista = "\n".join(f"- {k}: {v}" for k, v in MOTIVOS.items())
    resposta = llm.chat(
        [
            {
                "role": "user",
                "content": f"Classifique o motivo PRINCIPAL desta reclamação de e-commerce entre:\n{lista}\n\n"
                f'Responda só com JSON {{"motivo": "<código>"}}.\n\nReclamação: """{texto[:1500]}"""',
            }
        ],
        formato={
            "type": "object",
            "properties": {"motivo": {"type": "string", "enum": list(MOTIVOS)}},
            "required": ["motivo"],
        },
    )
    motivo = json.loads(resposta.mensagem["content"]).get("motivo", "outro")
    return {"motivo": motivo if motivo in MOTIVOS else "outro", "descricao": MOTIVOS.get(motivo, MOTIVOS["outro"])}


EXECUTORES: dict[str, Callable[..., dict]] = {
    "consultar_dados": consultar_dados,
    "buscar_reclamacoes": buscar_reclamacoes,
    "classificar_reclamacao": classificar_reclamacao,
}


@lru_cache
def definicoes() -> list[dict]:
    """Esquemas no formato de tool calling (compatível com Ollama e OpenAI)."""
    return [
        {
            "type": "function",
            "function": {
                "name": "consultar_dados",
                "description": (
                    "Executa UMA consulta SQL (DuckDB, só SELECT) nas tabelas de pedidos da Olist e devolve "
                    "até 50 linhas. Use para números: taxas, médias, contagens, rankings. Percentuais já estão "
                    "em 0-100 nas colunas pct_*. Tabelas disponíveis:\n" + dados.esquema()
                ),
                "parameters": {
                    "type": "object",
                    "properties": {"sql": {"type": "string", "description": "consulta SELECT"}},
                    "required": ["sql"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "buscar_reclamacoes",
                "description": (
                    "Busca semântica nas reclamações escritas por clientes (nota 1 ou 2). Use para entender "
                    "POR QUE os clientes reclamam e para citar exemplos reais. Devolve até 6 reclamações."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "consulta": {"type": "string", "description": "o que procurar, em português"},
                        "uf": {"type": "string", "description": "sigla da UF do cliente, ex.: AL"},
                        "categoria": {"type": "string", "description": "categoria em português, ex.: moveis_decoracao"},
                        "apenas_atrasados": {"type": "boolean", "description": "true = só pedidos atrasados"},
                    },
                    "required": ["consulta"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "classificar_reclamacao",
                "description": "Classifica o motivo de UM texto de reclamação em uma de 7 categorias.",
                "parameters": {
                    "type": "object",
                    "properties": {"texto": {"type": "string"}},
                    "required": ["texto"],
                },
            },
        },
    ]


def executar(nome: str, argumentos: dict[str, Any]) -> dict:
    if nome not in EXECUTORES:
        return {"erro": f"ferramenta desconhecida: {nome}"}
    esperados = definicoes_por_nome()[nome]["parameters"]
    validos = {k: v for k, v in argumentos.items() if k in esperados["properties"]}
    faltando = [p for p in esperados.get("required", []) if p not in validos or validos[p] in ("", None)]
    if faltando and nome != "buscar_reclamacoes":
        return {
            "erro": f"faltou o parâmetro obrigatório {faltando}. Parâmetros aceitos: "
            + json.dumps(esperados["properties"], ensure_ascii=False)
        }
    return EXECUTORES[nome](**validos)


@lru_cache
def definicoes_por_nome() -> dict[str, dict]:
    return {d["function"]["name"]: d["function"] for d in definicoes()}
