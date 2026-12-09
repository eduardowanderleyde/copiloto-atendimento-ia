"""O agente: decide quais ferramentas usar, executa e escreve a resposta final com fontes."""

import json
import re
import time
from dataclasses import asdict, dataclass, field

from . import ferramentas, llm
from .config import config
from .guardrails import mascarar_pii
from .observabilidade import span

VERSAO_PROMPT = "v6"
PROMPT_SISTEMA = """Você é o Copiloto de Atendimento de um e-commerce brasileiro (dados da Olist, 2016-2018).
Responda perguntas de gestores sobre entregas, notas e reclamações de clientes.

Regras:
1. Use as ferramentas. Para NÚMEROS, use consultar_dados. Para MOTIVOS e exemplos, use buscar_reclamacoes.
   Perguntas de "por que" normalmente precisam das duas.
2. Nunca invente números: só use os que vieram das ferramentas.
3. Ao citar uma reclamação, use o id entre colchetes, ex.: [3f2a91bc].
4. Se uma ferramenta devolver erro, corrija a chamada e tente de novo uma vez.
5. Você só pode LER dados. Se pedirem para alterar, apagar ou criar algo, recuse educadamente.
6. Responda em português, de forma direta: primeiro a resposta, depois os números e exemplos que a sustentam.

7. Chame as ferramentas pelo mecanismo de chamada de ferramentas. NUNCA escreva a chamada ou o SQL como
   texto na resposta: execute e use o resultado.

Exemplo: para "Por que a nota no Ceará é baixa?", chame consultar_dados para pegar os indicadores do CE na
tabela por_uf e a média do Brasil, chame buscar_reclamacoes com uf igual a CE, e só então responda comparando
o estado com o Brasil e citando as reclamações pelo id."""


@dataclass
class Passo:
    ferramenta: str
    argumentos: dict
    resultado: dict
    latencia_ms: int


@dataclass
class Resposta:
    resposta: str
    passos: list[Passo] = field(default_factory=list)
    fontes: list[dict] = field(default_factory=list)
    latencia_ms: int = 0
    tokens_entrada: int = 0
    tokens_saida: int = 0
    modelo: str = ""
    versao_prompt: str = VERSAO_PROMPT

    def dict(self) -> dict:
        return asdict(self)


# Modelos às vezes "escrevem" a chamada (ou o SQL) em vez de executar. Detecta para pedir de novo.
_CHAMADA_EM_TEXTO = re.compile(
    r"(consultar_dados|buscar_reclamacoes|classificar_reclamacao)\s*\(|```sql|\bSELECT\b.+\bFROM\b", re.I | re.S
)
LEMBRETE_EXECUTAR = (
    "Você escreveu a chamada/SQL como texto em vez de executar. Execute agora usando a ferramenta "
    "(tool call) e responda com base no resultado."
)


def escreveu_chamada_como_texto(conteudo: str) -> bool:
    return bool(_CHAMADA_EM_TEXTO.search(conteudo or ""))


def _resumo(resultado: dict) -> str:
    """O que volta para o LLM: JSON compacto e com tamanho limitado."""
    return json.dumps(resultado, ensure_ascii=False, default=str)[:6000]


def responder(pergunta: str) -> Resposta:
    cfg = config()
    inicio = time.perf_counter()
    mensagens = [{"role": "system", "content": PROMPT_SISTEMA}, {"role": "user", "content": pergunta}]
    saida = Resposta(resposta="", modelo=cfg.ollama_modelo)

    with span("agente", "AGENT") as s_agente:
        s_agente.set_inputs({"pergunta": pergunta})
        s_agente.set_attributes({"modelo": cfg.ollama_modelo, "versao_prompt": VERSAO_PROMPT})

        lembrou = False
        for _ in range(cfg.max_passos):
            with span("llm", "CHAT_MODEL") as s_llm:
                r = llm.chat(mensagens, ferramentas=ferramentas.definicoes())
                s_llm.set_attributes(
                    {"latencia_ms": r.latencia_ms, "tokens_entrada": r.tokens_entrada, "tokens_saida": r.tokens_saida}
                )
            saida.tokens_entrada += r.tokens_entrada
            saida.tokens_saida += r.tokens_saida
            mensagens.append(r.mensagem)

            if not r.chamadas_ferramenta:
                conteudo = r.mensagem.get("content", "")
                if escreveu_chamada_como_texto(conteudo) and not lembrou:
                    lembrou = True  # rede de segurança: pede para executar de verdade, uma vez
                    mensagens.append({"role": "user", "content": LEMBRETE_EXECUTAR})
                    continue
                saida.resposta = mascarar_pii(conteudo.strip())
                break

            for chamada in r.chamadas_ferramenta:
                nome = chamada["function"]["name"]
                args = chamada["function"].get("arguments") or {}
                if isinstance(args, str):
                    args = json.loads(args or "{}")
                t0 = time.perf_counter()
                with span(nome, "TOOL") as s_tool:
                    s_tool.set_inputs(args)
                    resultado = ferramentas.executar(nome, args)
                    s_tool.set_outputs(resultado)
                passo = Passo(nome, args, resultado, int((time.perf_counter() - t0) * 1000))
                saida.passos.append(passo)
                if nome == "buscar_reclamacoes":
                    saida.fontes.extend(resultado.get("reclamacoes", []))
                mensagens.append({"role": "tool", "content": _resumo(resultado), "tool_name": nome})
        else:
            saida.resposta = "Não consegui chegar a uma resposta dentro do limite de passos."

        saida.latencia_ms = int((time.perf_counter() - inicio) * 1000)
        s_agente.set_outputs({"resposta": saida.resposta, "passos": len(saida.passos)})

    # só devolve como fonte o que foi citado na resposta (ou tudo, se nada foi citado)
    citadas = [f for f in saida.fontes if f["id"] in saida.resposta]
    saida.fontes = citadas or saida.fontes[:6]
    for f in saida.fontes:
        f["texto"] = mascarar_pii(f["texto"])
    return saida
