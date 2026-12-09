"""Testa o ciclo do agente com um LLM falso (sem Ollama, sem dados)."""

import pytest

from copiloto import agente, ferramentas, llm
from copiloto.llm import RespostaLLM


def resposta(conteudo="", chamadas=None):
    return RespostaLLM(
        mensagem={"role": "assistant", "content": conteudo, "tool_calls": chamadas or []},
        latencia_ms=5,
        tokens_entrada=10,
        tokens_saida=5,
        chamadas_ferramenta=chamadas or [],
    )


def chamada(nome, **args):
    return {"function": {"name": nome, "arguments": args}}


@pytest.fixture
def llm_falso(monkeypatch):
    """Cada chamada ao LLM devolve a próxima resposta da fila."""
    fila = []
    monkeypatch.setattr(llm, "chat", lambda *a, **k: fila.pop(0))
    monkeypatch.setattr(ferramentas, "definicoes", lambda: [])
    return fila


def test_usa_ferramenta_e_cita_fonte(llm_falso, monkeypatch):
    def executar(nome, args):
        assert nome == "buscar_reclamacoes" and args["uf"] == "AL"
        return {"reclamacoes": [{"id": "abc12345", "texto": "não recebi", "uf": "AL"}]}

    monkeypatch.setattr(ferramentas, "executar", executar)
    llm_falso += [
        resposta(chamadas=[chamada("buscar_reclamacoes", consulta="atraso", uf="AL")]),
        resposta("Os clientes reclamam de entrega [abc12345]."),
    ]
    r = agente.responder("Por que AL reclama?")
    assert r.resposta == "Os clientes reclamam de entrega [abc12345]."
    assert [p.ferramenta for p in r.passos] == ["buscar_reclamacoes"]
    assert [f["id"] for f in r.fontes] == ["abc12345"]
    assert r.tokens_entrada == 20


def test_para_no_limite_de_passos(llm_falso, monkeypatch):
    monkeypatch.setattr(ferramentas, "executar", lambda n, a: {"linhas": []})
    llm_falso += [resposta(chamadas=[chamada("consultar_dados", sql="SELECT 1")]) for _ in range(20)]
    r = agente.responder("loop infinito?")
    assert "limite de passos" in r.resposta
    assert len(r.passos) == agente.config().max_passos


def test_mascara_pii_na_resposta(llm_falso):
    llm_falso.append(resposta("Fale com joao@exemplo.com"))
    assert "@" not in agente.responder("contato?").resposta


def test_normaliza_estado():
    assert ferramentas.normalizar_uf("Alagoas") == "AL"
    assert ferramentas.normalizar_uf("são paulo") == "SP"
    assert ferramentas.normalizar_uf("pe") == "PE"
    assert ferramentas.normalizar_uf("Atlântida") is None
