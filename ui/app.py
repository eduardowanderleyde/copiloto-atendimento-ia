"""Chat do Copiloto de Atendimento (Streamlit), consumindo a API."""

import json
import os

import httpx
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000")
EXEMPLOS = [
    "Por que a nota em Alagoas é tão baixa?",
    "Qual estado tem a maior taxa de atraso?",
    "O que os clientes reclamam de móveis?",
    "Quanto a nota cai quando o pedido atrasa de 4 a 7 dias?",
]
ICONES = {"consultar_dados": "🗄️", "buscar_reclamacoes": "🔎", "classificar_reclamacao": "🏷️"}

st.set_page_config(page_title="Copiloto de Atendimento", page_icon="🤖", layout="centered")
st.title("🤖 Copiloto de Atendimento")
st.caption("Agente de IA com RAG sobre ~96 mil pedidos da Olist · LLM local (Ollama)")

with st.sidebar:
    st.subheader("Status")
    try:
        saude = httpx.get(f"{API}/saude", timeout=10).json()
        st.write(("🟢" if saude["llm"]["disponivel"] else "🔴") + f" LLM `{saude['llm']['modelo']}`")
        st.write(f"🔎 {saude['rag']['reclamacoes_indexadas']:,} reclamações indexadas".replace(",", "."))
        st.write(("🟢" if saude["tracing_mlflow"] else "⚪") + " Tracing no MLflow")
    except httpx.HTTPError:
        st.error("API fora do ar")
    st.divider()
    st.markdown("[API (docs)](http://localhost:8000/docs) · [MLflow](http://localhost:5000)")

if "historico" not in st.session_state:
    st.session_state.historico = []


def prazo(dias: int) -> str:
    if dias > 0:
        return f"⏰ {dias} dias de atraso"
    return "entregue no dia prometido" if dias == 0 else f"entregue {-dias} dias antes do prazo"


def mostrar(r: dict) -> None:
    st.markdown(r["resposta"])
    if r.get("fontes"):
        with st.expander(f"📎 {len(r['fontes'])} reclamações citadas"):
            for f in r["fontes"]:
                st.markdown(f"**[{f['id']}]** · {f['uf']} · nota {f['nota']} · {prazo(f['dias_atraso'])}")
                st.caption(f["texto"])
    with st.expander(f"🧠 Como o agente chegou nisso ({len(r['passos'])} passos, {r['latencia_ms'] / 1000:.1f}s)"):
        for p in r["passos"]:
            st.markdown(f"{ICONES.get(p['ferramenta'], '🔧')} **{p['ferramenta']}** · {p['latencia_ms']} ms")
            st.code(json.dumps(p["argumentos"], ensure_ascii=False, indent=1), language="json")
        st.caption(
            f"modelo {r['modelo']} · prompt {r['versao_prompt']} · "
            f"tokens {r['tokens_entrada']} entrada / {r['tokens_saida']} saída"
        )


for item in st.session_state.historico:
    with st.chat_message(item["papel"]):
        mostrar(item["conteudo"]) if item["papel"] == "assistant" else st.markdown(item["conteudo"])

colunas = st.columns(2)
escolhida = None
if not st.session_state.historico:
    for i, ex in enumerate(EXEMPLOS):
        if colunas[i % 2].button(ex, use_container_width=True):
            escolhida = ex

pergunta = st.chat_input("Pergunte sobre entregas, notas ou reclamações…") or escolhida
if pergunta:
    st.session_state.historico.append({"papel": "user", "conteudo": pergunta})
    with st.chat_message("user"):
        st.markdown(pergunta)
    with st.chat_message("assistant"), st.spinner("Consultando dados e reclamações…"):
        try:
            resp = httpx.post(f"{API}/perguntar", json={"pergunta": pergunta}, timeout=300)
            resp.raise_for_status()
            r = resp.json()
            mostrar(r)
            st.session_state.historico.append({"papel": "assistant", "conteudo": r})
        except httpx.HTTPStatusError as erro:
            st.error(erro.response.json().get("detail", str(erro)))
        except httpx.HTTPError as erro:
            st.error(f"Não consegui falar com a API: {erro}")
