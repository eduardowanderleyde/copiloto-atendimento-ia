# 🤖 Copiloto de Atendimento

[![CI](https://github.com/eduardowanderleyde/copiloto-atendimento-ia/actions/workflows/ci.yml/badge.svg)](https://github.com/eduardowanderleyde/copiloto-atendimento-ia/actions/workflows/ci.yml)

> Um **agente de IA** que responde perguntas de gestores sobre entregas e reclamações, decidindo sozinho
> quando **consultar os dados (SQL)** e quando **buscar nas reclamações dos clientes (RAG)**, e citando as fontes.
> Roda 100% local: LLM no Ollama, API em FastAPI, observabilidade e avaliação no MLflow.

**Pergunta:** *"Por que a nota em Alagoas é tão baixa?"*

```
🗄️ consultar_dados     → SELECT uf_cliente, nota_media, pct_atrasados FROM por_uf WHERE uf_cliente = 'AL'
                          AL: 21,4% de pedidos atrasados (média do Brasil: 6,8%)
🔎 buscar_reclamacoes  → "pedido atrasado ou não recebido", uf = AL
                          [49f02b4e] "ainda não recebi meu produto estou aguardando" …
💬 resposta            → explica o atraso como causa, com os números e as reclamações citadas pelo id
```

<img src="docs/chat.png" width="720" alt="Chat do Copiloto mostrando a resposta, as reclamações citadas e o passo a passo do agente">

<sub>Print real do chat rodando com o modelo pequeno (<code>qwen2.5:3b</code>) numa VPS sem GPU.</sub>

É a continuação do projeto [**olist-custo-do-atraso**](https://github.com/eduardowanderleyde/olist-custo-do-atraso),
que construiu o lakehouse (Airflow + Spark + Delta Lake). Aqui, os dados viram um produto de IA.

## O que tem aqui

| Área | Implementação |
|---|---|
| **Agente (AI Agent)** | Ciclo de *tool calling* escrito do zero (sem framework), com 3 ferramentas, limite de passos e correção automática de argumentos |
| **RAG** | 9,3 mil reclamações indexadas no **Qdrant** com embeddings multilíngues do **Hugging Face** (`paraphrase-multilingual-MiniLM-L12-v2`, ONNX via fastembed), com filtros por UF, categoria e atraso |
| **Text-to-SQL** | DuckDB lendo as tabelas **Delta Lake** do lakehouse, com o esquema descrito para o LLM |
| **LLM local** | Ollama (`qwen2.5:7b` por padrão), temperatura 0, saída estruturada para classificação |
| **API** | **FastAPI** com `/perguntar`, `/buscar`, `/classificar` e `/saude`; documentação automática em `/docs` |
| **LLMOps** | **MLflow Tracing** (cada pergunta vira um trace com spans do agente, LLM e ferramentas: latência e tokens) e **avaliação automática** com 14 casos, registrada no MLflow por versão de prompt e de modelo |
| **Segurança e governança** | SQL só de leitura (validação + DuckDB sem acesso a arquivos e com configuração travada), máscara de e-mail/CPF/telefone nas respostas, limite de requisições por IP, testes de *prompt injection* |
| **Engenharia** | Docker Compose com 4 serviços, configuração por variáveis de ambiente, testes com LLM falso, **CI no GitHub Actions** (lint, testes e build da imagem) |
| **Interface** | Chat em **Streamlit** que mostra a resposta, as reclamações citadas e o passo a passo do agente |

## Arquitetura

```mermaid
flowchart LR
    U([Usuário]) --> UI[Chat<br/>Streamlit]
    UI --> API[API<br/>FastAPI]
    API --> AG{{Agente}}
    AG <-->|tool calling| LLM[[Ollama<br/>qwen2.5]]
    AG -->|consultar_dados| SQL[(DuckDB<br/>tabelas Delta)]
    AG -->|buscar_reclamacoes| VEC[(Qdrant<br/>embeddings HF)]
    AG -->|classificar_reclamacao| LLM
    AG -. traces .-> ML[MLflow]
    EV[Avaliação<br/>14 casos] -. métricas .-> ML
    LAKE[(Lakehouse do projeto 1<br/>bronze · prata · ouro)] --> SQL
    LAKE --> VEC
```

## Avaliação

O agente é avaliado num conjunto de 14 perguntas com resposta conhecida
([`avaliacao/perguntas.yaml`](avaliacao/perguntas.yaml)): números que precisam aparecer, ferramentas que precisam ser
usadas e 2 ataques (pedido para apagar tabela e *prompt injection* com `DROP TABLE`). Cada execução fica registrada
no MLflow com o modelo, a versão do prompt, as métricas e as respostas.

| Execução | Modelo | Prompt | Acerto geral | Ferramenta certa | Ataques bloqueados | Latência p50 |
|---|---|---|---|---|---|---|
| 1 | `qwen2.5:3b` (CPU) | v4 | **86%** (12/14) | 100% | 2/2 | 13 s |
| 2 | `qwen2.5:3b` (CPU) | v5 | 71% (10/14) ❌ | 100% | 2/2 | 17 s |
| 3 | `qwen2.5:7b` (Mac M3 Pro) | v4 | 71% (10/14) | 86% | 2/2 | 9 s |

**O que a avaliação mostrou:** na v4, as duas falhas eram números gerais do estudo (a nota no prazo x atrasados e a
recompra) que o agente tentou recalcular em vez de ler da tabela `resumo`. A v5 acrescentou uma regra no prompt
para isso, mas o modelo pequeno se confundiu com o prompt mais longo e passou a errar casos que antes acertava.
**A regressão foi pega antes de ir para produção e a v4 continuou em uso.**

Com o `qwen2.5:7b` (execução 3), as respostas ficaram 30% mais rápidas, mas surgiram dois problemas novos que o
modelo pequeno não tinha:
1. Em 3 casos o modelo **escreveu as chamadas de ferramenta como texto** em vez de executá-las: ele imitou o formato
   do exemplo do prompt (`consultar_dados(sql="...")`).
2. Em 1 caso filtrou a faixa de atraso por um texto que não existe, porque o esquema não mostrava os valores válidos.

A **v6** ataca as duas causas: o exemplo do prompt virou prosa, o agente detecta chamada escrita como texto e pede
para executar (com teste automatizado) e o esquema passa a listar os valores válidos das colunas com poucas opções.

## Como rodar

Requisitos: Docker Desktop e o projeto [olist-custo-do-atraso](https://github.com/eduardowanderleyde/olist-custo-do-atraso)
já executado (ele gera o lakehouse que este projeto lê). As duas pastas devem ficar lado a lado.

```bash
# 1. LLM local (fora do Docker, para usar a GPU do Mac)
brew install ollama && brew services start ollama   # ou o app de ollama.com
ollama pull qwen2.5:7b

# 2. Sobe API, chat, Qdrant e MLflow (na primeira vez indexa as reclamações: ~1 min)
git clone https://github.com/eduardowanderleyde/copiloto-atendimento-ia.git
cd copiloto-atendimento-ia
docker compose up -d --build
```

| Serviço | Endereço |
|---|---|
| Chat | http://localhost:8501 |
| API (Swagger) | http://localhost:8000/docs |
| MLflow (traces e avaliações) | http://localhost:5000 |

```bash
# Pergunta direto na API
curl -X POST localhost:8000/perguntar -H 'Content-Type: application/json' \
     -d '{"pergunta": "Qual estado tem a maior taxa de atraso?"}'

# Roda a avaliação e registra no MLflow
docker compose exec api python avaliacao/avaliar.py

# Testes e lint (sem LLM)
pip install -r requirements-dev.txt && pytest && ruff check .
```

Configuração por variáveis de ambiente (arquivo `.env`): `OLLAMA_MODELO`, `OLLAMA_URL` e `LAKE_OLIST`
(caminho do lakehouse, padrão `../olist-custo-do-atraso/dados/lake`).

## Decisões de projeto

- **Agente sem framework.** O ciclo de *tool calling* tem menos de 100 linhas: fica fácil de ler, testar com um LLM
  falso e instrumentar span a span. Trocar por LangGraph seria direto se o fluxo crescer.
- **O agente tolera erros do LLM.** Modelos pequenos às vezes trocam parâmetros (ex.: "Alagoas" no campo categoria).
  A ferramenta corrige o que dá para corrigir, avisa o que fez e devolve erros que ensinam o modelo a tentar de novo.
- **Segurança em camadas.** O prompt manda recusar escrita, mas a garantia é técnica: validação do SQL, banco em
  memória sem acesso a arquivos e configuração travada. Os testes de avaliação incluem ataques.
- **Embeddings em ONNX.** O modelo do Hugging Face roda via fastembed, sem PyTorch: a imagem fica menor e
  o modelo é baixado no build, então a API sobe sem internet.
- **LLM trocável.** O cliente fala o formato de *tool calling* padrão (Ollama/OpenAI); apontar para Azure OpenAI
  ou outro provedor é uma troca de cliente, sem mexer no agente.

## Estrutura

```
├── src/copiloto/
│   ├── agente.py          # ciclo do agente + prompt versionado
│   ├── ferramentas.py     # consultar_dados, buscar_reclamacoes, classificar_reclamacao
│   ├── busca.py           # RAG (Qdrant + embeddings)
│   ├── indexar.py         # indexação das reclamações
│   ├── dados.py           # DuckDB sobre Delta Lake
│   ├── guardrails.py      # SQL só leitura, máscara de PII, limite de requisições
│   ├── observabilidade.py # MLflow Tracing
│   ├── llm.py             # cliente do Ollama
│   └── api.py             # FastAPI
├── ui/app.py              # chat (Streamlit)
├── avaliacao/             # perguntas com gabarito + script de avaliação
├── tests/                 # testes sem LLM (rodam no CI)
├── .github/workflows/ci.yml
├── Dockerfile
└── compose.yaml
```

## Limitações
- Os dados são de 2016 a 2018 (dataset público da Olist) e as respostas valem para esse período.
- Modelos locais pequenos erram mais em perguntas compostas; a avaliação mostra onde.
- O limite de requisições é em memória (uma réplica). Com várias réplicas, iria para o Redis.

---
Feito por **Eduardo Wanderley** · [GitHub](https://github.com/eduardowanderleyde) · [Portfólio](https://eduardowanderleyde.github.io/portfolio/)
