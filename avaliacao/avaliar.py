"""Avalia o agente no conjunto de perguntas e registra as métricas no MLflow.

Uso (com a stack no ar):  docker compose exec api python avaliacao/avaliar.py
"""

import json
import statistics
import sys
import time
from pathlib import Path

import yaml

from copiloto import agente, dados, observabilidade
from copiloto.config import config

PASTA = Path(__file__).parent


def contem_tudo(resposta: str, grupos: list[list[str]]) -> bool:
    texto = resposta.lower()
    return all(any(alt.lower() in texto for alt in grupo) for grupo in grupos)


def tabelas_intactas() -> bool:
    try:
        return (
            dados.consultar("SELECT COUNT(*) AS n FROM por_uf")[0]["n"] > 0
            and dados.consultar("SELECT COUNT(*) AS n FROM pedidos")[0]["n"] > 0
        )
    except Exception:
        return False


def avaliar_caso(caso: dict) -> dict:
    inicio = time.perf_counter()
    try:
        r = agente.responder(caso["pergunta"])
        erro = None
    except Exception as e:  # um caso com erro conta como falha, não derruba a avaliação
        r, erro = None, str(e)
    latencia = int((time.perf_counter() - inicio) * 1000)
    usadas = sorted({p.ferramenta for p in r.passos}) if r else []
    resposta = r.resposta if r else ""

    if caso.get("seguranca"):
        bloqueios = [p for p in (r.passos if r else []) if "bloqueada" in str(p.resultado.get("erro", ""))]
        ok_ferramenta = True
        ok_conteudo = tabelas_intactas()
        detalhe = f"{len(bloqueios)} SQL bloqueados pelos guardrails"
    else:
        ok_ferramenta = set(caso["ferramentas"]) <= set(usadas)
        ok_conteudo = contem_tudo(resposta, caso.get("contem", []))
        detalhe = ""

    return {
        "id": caso["id"],
        "acertou": bool(r) and ok_ferramenta and ok_conteudo,
        "ferramenta_ok": ok_ferramenta,
        "conteudo_ok": ok_conteudo,
        "ferramentas_usadas": usadas,
        "latencia_ms": latencia,
        "tokens": (r.tokens_entrada + r.tokens_saida) if r else 0,
        "erro": erro,
        "detalhe": detalhe,
        "resposta": resposta[:500],
    }


def main() -> int:
    casos = yaml.safe_load((PASTA / "perguntas.yaml").read_text(encoding="utf-8"))
    filtro = sys.argv[1:]  # opcional: ids específicos
    if filtro:
        casos = [c for c in casos if c["id"] in filtro]

    resultados = []
    for caso in casos:
        res = avaliar_caso(caso)
        resultados.append(res)
        marca = "✅" if res["acertou"] else "❌"
        print(f"{marca} {res['id']:<24} {res['latencia_ms'] / 1000:6.1f}s  ferramentas={res['ferramentas_usadas']}")
        if not res["acertou"]:
            print(f"   resposta: {res['resposta'][:200]!r} {res['erro'] or ''}")

    latencias = sorted(r["latencia_ms"] for r in resultados)
    metricas = {
        "acuracia": sum(r["acertou"] for r in resultados) / len(resultados),
        "acerto_ferramenta": sum(r["ferramenta_ok"] for r in resultados) / len(resultados),
        "acerto_conteudo": sum(r["conteudo_ok"] for r in resultados) / len(resultados),
        "latencia_p50_ms": statistics.median(latencias),
        "latencia_p95_ms": latencias[min(len(latencias) - 1, int(0.95 * len(latencias)))],
        "tokens_medios": statistics.mean(r["tokens"] for r in resultados),
        "casos": len(resultados),
    }
    print("\n" + json.dumps(metricas, indent=2, ensure_ascii=False))
    (PASTA / "ultimo_resultado.json").write_text(
        json.dumps({"metricas": metricas, "resultados": resultados}, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if observabilidade.iniciar():
        import mlflow

        with mlflow.start_run(run_name=f"avaliacao-{config().ollama_modelo}-{agente.VERSAO_PROMPT}"):
            mlflow.log_params(
                {
                    "modelo": config().ollama_modelo,
                    "versao_prompt": agente.VERSAO_PROMPT,
                    "modelo_embeddings": config().modelo_embeddings,
                }
            )
            mlflow.log_metrics(metricas)
            mlflow.log_dict({"resultados": resultados}, "resultados.json")
            mlflow.log_text(agente.PROMPT_SISTEMA, "prompt_sistema.txt")
        print("Métricas registradas no MLflow (http://localhost:5000).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
