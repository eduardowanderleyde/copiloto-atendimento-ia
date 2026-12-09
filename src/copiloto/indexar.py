"""Indexa as reclamações no Qdrant. Uso: python -m copiloto.indexar [--recriar]"""

import sys
import time
import uuid

from qdrant_client import models

from .busca import cliente, modelo_embeddings, vetorizar
from .config import config
from .dados import reclamacoes

LOTE = 256


def indexar(recriar: bool = False) -> int:
    cfg, qd = config(), cliente()
    if recriar and qd.collection_exists(cfg.colecao):
        qd.delete_collection(cfg.colecao)
    if not qd.collection_exists(cfg.colecao):
        dimensao = len(vetorizar(["teste"])[0])
        qd.create_collection(
            cfg.colecao, vectors_config=models.VectorParams(size=dimensao, distance=models.Distance.COSINE)
        )
        # índices para filtrar rápido por UF, categoria, atraso e motivo
        for campo, tipo in [("uf", "keyword"), ("categoria", "keyword"), ("motivo", "keyword"), ("atrasou", "bool")]:
            qd.create_payload_index(cfg.colecao, campo, field_schema=tipo)

    linhas = reclamacoes()
    inicio = time.time()
    modelo_embeddings()  # carrega antes, para o tempo de indexação ficar honesto
    for i in range(0, len(linhas), LOTE):
        lote = linhas[i : i + LOTE]
        vetores = vetorizar([r["comentario"] for r in lote])
        qd.upsert(
            cfg.colecao,
            points=[
                models.PointStruct(
                    # id determinístico: reindexar não duplica
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, r["pedido_id"])),
                    vector=v,
                    payload={
                        "pedido_id": r["pedido_id"],
                        "texto": r["comentario"],
                        "nota": int(r["nota"]),
                        "dias_atraso": int(r["dias_atraso"]),
                        "atrasou": bool(r["atrasou"]),
                        "uf": r["uf_cliente"],
                        "categoria": r["categoria"],
                        "motivo": r["motivo"],
                    },
                )
                for r, v in zip(lote, vetores, strict=True)
            ],
        )
        print(f"{min(i + LOTE, len(linhas))}/{len(linhas)}")
    print(f"{len(linhas)} reclamações indexadas em {time.time() - inicio:.0f}s")
    return len(linhas)


if __name__ == "__main__":
    indexar(recriar="--recriar" in sys.argv)
