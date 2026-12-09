"""Leitura do lakehouse com e sem a tabela opcional de reclamações classificadas."""

import pandas as pd
import pytest
from deltalake import write_deltalake

from copiloto import dados
from copiloto.config import config

RECLAMACOES = pd.DataFrame(
    {
        "pedido_id": ["a1", "b2"],
        "nota": [1, 2],
        "dias_atraso": [5, -3],
        "atrasou": [True, False],
        "uf_cliente": ["AL", "SP"],
        "categoria": ["moveis_decoracao", "audio"],
        "comentario": ["não recebi", "veio quebrado"],
    }
)


@pytest.fixture
def lake(tmp_path, monkeypatch):
    write_deltalake(str(tmp_path / "ouro" / "reclamacoes"), RECLAMACOES)
    monkeypatch.setattr(config(), "lake_dir", str(tmp_path))
    return tmp_path


def test_sem_tabela_classificada(lake):
    linhas = dados.reclamacoes()
    assert len(linhas) == 2
    assert all(r["motivo"] is None for r in linhas)


def test_com_tabela_classificada(lake):
    write_deltalake(
        str(lake / "ouro" / "reclamacoes_classificadas"),
        pd.DataFrame({"pedido_id": ["a1"], "motivo": ["nao_recebido"]}),
    )
    motivos = {r["pedido_id"]: r["motivo"] for r in dados.reclamacoes()}
    assert motivos == {"a1": "nao_recebido", "b2": None}
