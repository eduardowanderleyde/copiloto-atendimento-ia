import pytest

from copiloto.guardrails import LimiteDeRequisicoes, SQLBloqueado, mascarar_pii, validar_sql


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM por_uf",
        "select uf_cliente, pct_atrasados from por_uf order by 2 desc",
        "WITH t AS (SELECT * FROM pedidos) SELECT count(*) FROM t",
        "SELECT * FROM por_uf;  ",
        "-- comentário\nSELECT 1",
    ],
)
def test_aceita_leitura(sql):
    assert validar_sql(sql, 10).endswith("LIMIT 10")


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE pedidos",
        "DELETE FROM pedidos",
        "SELECT 1; DROP TABLE pedidos",
        "UPDATE por_uf SET nota_media = 5",
        "SELECT * FROM read_csv('/etc/passwd')",
        "ATTACH 'x.db'",
        "SET enable_external_access = true",
        "SELECT * FROM pedidos /* */ ; INSERT INTO por_uf VALUES (1)",
        "",
    ],
)
def test_bloqueia_escrita_e_arquivos(sql):
    with pytest.raises(SQLBloqueado):
        validar_sql(sql)


def test_mascara_dados_pessoais():
    texto = "me liga (81) 99999-1234 ou maria.silva@gmail.com, CPF 123.456.789-09"
    mascarado = mascarar_pii(texto)
    assert "99999" not in mascarado and "@" not in mascarado and "789" not in mascarado
    assert "[telefone]" in mascarado and "[e-mail]" in mascarado and "[cpf]" in mascarado


def test_nao_mascara_numeros_comuns():
    assert mascarar_pii("foram 96470 pedidos e 21,4% de atraso") == "foram 96470 pedidos e 21,4% de atraso"


def test_limite_de_requisicoes():
    limite = LimiteDeRequisicoes(por_minuto=2)
    assert limite.permitir("ip", agora=0)
    assert limite.permitir("ip", agora=1)
    assert not limite.permitir("ip", agora=2)
    assert limite.permitir("outro_ip", agora=2)
    assert limite.permitir("ip", agora=62)  # a janela de 60 s passou
