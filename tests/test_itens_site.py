import copy
import gzip
import json

from dados.web.itens import (
    STATUS,
    Frequencias,
    campos_doc,
    classificar,
    gerar,
    motivos,
    numero,
)


def nota(doc_id="1", valor="100", **campos):
    base = {"codigo": "1", "descricao": "GASOLINA COMUM", "ncm": "27101259", "cst": "060", "cfop": "5929",
            "qtd": "20,000", "vunit": "5,000", "vtotal": "100,00"} | campos
    fields = [{"label": k, "text": v, "bbox_2d": [i, 1, i + 1, 2]} for i, (k, v) in enumerate(base.items()) if v]
    return {"doc_id": doc_id, "link_documento": f"https://www.camara.leg.br/cota-parlamentar/documentos/publ/9/2020/{doc_id}.pdf",
            "image_width": 100, "image_height": 200, "doc_fields": [{"label": "dest_cnpj_cpf", "text": "123.456.789-00"}],
            "item_rows": [{"item": 1, "fields": fields}], "parse_meta": {"items_kie": {}},
            "ceap": {"valor_documento": valor, "fornecedor": "POSTO", "cnpj_cpf": "1", "data_emissao": "2020-01-02T00:00:00"}}


FREQ = Frequencias([nota() for _ in range(100)])


def avaliar(r):
    m = motivos(r, FREQ)
    return classificar(r, m), m


def test_nota_certa_passa():
    assert avaliar(nota()) == ("correta", set())


def test_numero_com_virgula_unica_e_decimal():
    assert numero("9,600000") == 9.6
    assert numero("1.234,56") == 1234.56
    assert numero("R$ 3,590") == 3.59
    assert numero("3.54000000") == 3.54


def test_erros_de_numero():
    assert avaliar(nota(vunit="5,100"))[0] == "errada"
    assert avaliar(nota(qtd=""))[1] == {"falta_qtd"}
    r = nota(valor="200")
    r["item_rows"].append(copy.deepcopy(r["item_rows"][0]))
    assert avaliar(r) == ("errada", {"linha_repetida"})


def test_desconto_separa_do_erro():
    assert avaliar(nota(valor="95")) == ("total_difere", {"soma_difere"})


def test_erros_de_texto_vistos_nas_notas():
    for campos, motivo in [({"cfop": "5629"}, "cfop_incomum"), ({"ncm": "27101269"}, "ncm_incomum"),
                           ({"codigo": "27101259"}, "codigo_igual_ncm"), ({"cst": "5929"}, "cst_invalido"),
                           ({"descricao": "320102001"}, "descricao_so_numeros"), ({"descricao": ""}, "falta_descricao"),
                           ({"descricao": "3201020011 GASOLINA COMUM"}, "codigo_anp_na_descricao")]:
        status, m = avaliar(nota(**campos))
        assert status == "valores_ok" and motivo in m, campos


def test_campos_do_documento_usam_os_nomes_do_schema():
    fields = [("total_vprod", "10,00"), ("emit_xEnder", "RUA  A"), ("emit_endereco_logradouro", "RUA B"), ("dest_IE", " "),
              ("emit_cnpj_cpf:dest_cnpj_cpf", "1"), ("dest_xNome", "x" * 400)]
    r = {"doc_fields": [{"label": k, "text": v, "bbox_2d": [1, 2, 3, 4]} for k, v in fields]}
    campos = campos_doc(r)
    assert campos[0] == ["total_vProd", "10,00", 1, 2, 3, 4]
    assert [c[0] for c in campos] == ["total_vProd", "emit_endereco_logradouro", "emit_endereco_logradouro_2",
                                      "emit_cnpj_cpf_dest_cnpj_cpf", "dest_xNome"]
    assert campos[1][1] == "RUA A" and len(campos[-1][1]) == 300


def test_gerar_separa_itens_dos_demais_campos(tmp_path):
    preds = tmp_path / "lotes/shard_000"
    preds.mkdir(parents=True)
    vazia = nota("2") | {"item_rows": []}
    (preds / "predictions_0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [nota(), vazia]) + '{"cortada')
    r = gerar(tmp_path, tmp_path / "site")
    assert r["notas"] == 2
    doc, index, oficial, parte = (json.loads(gzip.decompress(p.read_bytes())) for p in sorted((tmp_path / "site").iterdir()))
    pos = [n[0] for n in index["notas"]].index("1")
    assert index["notas"][1 - pos][3] == STATUS.index("sem_itens")
    assert parte[pos][2][0][1] == ["GASOLINA COMUM", 1, 1, 2, 2]
    assert doc[pos][0][:2] == ["dest_cnpj_cpf", "123.456.789-00"]
    assert "123.456" not in json.dumps([index, parte])
    assert oficial == [["1", "2020-01-02"]] * 2
