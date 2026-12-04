"""Testes unitários de parsers, validação fiscal, métricas, collator e Label Studio."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from dados.gvqa.collator import (
    JsonlGvqaDataset,
    mask_all_assistant_turns,
    mask_assistant_labels,
    verify_dataset_geometry,
)
from dados.gvqa.dataset_builder import GvqaDatasetConfig
from dados.gvqa.label_studio import (
    build_label_studio_xml,
    ls_export_to_gvqa_records,
    prediction_to_ls_task,
)
from dados.gvqa.metrics import (
    aggregate_synthetic_report,
    compute_iou,
    evaluate_field_list,
    evaluate_gvqa_qa,
    evaluate_items_kie,
)
from dados.gvqa.parsers import (
    abs_px_to_pct,
    parse_document_kie,
    parse_gvqa_qa,
    parse_items_kie,
    pct_to_abs_px,
)
from dados.gvqa.validators import (
    parse_br_number,
    score_nfe_prediction,
    validate_sefaz_access_key,
)


def _make_valid_access_key(cnpj14: str = "14082648000169", serie: str = "001", numero: str = "000002084") -> str:
    body43 = f"151406{cnpj14}55{serie}{numero}100020931"
    assert len(body43) == 43
    total = 0
    weight = 2
    for ch in reversed(body43):
        total += int(ch) * weight
        weight = 2 if weight == 9 else weight + 1
    rem = total % 11
    dv = 0 if rem in (0, 1) else 11 - rem
    return body43 + str(dv)


def test_parse_document_and_truncated_items_recovery():
    raw_doc = '```json\n[{"label": "emit_cnpj_cpf", "text": "14.082.648/0001-69", "bbox_2d": [100, 50, 300, 80]}]\n```'
    items, meta = parse_document_kie(raw_doc, img_w=1000, img_h=1400)
    assert meta["ok"] is True
    assert len(items) == 1
    assert items[0]["bbox_2d"] == [100, 50, 300, 80]

    # Simula saída truncada no meio do item 2
    trunc_items = (
        '[{"item": 1, "row_bbox_2d": [10, 200, 900, 230], '
        '"fields": [{"label": "codigo", "text": "001", "bbox_2d": [10, 200, 80, 230]}, '
        '{"label": "vtotal", "text": "150,00", "bbox_2d": [800, 200, 900, 230]}]}, '
        '{"item": 2, "fields": [{"label": "codigo", "text": "00'
    )
    rows, imeta = parse_items_kie(trunc_items, img_w=1000, img_h=1400)
    assert imeta["ok"] is True
    assert imeta["truncated_recovered"] is True
    assert len(rows) == 1
    assert rows[0]["item"] == 1

    # QA negativo
    qa_obj, qmeta = parse_gvqa_qa('{"found": false, "label": "transp_placa", "text": null, "bbox_2d": null}', 1000, 1400)
    assert qmeta["ok"] is True
    assert qa_obj["found"] is False


def test_sefaz_mod11_and_fiscal_scoring():
    valid_key = _make_valid_access_key()
    res = validate_sefaz_access_key(valid_key)
    assert res["len_ok"] is True
    assert res["mod11_valid"] is True
    assert res["cnpj_embedded"] == "14082648000169"
    assert res["numero_embedded"] == "2084"

    # Corrupt last digit -> invalid
    bad_dv = str((int(valid_key[-1]) + 1) % 10)
    assert validate_sefaz_access_key(valid_key[:-1] + bad_dv)["mod11_valid"] is False

    assert parse_br_number("R$ 4.774,03") == pytest.approx(4774.03)
    assert parse_br_number("4774.03") == pytest.approx(4774.03)

    doc_fields = [
        {"label": "chave_acesso", "text": valid_key, "bbox_2d": [100, 50, 900, 80]},
        {"label": "emit_cnpj_cpf", "text": "14.082.648/0001-69", "bbox_2d": [100, 120, 350, 150]},
        {"label": "emit_xNome", "text": "POSTO UMARIZAL LTDA", "bbox_2d": [100, 90, 500, 115]},
        {"label": "ident_numero", "text": "000002084", "bbox_2d": [500, 60, 620, 85]},
        {"label": "ident_serie", "text": "001", "bbox_2d": [500, 90, 550, 110]},
        {"label": "data_emissao", "text": "30/06/2014", "bbox_2d": [750, 180, 900, 205]},
        {"label": "total_vnf", "text": "4.774,03", "bbox_2d": [780, 420, 920, 445]},
    ]
    item_rows = [
        {
            "item": 1,
            "row_bbox_2d": [50, 600, 920, 630],
            "fields": [
                {"label": "descricao", "text": "GASOLINA", "bbox_2d": [120, 600, 500, 630]},
                {"label": "vtotal", "text": "4.774,03", "bbox_2d": [800, 600, 920, 630]},
            ],
        }
    ]
    ceap_row = {
        "cnpj_cpf": "140.826.480/0016-9",
        "valor_documento": "4774.03",
        "valor_liquido": "4500",
        "data_emissao": "2014-06-30T00:00:00",
        "fornecedor": "POSTO UMARIZAL",
    }
    scored = score_nfe_prediction(doc_fields, item_rows, ceap_row=ceap_row)
    assert scored["confidence_tier"] == "high"
    assert scored["score"] >= 0.95
    assert scored["warnings"] == []
    assert scored["items_consistency"]["consistent"] is True


def test_metrics_and_aggregation():
    assert compute_iou([0, 0, 100, 100], [0, 0, 100, 100]) == pytest.approx(1.0)
    assert compute_iou([0, 0, 100, 100], [50, 0, 150, 100]) == pytest.approx(5000 / 15000)

    gt_doc = [{"label": "total_vnf", "text": "100,00", "bbox_2d": [100, 100, 200, 130]}]
    pr_doc = [{"label": "total_vnf", "text": "100,00", "bbox_2d": [102, 101, 198, 129]}]
    ev_doc = evaluate_field_list(gt_doc, pr_doc)
    assert ev_doc["grounded"]["f1"] == 1.0

    gt_items = [{"item": 1, "row_bbox_2d": [10, 200, 900, 230], "fields": [{"label": "codigo", "text": "001", "bbox_2d": [10, 200, 60, 230]}]}]
    ev_items = evaluate_items_kie(gt_items, gt_items)
    assert ev_items["cells"]["grounded"]["f1"] == 1.0
    assert ev_items["item_count_abs_err"] == 0

    ev_neg_ok = evaluate_gvqa_qa(
        {"found": False, "label": "transp_placa", "text": None, "bbox_2d": None},
        {"found": False, "label": "transp_placa", "text": None, "bbox_2d": None},
        meta={"qa_type": "negative_absent"},
    )
    assert ev_neg_ok["grounded_correct"] is True
    assert ev_neg_ok["hallucinated"] is False

    rep = aggregate_synthetic_report(
        [
            {"task": "document_kie", "parse_ok": True, "metrics": ev_doc},
            {"task": "items_kie", "parse_ok": True, "metrics": ev_items},
            {"task": "gvqa_qa", "parse_ok": True, "metrics": ev_neg_ok},
        ]
    )
    assert rep["document_kie"]["grounded"]["f1"] == 1.0
    assert rep["gvqa_qa"]["negative_specificity"] == 1.0


def test_label_studio_xml_and_round_trip():
    xml_str = build_label_studio_xml(include_item_row=True)
    root = ET.fromstring(xml_str)
    assert root.tag == "View"

    w, h = 1064, 1484
    orig_box = [120, 240, 480, 290]
    pct = abs_px_to_pct(orig_box, w, h)
    back = pct_to_abs_px(pct["x"], pct["y"], pct["width"], pct["height"], w, h)
    assert all(abs(a - b) <= 1 for a, b in zip(orig_box, back))

    doc_fields = [{"label": "emit_cnpj_cpf", "text": "14.082.648/0001-69", "bbox_2d": orig_box}]
    item_rows = [
        {
            "item": 1,
            "row_bbox_2d": [40, 700, 960, 740],
            "fields": [
                {"label": "codigo", "text": "001", "bbox_2d": [40, 700, 120, 740]},
                {"label": "vtotal", "text": "250,00", "bbox_2d": [820, 700, 960, 740]},
            ],
        }
    ]
    task = prediction_to_ls_task(
        doc_id="5452023",
        page=1,
        image_url="/data/local-files/?d=ceap/5452023_p1.png",
        img_w=w,
        img_h=h,
        doc_fields=doc_fields,
        item_rows=item_rows,
        validation={"score": 0.92, "confidence_tier": "high", "warnings": []},
        model_version="qwen25vl_7b_v1",
        include_item_row=True,
    )
    # Simula humano aceitando a predição como anotação no Label Studio
    exported_task = {
        **task,
        "annotations": [{"id": 1, "was_cancelled": False, "result": task["predictions"][0]["result"]}],
    }
    stage2_recs = ls_export_to_gvqa_records(
        [exported_task],
        image_rel_resolver=lambda t: f"images/{t['data']['doc_id']}_p1.png",
        cfg=GvqaDatasetConfig(qa_positive_per_doc=1, qa_multi_per_doc=0, qa_item_per_doc=1, qa_negative_per_doc=0),
    )
    by_task = {r["task"]: r for r in stage2_recs if r["task"] in ("document_kie", "items_kie")}
    assert "document_kie" in by_task
    assert "items_kie" in by_task
    doc_out = json.loads(by_task["document_kie"]["messages"][-1]["content"])
    items_out = json.loads(by_task["items_kie"]["messages"][-1]["content"])
    assert doc_out[0]["label"] == "emit_cnpj_cpf"
    assert len(items_out) == 1
    assert [f["label"] for f in items_out[0]["fields"]] == ["codigo", "vtotal"]


def test_collator_masking_and_geometry_verification(tmp_path: Path):
    # Simula: [sys/user/image tokens...] + [99, 100] (assistant header) + [10, 20, 30, 0, 0] (response + pad)
    ids = [1, 2, 3, 4, 99, 100, 10, 20, 30, 0, 0]
    labels = mask_assistant_labels(ids, assistant_header_ids=[99, 100], pad_token_id=0)
    assert labels == [-100, -100, -100, -100, -100, -100, 10, 20, 30, -100, -100]

    (tmp_path / "dataset_info.json").write_text(
        json.dumps({"factor": 28, "min_pixels": 200704, "max_pixels": 1605632}),
        encoding="utf-8",
    )
    assert verify_dataset_geometry(tmp_path, factor=28, min_pixels=200704, max_pixels=1605632) is not None
    with pytest.raises(ValueError, match="Divergência geométrica"):
        verify_dataset_geometry(tmp_path, factor=28, min_pixels=200704, max_pixels=800000)


def test_mask_all_assistant_turns_multi_turn_and_padding():
    # header=[99, 100], im_end=7, pad=0
    ids = [1, 2, 99, 100, 10, 11, 7, 5, 3, 99, 100, 20, 7, 5, 0, 0]
    labels = mask_all_assistant_turns(ids, assistant_header_ids=[99, 100], end_token_id=7, pad_token_id=0)
    expected = [-100] * len(ids)
    for i in (4, 5, 6, 11, 12):
        expected[i] = ids[i]
    assert labels == expected


def test_mask_all_assistant_turns_single_turn_matches_legacy_up_to_im_end():
    ids = [1, 2, 99, 100, 10, 20, 30, 7, 5, 0, 0]
    new = mask_all_assistant_turns(ids, assistant_header_ids=[99, 100], end_token_id=7, pad_token_id=0)
    legacy = mask_assistant_labels(ids, assistant_header_ids=[99, 100], pad_token_id=0)
    # Única diferença: o token após <|im_end|> (o "\n") não é mais supervisionado.
    assert new[:8] == legacy[:8]
    assert new[8] == -100 and legacy[8] == 5


def _rec(doc_id: str, task: str, answer: str = "x", page: int = 1) -> dict:
    return {
        "messages": [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": f"<image>pergunta {task}"},
            {"role": "assistant", "content": answer},
        ],
        "images": [f"images/{doc_id}_p{page}.png"],
        "task": task,
        "doc_id": doc_id,
        "page": page,
        "image_width": 28 * 32,
        "image_height": 28 * 32,  # 1024 tokens visuais
    }


def _write_jsonl(path: Path, recs: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    return path


_PAGE_TASKS = ["document_kie", "items_kie"] + ["gvqa_qa"] * 5


def test_group_by_image_splits_kie_and_qa(tmp_path: Path):
    recs = [_rec(d, t) for d in ("a", "b") for t in _PAGE_TASKS]
    path = _write_jsonl(tmp_path / "train.jsonl", recs)

    flat = JsonlGvqaDataset(path)
    assert len(flat) == 14

    ds = JsonlGvqaDataset(path, group_by_image=True, max_seq_len=8192)
    assert len(ds) == 4
    tasks = [set(ds[i]["task"].split("+")) for i in range(len(ds))]
    assert tasks.count({"document_kie", "items_kie"}) == 2
    assert tasks.count({"gvqa_qa"}) == 2

    item = ds[1]
    roles = [m["role"] for m in item["messages"]]
    assert roles == ["system"] + ["user", "assistant"] * 5
    assert item["_image_path"].endswith("a_p1.png")


def test_group_by_image_respects_budget_and_filters(tmp_path: Path):
    long_answer = "y" * 2500  # ~1000 tokens estimados
    recs = [_rec("a", "gvqa_qa", long_answer) for _ in range(4)]
    path = _write_jsonl(tmp_path / "train.jsonl", recs)
    # 1024 visuais + ~1000/turno, orçamento 3000 - 256 → 1 turno por conversa
    ds = JsonlGvqaDataset(path, group_by_image=True, max_seq_len=3000)
    assert len(ds) == 4

    recs = [_rec(d, t) for d in ("a", "b") for t in _PAGE_TASKS]
    path = _write_jsonl(tmp_path / "train2.jsonl", recs)
    ds = JsonlGvqaDataset(path, group_by_image=True, allowed_tasks=["gvqa_qa"])
    assert len(ds) == 2
    ds = JsonlGvqaDataset(path, group_by_image=True, max_samples=3)
    assert len(ds) == 3
