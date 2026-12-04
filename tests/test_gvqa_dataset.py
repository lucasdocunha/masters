"""Testes unitários do schema GVQA e do construtor multi-tarefa sobre fixtures sintéticas."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from dados.gvqa.dataset_builder import (
    GvqaDatasetConfig,
    build_gvqa_dataset,
    extract_page_fields,
)
from dados.gvqa.schema import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    QWEN25_FACTOR,
    covered_ratio,
    smart_resize,
)


def _write_synthetic_fixture(root: Path) -> None:
    """Cria mini-dataset sintético no layout exato do Generate-Synthetic-Brazil-Documents."""
    # 1) DANFE com 2 itens + 1 campo ocluído por carimbo (emit_IE)
    danfe_base = root / "danfe"
    for sub in ("images_aug/0000", "labels/0000", "metadata/0000"):
        (danfe_base / sub).mkdir(parents=True, exist_ok=True)

    img = Image.new("RGB", (1654, 2339), color=(255, 255, 255))  # A4 ~200 DPI
    img.save(danfe_base / "images_aug/0000/danfe_train_00000000.png")

    danfe_label = {
        "doc_id": "danfe_train_00000000",
        "doc_type": "danfe",
        "pages": [{"page_number": 1, "size_mm": {"w": 210.0, "h": 297.0}}],
        "layout": {
            "special_objects": [
                {
                    "type": "stamp",
                    "page": 1,
                    "bbox": {"x": 100.0, "y": 40.0, "w": 50.0, "h": 15.0, "unit": "mm"},
                }
            ]
        },
        "elements": [
            {
                "element_id": "e00001",
                "field_ids": ["chave_acesso"],
                "page": 1,
                "bbox": {"x": 85.0, "y": 15.0, "w": 110.0, "h": 5.0, "unit": "mm"},
                "text": "3524 0614 0826 4800 0169 5500 1000 0020 8410 0020 9310",
            },
            {
                "element_id": "e00002",
                "field_ids": ["emit_cnpj_cpf"],
                "page": 1,
                "bbox": {"x": 15.0, "y": 42.0, "w": 45.0, "h": 5.0, "unit": "mm"},
                "text": "14.082.648/0001-69",
            },
            {
                # Completamente coberto pelo carimbo (x=100..150, y=40..55)
                "element_id": "e00003",
                "field_ids": ["emit_IE"],
                "page": 1,
                "bbox": {"x": 105.0, "y": 42.0, "w": 30.0, "h": 5.0, "unit": "mm"},
                "text": "1234567890",
            },
            {
                "element_id": "e00004",
                "field_ids": ["total_vnf"],
                "page": 1,
                "bbox": {"x": 165.0, "y": 95.0, "w": 30.0, "h": 5.5, "unit": "mm"},
                "text": "250,00",
            },
            {
                "element_id": "e00005",
                "field_ids": ["ident_numero"],
                "page": 1,
                "bbox": {"x": 85.0, "y": 25.0, "w": 25.0, "h": 5.0, "unit": "mm"},
                "text": "000.002.084",
            },
            {
                "element_id": "e00006",
                "field_ids": ["data_emissao"],
                "page": 1,
                "bbox": {"x": 165.0, "y": 58.0, "w": 25.0, "h": 5.0, "unit": "mm"},
                "text": "30/06/2024",
            },
            # Tabela de itens: 2 itens
            {
                "element_id": "e00010",
                "field_ids": ["item_1_codigo"],
                "page": 1,
                "bbox": {"x": 10.0, "y": 140.0, "w": 15.0, "h": 4.0, "unit": "mm"},
                "text": "001",
            },
            {
                "element_id": "e00011",
                "field_ids": ["item_1_descricao"],
                "page": 1,
                "bbox": {"x": 28.0, "y": 140.0, "w": 60.0, "h": 4.0, "unit": "mm"},
                "text": "GASOLINA COMUM",
            },
            {
                "element_id": "e00012",
                "field_ids": ["item_1_vtotal"],
                "page": 1,
                "bbox": {"x": 170.0, "y": 140.0, "w": 22.0, "h": 4.0, "unit": "mm"},
                "text": "150,00",
            },
            {
                "element_id": "e00020",
                "field_ids": ["item_2_codigo"],
                "page": 1,
                "bbox": {"x": 10.0, "y": 148.0, "w": 15.0, "h": 4.0, "unit": "mm"},
                "text": "002",
            },
            {
                "element_id": "e00021",
                "field_ids": ["item_2_descricao"],
                "page": 1,
                "bbox": {"x": 28.0, "y": 148.0, "w": 60.0, "h": 4.0, "unit": "mm"},
                "text": "ETANOL HIDRATADO",
            },
            {
                "element_id": "e00022",
                "field_ids": ["item_2_vtotal"],
                "page": 1,
                "bbox": {"x": 170.0, "y": 148.0, "w": 22.0, "h": 4.0, "unit": "mm"},
                "text": "100,00",
            },
        ],
    }
    (danfe_base / "labels/0000/danfe_train_00000000.json").write_text(
        json.dumps(danfe_label, ensure_ascii=False), encoding="utf-8"
    )
    (danfe_base / "metadata/0000/danfe_train_00000000.meta.json").write_text(
        json.dumps({"index": 0, "split": "train", "doctype": "danfe"}), encoding="utf-8"
    )

    # 2) Portal NF-e clássico (sem tabela de itens) no split val
    portal_base = root / "nfe_portal"
    for sub in ("images_aug/0000", "labels/0000", "metadata/0000"):
        (portal_base / sub).mkdir(parents=True, exist_ok=True)
    img.save(portal_base / "images_aug/0000/nfe_portal_val_00000000.png")

    portal_label = {
        "doc_id": "nfe_portal_val_00000000",
        "doc_type": "nfe_portal",
        "pages": [{"page_number": 1, "size_mm": {"w": 210.0, "h": 297.0}}],
        "layout": {"special_objects": []},
        "elements": [
            {
                "element_id": "e00001",
                "field_ids": ["emit_cnpj_cpf"],
                "page": 1,
                "bbox": {"x": 20.0, "y": 35.0, "w": 45.0, "h": 5.0, "unit": "mm"},
                "text": "04.473.193/0001-59",
            },
            {
                "element_id": "e00002",
                "field_ids": ["total_vnf"],
                "page": 1,
                "bbox": {"x": 150.0, "y": 80.0, "w": 30.0, "h": 5.0, "unit": "mm"},
                "text": "100,00",
            },
        ],
    }
    (portal_base / "labels/0000/nfe_portal_val_00000000.json").write_text(
        json.dumps(portal_label, ensure_ascii=False), encoding="utf-8"
    )
    (portal_base / "metadata/0000/nfe_portal_val_00000000.meta.json").write_text(
        json.dumps({"index": 0, "split": "val", "doctype": "nfe_portal"}), encoding="utf-8"
    )


def test_smart_resize_respects_factor_and_pixel_bounds():
    h, w = smart_resize(2339, 1654, QWEN25_FACTOR, DEFAULT_MIN_PIXELS, DEFAULT_MAX_PIXELS)
    assert h % QWEN25_FACTOR == 0
    assert w % QWEN25_FACTOR == 0
    assert DEFAULT_MIN_PIXELS <= h * w <= DEFAULT_MAX_PIXELS

    # Imagem pequena deve escalar acima de min_pixels
    h_s, w_s = smart_resize(200, 150, QWEN25_FACTOR, DEFAULT_MIN_PIXELS, DEFAULT_MAX_PIXELS)
    assert h_s % QWEN25_FACTOR == 0 and w_s % QWEN25_FACTOR == 0
    assert h_s * w_s >= DEFAULT_MIN_PIXELS


def test_covered_ratio_and_occlusion_filtering(tmp_path: Path):
    _write_synthetic_fixture(tmp_path / "synth")
    label = json.loads((tmp_path / "synth/danfe/labels/0000/danfe_train_00000000.json").read_text())
    stamp = label["layout"]["special_objects"]
    ie_box = [e for e in label["elements"] if "emit_IE" in e["field_ids"]][0]["bbox"]
    assert covered_ratio(ie_box, stamp) == 1.0

    doc_items, item_rows, occluded, stats = extract_page_fields(label, page=1, new_w=1064, new_h=1484)
    doc_labels = {d["label"] for d in doc_items}
    assert "emit_IE" not in doc_labels
    assert "emit_IE" in occluded
    assert stats["occluded"] == 1
    # document_kie não contém nenhum campo item_*
    assert not any(lbl.startswith("item_") for lbl in doc_labels)
    # items_kie contém exatamente 2 linhas agrupadas com row_bbox_2d
    assert len(item_rows) == 2
    assert item_rows[0]["item"] == 1
    assert [f["label"] for f in item_rows[0]["fields"]] == ["codigo", "descricao", "vtotal"]
    assert item_rows[0]["row_bbox_2d"][0] == item_rows[0]["fields"][0]["bbox_2d"][0]
    assert item_rows[0]["row_bbox_2d"][2] == item_rows[0]["fields"][-1]["bbox_2d"][2]


def test_build_gvqa_dataset_end_to_end(tmp_path: Path):
    synth_dir = tmp_path / "synth"
    out_dir = tmp_path / "out"
    _write_synthetic_fixture(synth_dir)

    cfg = GvqaDatasetConfig(
        synth_dir=str(synth_dir),
        out_dir=str(out_dir),
        workers=1,
        empty_items_prob=1.0,  # força emissão de [] no nfe_portal sem tabela
        qa_positive_per_doc=2,
        qa_multi_per_doc=1,
        qa_item_per_doc=1,
        qa_negative_per_doc=1,
    )
    info = build_gvqa_dataset(cfg, log=lambda *_: None)
    assert info["samples"] == 2
    assert info["records_by_split"]["train"] == 7  # 1 doc_kie + 1 items_kie + 2 pos + 1 multi + 1 item + 1 neg
    assert info["records_by_split"]["val"] == 6    # 1 doc_kie + 1 empty items_kie + 2 pos + 1 multi + 0 item + 1 neg

    train_recs = [json.loads(line) for line in (out_dir / "train.jsonl").read_text().splitlines()]
    tasks = [r["task"] for r in train_recs]
    assert tasks.count("document_kie") == 1
    assert tasks.count("items_kie") == 1
    assert tasks.count("gvqa_qa") == 5

    # A negativa deve priorizar o campo ocluído emit_IE!
    neg_recs = [r for r in train_recs if r["meta"].get("qa_type") == "negative_occluded"]
    assert len(neg_recs) == 1
    neg_ans = json.loads(neg_recs[0]["messages"][-1]["content"])
    assert neg_ans == {"found": False, "label": "emit_IE", "text": None, "bbox_2d": None}

    # No val (nfe_portal clássico sem itens), items_kie deve ter resposta []
    val_recs = [json.loads(line) for line in (out_dir / "val.jsonl").read_text().splitlines()]
    empty_items = [r for r in val_recs if r["task"] == "items_kie"]
    assert len(empty_items) == 1
    assert json.loads(empty_items[0]["messages"][-1]["content"]) == []

    # Imagem redimensionada existe e bate exatamente com image_width/image_height
    img_path = out_dir / train_recs[0]["images"][0]
    assert img_path.exists()
    with Image.open(img_path) as im:
        assert im.size == (train_recs[0]["image_width"], train_recs[0]["image_height"])
