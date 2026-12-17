"""Testes unitários do conversor de dataset YOLO26 e do pós-processamento solutions.OCR."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from PIL import Image

from dados.gvqa.label_studio import prediction_to_ls_task
from dados.gvqa.validators import score_nfe_prediction
from dados.yolo_ocr import (
    CLASS_TO_ID,
    YOLO_NFE_CLASSES,
    YoloDatasetConfig,
    build_yolo_dataset,
    ocr_result_to_nfe_fields,
)


def _make_valid_access_key(cnpj14: str = "14082648000169", serie: str = "001", numero: str = "000002084") -> str:
    body43 = f"151406{cnpj14}55{serie}{numero}100020931"
    total, weight = 0, 2
    for ch in reversed(body43):
        total += int(ch) * weight
        weight = 2 if weight == 9 else weight + 1
    rem = total % 11
    dv = 0 if rem in (0, 1) else 11 - rem
    return body43 + str(dv)


def _write_mini_synth(root: Path) -> None:
    danfe = root / "danfe"
    for sub in ("images_aug/0000", "labels/0000", "metadata/0000"):
        (danfe / sub).mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (1000, 1400), color=(255, 255, 255)).save(danfe / "images_aug/0000/danfe_train_0001.png")
    (danfe / "metadata/0000/danfe_train_0001.meta.json").write_text(json.dumps({"split": "train"}), encoding="utf-8")
    (danfe / "labels/0000/danfe_train_0001.json").write_text(
        json.dumps(
            {
                "pages": [{"page_number": 1, "size_mm": {"w": 200.0, "h": 280.0}}],
                "layout": {
                    "special_objects": [
                        {"type": "stamp", "page": 1, "bbox": {"x": 100.0, "y": 40.0, "w": 50.0, "h": 15.0}}
                    ]
                },
                "elements": [
                    {
                        "field_ids": ["chave_acesso"],
                        "page": 1,
                        "bbox": {"x": 80.0, "y": 14.0, "w": 100.0, "h": 7.0},
                        "text": "35240614082648000169550010000020841000209310",
                    },
                    {
                        # Totalmente coberto pelo carimbo -> deve ser filtrado
                        "field_ids": ["emit_IE"],
                        "page": 1,
                        "bbox": {"x": 105.0, "y": 42.0, "w": 30.0, "h": 5.0},
                        "text": "123456",
                    },
                    {
                        "field_ids": ["dup_1_numero_venc_valor"],
                        "page": 1,
                        "bbox": {"x": 10.0, "y": 90.0, "w": 40.0, "h": 5.0},
                        "text": "001 30/07/2024 250,00",
                    },
                    {
                        "field_ids": ["item_1_codigo"],
                        "page": 1,
                        "bbox": {"x": 10.0, "y": 140.0, "w": 20.0, "h": 7.0},
                        "text": "001",
                    },
                    {
                        "field_ids": ["item_1_vtotal"],
                        "page": 1,
                        "bbox": {"x": 160.0, "y": 140.0, "w": 30.0, "h": 7.0},
                        "text": "250,00",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    portal = root / "nfe_portal"
    for sub in ("images_aug/0000", "labels/0000", "metadata/0000"):
        (portal / sub).mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (1000, 1400), color=(255, 255, 255)).save(portal / "images_aug/0000/portal_val_0001.png")
    (portal / "metadata/0000/portal_val_0001.meta.json").write_text(json.dumps({"split": "val"}), encoding="utf-8")
    (portal / "labels/0000/portal_val_0001.json").write_text(
        json.dumps(
            {
                "pages": [{"page_number": 1, "size_mm": {"w": 200.0, "h": 280.0}}],
                "elements": [
                    {
                        "field_ids": ["total_vnf"],
                        "page": 1,
                        "bbox": {"x": 150.0, "y": 70.0, "w": 40.0, "h": 7.0},
                        "text": "250,00",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def test_build_yolo_dataset_from_synthetic_fixture(tmp_path: Path):
    synth = tmp_path / "synth"
    out = tmp_path / "yolo_out"
    _write_mini_synth(synth)

    info = build_yolo_dataset(YoloDatasetConfig(synth_dir=str(synth), out_dir=str(out), workers=1))
    assert info["num_classes"] == len(YOLO_NFE_CLASSES) == 77
    assert info["pages_by_split"] == {"train": 1, "val": 1}

    data_yaml = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
    assert data_yaml["train"] == "images/train"
    assert data_yaml["val"] == "images/val"
    assert len(data_yaml["names"]) == 77

    train_lbl = (out / "labels/train/danfe_danfe_train_0001.txt").read_text(encoding="utf-8").splitlines()
    cls_ids = [int(line.split()[0]) for line in train_lbl]
    assert CLASS_TO_ID["emit_IE"] not in cls_ids  # filtrado por oclusão
    assert set(cls_ids) == {
        CLASS_TO_ID["chave_acesso"],
        CLASS_TO_ID["dup_numero_venc_valor"],
        CLASS_TO_ID["item_codigo"],
        CLASS_TO_ID["item_vtotal"],
    }
    for line in train_lbl:
        _, cx, cy, bw, bh = line.split()
        for v in (float(cx), float(cy), float(bw), float(bh)):
            assert 0.0 <= v <= 1.0

    # Smoke com limit=1 (sem split val) deve fazer fallback seguro para images/train
    out_smoke = tmp_path / "yolo_smoke"
    build_yolo_dataset(YoloDatasetConfig(synth_dir=str(synth), out_dir=str(out_smoke), workers=1, limit=1))
    smoke_yaml = yaml.safe_load((out_smoke / "data.yaml").read_text(encoding="utf-8"))
    assert smoke_yaml["val"] == "images/train"


def test_ocr_result_to_nfe_fields_and_ceap_validation_integration():
    valid_key = _make_valid_access_key()
    names = {idx: name for idx, name in enumerate(YOLO_NFE_CLASSES)}

    def _poly(x1: int, y1: int, x2: int, y2: int) -> list[list[float]]:
        return [[float(x1), float(y1)], [float(x2), float(y1)], [float(x2), float(y2)], [float(x1), float(y2)]]

    detections = [
        ("chave_acesso", valid_key, _poly(100, 50, 900, 80), 0.95, 0.98),
        ("emit_cnpj_cpf", "14.082.648/0001-69", _poly(100, 120, 350, 150), 0.92, 0.96),
        ("emit_xNome", "POSTO UMARIZAL LTDA", _poly(100, 90, 500, 115), 0.90, 0.95),
        ("ident_numero", "000002084", _poly(500, 60, 620, 85), 0.91, 0.97),
        ("ident_serie", "001", _poly(500, 90, 550, 110), 0.89, 0.99),
        ("data_emissao", "30/06/2014", _poly(750, 180, 900, 205), 0.93, 0.97),
        # Falso positivo de total_vnf no topo (baixa confiança) vs valor real (alta confiança)
        ("total_vnf", "999.999,99", _poly(50, 40, 120, 60), 0.28, 0.50),
        ("total_vnf", "4.774,03", _poly(780, 420, 920, 445), 0.96, 0.98),
        # Duplicatas repetíveis devem ser preservadas
        ("dup_numero_venc_valor", "001 30/07/2014 2.387,01", _poly(50, 480, 300, 505), 0.85, 0.92),
        ("dup_numero_venc_valor", "002 30/08/2014 2.387,02", _poly(320, 480, 570, 505), 0.84, 0.91),
        # 2 linhas de itens
        ("item_codigo", "001", _poly(20, 600, 80, 625), 0.90, 0.97),
        ("item_descricao", "GASOLINA COMUM", _poly(100, 600, 450, 625), 0.91, 0.95),
        ("item_vtotal", "2.000,00", _poly(800, 600, 920, 625), 0.94, 0.98),
        ("item_codigo", "002", _poly(20, 640, 80, 665), 0.89, 0.96),
        ("item_descricao", "ETANOL ADITIVADO", _poly(100, 640, 450, 665), 0.90, 0.94),
        ("item_vtotal", "2.774,03", _poly(800, 640, 920, 665), 0.95, 0.98),
    ]

    clss = [CLASS_TO_ID[lbl] for lbl, *_ in detections]
    texts = [
        {
            "text": txt,
            "confidence": ocr_conf,
            "detection_confidence": det_conf,
            "detection_index": idx,
            "line": idx,
            "polygon": poly,
        }
        for idx, (_, txt, poly, det_conf, ocr_conf) in enumerate(detections)
    ]

    doc_fields, item_rows = ocr_result_to_nfe_fields(texts, clss, names, img_w=1000, img_h=1400)

    totals = [f for f in doc_fields if f["label"] == "total_vnf"]
    assert len(totals) == 1
    assert totals[0]["text"] == "4.774,03"

    dups = [f for f in doc_fields if f["label"] == "dup_numero_venc_valor"]
    assert len(dups) == 2

    assert len(item_rows) == 2
    assert [r["item"] for r in item_rows] == [1, 2]
    assert [c["label"] for c in item_rows[0]["fields"]] == ["codigo", "descricao", "vtotal"]

    ceap_row = {
        "doc_id": "123456",
        "cnpj_cpf": "14.082.648/0001-69",
        "fornecedor": "POSTO UMARIZAL LTDA",
        "valor_documento": "4774.03",
        "data_emissao": "2014-06-30",
    }
    val = score_nfe_prediction(doc_fields=doc_fields, item_rows=item_rows, ceap_row=ceap_row)
    assert val["confidence_tier"] == "high"
    assert val["sefaz_key"]["mod11_valid"] is True
    assert val["items_consistency"]["consistent"] is True
    assert val["ceap_agreement"]["cnpj_match"] is True
    assert val["ceap_agreement"]["valor_match"] is True
    assert val["ceap_agreement"]["data_match"] is True

    ls_task = prediction_to_ls_task(
        doc_id="123456",
        page=1,
        image_url="/data/local-files/?d=ceap_nfe_yolo26/images/0012/123456_p1.jpg",
        img_w=1000,
        img_h=1400,
        doc_fields=doc_fields,
        item_rows=item_rows,
        validation=val,
        model_version="yolo26_ocr_test",
        ceap_row=ceap_row,
    )
    assert ls_task["predictions"][0]["score"] == val["score"]
    assert len(ls_task["predictions"][0]["result"]) > 0
