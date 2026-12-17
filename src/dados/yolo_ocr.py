"""Utilitários de dataset e pós-processamento para YOLO26 + Ultralytics ``solutions.OCR`` (PP-OCRv6).

Espelha o schema canônico de ``dados.gvqa`` (77 classes NF-e: campos estruturais,
duplicatas e subcampos ``item_*``), permitindo treinar um detector YOLO26 nos dados
sintéticos e reutilizar integralmente a validação fiscal (SEFAZ Módulo 11 + CEAP)
e a exportação para o Label Studio do pipeline Qwen2.5-VL.
"""

from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

import yaml
from PIL import Image
from pydantic import BaseModel, Field

from dados.gvqa.dataset_builder import discover_synthetic_samples, extract_page_fields
from dados.gvqa.label_studio import ITEM_LABEL_PREFIX, _cluster_item_cells_into_rows
from dados.gvqa.schema import ALL_KNOWN_DOC_FIELDS, ITEM_SUBFIELDS, SUPPORTED_NFE_DOCTYPES

# 77 classes canônicas — idênticas às do XML do Label Studio em dados.gvqa.label_studio
YOLO_NFE_CLASSES: tuple[str, ...] = (
    *ALL_KNOWN_DOC_FIELDS,
    "dup_numero_venc_valor",
    *(f"{ITEM_LABEL_PREFIX}{sub}" for sub in ITEM_SUBFIELDS),
)
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(YOLO_NFE_CLASSES)}

# Campos estruturais que podem ocorrer múltiplas vezes na mesma NF-e
REPEATABLE_DOC_FIELDS: frozenset[str] = frozenset({"dup_numero_venc_valor"})


class YoloDatasetConfig(BaseModel):
    """Configuração declarativa para gerar o dataset YOLO a partir das NF-es sintéticas."""

    synth_dir: str = "/datasets/Images/nfe_sinteticas"
    out_dir: str = "/datasets/Images/nfe_sinteticas_yolo26"
    doctypes: list[str] = Field(default_factory=lambda: list(SUPPORTED_NFE_DOCTYPES))
    workers: int = 16
    limit: int | None = None
    pages: Literal["first", "all"] = "first"
    occlusion_threshold: float = Field(0.5, ge=0.0, le=1.0)
    min_box_px: float = Field(4.0, ge=0.0)
    copy_images: bool = False


def _bbox_to_yolo_line(cls_id: int, box: list[int] | list[float], img_w: int, img_h: int) -> str | None:
    x1, y1, x2, y2 = (float(v) for v in box)
    x1 = max(0.0, min(float(img_w), x1))
    y1 = max(0.0, min(float(img_h), y1))
    x2 = max(0.0, min(float(img_w), x2))
    y2 = max(0.0, min(float(img_h), y2))
    bw = (x2 - x1) / img_w
    bh = (y2 - y1) / img_h
    if bw <= 0.0 or bh <= 0.0:
        return None
    cx = (x1 + x2) / (2.0 * img_w)
    cy = (y1 + y2) / (2.0 * img_h)
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def _link_or_copy(src: Path, dst: Path, copy_images: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_images:
        shutil.copy2(src, dst)
        return
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def _process_single_sample(sample: dict[str, str], cfg_dict: dict[str, Any]) -> dict[str, Any]:
    cfg = YoloDatasetConfig(**cfg_dict)
    out_root = Path(cfg.out_dir)

    meta = json.loads(Path(sample["meta_path"]).read_text(encoding="utf-8"))
    label = json.loads(Path(sample["label_path"]).read_text(encoding="utf-8"))
    split = str(meta.get("split", "train"))
    doctype = sample["doctype"]
    sid = sample["sid"]

    n_pages = len(label.get("pages") or [1])
    page_numbers = [1] if cfg.pages == "first" else list(range(1, n_pages + 1))

    totals: Counter = Counter()
    pages_written = 0

    for page in page_numbers:
        if page == 1:
            img_path = Path(sample["aug_path"])
        else:
            img_path = Path(sample["images_dir"]) / f"{sid}_p{page}.png"
            if not img_path.exists():
                img_path = Path(sample["images_dir"]) / f"{sid}_p{page}.jpg"
            if not img_path.exists():
                totals["missing_extra_page"] += 1
                continue

        with Image.open(img_path) as im:
            w, h = im.size

        doc_items, item_rows, _, page_stats = extract_page_fields(
            label=label,
            page=page,
            new_w=w,
            new_h=h,
            occlusion_threshold=cfg.occlusion_threshold,
            min_box_px=cfg.min_box_px,
        )
        totals.update(page_stats)

        if not doc_items and not item_rows and page > 1:
            totals["empty_extra_pages"] += 1
            continue

        yolo_lines: list[str] = []
        for item in doc_items:
            cls_id = CLASS_TO_ID.get(item["label"])
            if cls_id is None:
                totals["unknown_label"] += 1
                continue
            line = _bbox_to_yolo_line(cls_id, item["bbox_2d"], w, h)
            if line is not None:
                yolo_lines.append(line)

        for row in item_rows:
            for cell in row.get("fields", []):
                cls_name = f"{ITEM_LABEL_PREFIX}{cell['label']}"
                cls_id = CLASS_TO_ID.get(cls_name)
                if cls_id is None:
                    totals["unknown_label"] += 1
                    continue
                line = _bbox_to_yolo_line(cls_id, cell["bbox_2d"], w, h)
                if line is not None:
                    yolo_lines.append(line)

        stem = f"{doctype}_{sid}" if page == 1 else f"{doctype}_{sid}_p{page}"
        dst_img = out_root / "images" / split / f"{stem}{img_path.suffix.lower()}"
        dst_lbl = out_root / "labels" / split / f"{stem}.txt"

        _link_or_copy(img_path, dst_img, cfg.copy_images)
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)
        dst_lbl.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

        pages_written += 1
        totals["boxes_written"] += len(yolo_lines)

    return {
        "split": split,
        "doctype": doctype,
        "pages": pages_written,
        "stats": dict(totals),
    }


def build_yolo_dataset(cfg: YoloDatasetConfig, log=print) -> dict[str, Any]:
    """Constrói dataset Ultralytics YOLO (``images/``, ``labels/``, ``data.yaml``) a partir dos sintéticos."""
    synth_dir = Path(cfg.synth_dir)
    out_dir = Path(cfg.out_dir)

    samples, missing = discover_synthetic_samples(synth_dir, cfg.doctypes, limit=cfg.limit)
    if not samples:
        raise FileNotFoundError(
            f"Nenhuma amostra sintética válida (metadata + labels + images_aug) encontrada em {synth_dir} "
            f"para doctypes={cfg.doctypes} (incompletas={len(missing)})."
        )
    if missing:
        log(f"[aviso] {len(missing)} amostras sem labels/ ou images_aug/ foram ignoradas.")

    for sub in ("images", "labels"):
        sub_dir = out_dir / sub
        if sub_dir.exists():
            shutil.rmtree(sub_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_dict = cfg.model_dump()
    log(f"Convertendo {len(samples)} documentos sintéticos ({cfg.doctypes}) para YOLO com workers={cfg.workers}...")

    pages_by_split: Counter = Counter()
    samples_by_doctype: Counter = Counter()
    totals: Counter = Counter()

    def _accumulate(res: dict[str, Any]) -> None:
        pages_by_split[res["split"]] += res["pages"]
        samples_by_doctype[res["doctype"]] += 1
        totals.update(res["stats"])

    if cfg.workers <= 1:
        for idx, sample in enumerate(samples, start=1):
            _accumulate(_process_single_sample(sample, cfg_dict))
            if idx % 1000 == 0 or idx == len(samples):
                log(f"  {idx}/{len(samples)} concluídos")
    else:
        done = 0
        with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
            futs = [pool.submit(_process_single_sample, s, cfg_dict) for s in samples]
            for fut in as_completed(futs):
                _accumulate(fut.result())
                done += 1
                if done % 1000 == 0 or done == len(samples):
                    log(f"  {done}/{len(samples)} concluídos")

    present_splits = [s for s, n in pages_by_split.items() if n > 0]
    train_split = "train" if pages_by_split.get("train", 0) > 0 else present_splits[0]
    val_split = "val" if pages_by_split.get("val", 0) > 0 else train_split
    if val_split != "val":
        log(f"[aviso] Split 'val' vazio (ex.: smoke com --limit pequeno); apontando val -> images/{val_split}.")

    data_yaml: dict[str, Any] = {
        "path": str(out_dir.resolve()),
        "train": f"images/{train_split}",
        "val": f"images/{val_split}",
        "names": {idx: name for idx, name in enumerate(YOLO_NFE_CLASSES)},
    }
    if pages_by_split.get("test", 0) > 0:
        data_yaml["test"] = "images/test"

    (out_dir / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    info = {
        "format": "ultralytics_yolo_detect",
        "num_classes": len(YOLO_NFE_CLASSES),
        "synth_dir": cfg.synth_dir,
        "out_dir": str(out_dir),
        "pages": cfg.pages,
        "occlusion_threshold": cfg.occlusion_threshold,
        "min_box_px": cfg.min_box_px,
        "copy_images": cfg.copy_images,
        "samples": len(samples),
        "samples_by_doctype": dict(sorted(samples_by_doctype.items())),
        "pages_by_split": dict(sorted(pages_by_split.items())),
        "data_yaml": str(out_dir / "data.yaml"),
        "stats": dict(sorted(totals.items())),
    }
    (out_dir / "dataset_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"Dataset YOLO pronto em {out_dir}: {info['pages_by_split']} ({len(YOLO_NFE_CLASSES)} classes)")
    return info


def ocr_result_to_nfe_fields(
    texts: list[dict[str, Any]],
    clss: list[int | float],
    names: dict[int, str],
    img_w: int,
    img_h: int,
    deduplicate_doc_fields: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Converte ``result.texts`` de ``ultralytics.solutions.OCR`` em ``(doc_fields, item_rows)``.

    Usa ``detection_index`` retornado pelo ``OCR`` para associar cada texto lido pelo
    PP-OCRv6 à classe semântica detectada pelo YOLO26 (``ocr.clss`` / ``ocr.names``).
    """
    raw_doc: list[dict[str, Any]] = []
    item_cells: list[dict[str, Any]] = []

    for entry in texts:
        text = str(entry.get("text") or "").strip()
        if not text:
            continue
        det_idx = entry.get("detection_index")
        if det_idx is None or not (0 <= int(det_idx) < len(clss)):
            continue
        cls_id = int(clss[int(det_idx)])
        label = str(names.get(cls_id, cls_id))

        poly = entry.get("polygon") or []
        if not poly:
            continue
        xs = [float(pt[0]) for pt in poly]
        ys = [float(pt[1]) for pt in poly]
        x1 = max(0, min(img_w, round(min(xs))))
        y1 = max(0, min(img_h, round(min(ys))))
        x2 = max(0, min(img_w, round(max(xs))))
        y2 = max(0, min(img_h, round(max(ys))))
        if x2 <= x1 or y2 <= y1:
            continue

        det_conf = round(float(entry.get("detection_confidence", 0.0)), 4)
        ocr_conf = round(float(entry.get("confidence", 0.0)), 4)
        field_obj = {
            "label": label,
            "text": text,
            "bbox_2d": [x1, y1, x2, y2],
            "det_conf": det_conf,
            "ocr_conf": ocr_conf,
        }

        if label.startswith(ITEM_LABEL_PREFIX):
            field_obj["label"] = label[len(ITEM_LABEL_PREFIX) :]
            item_cells.append(field_obj)
        else:
            raw_doc.append(field_obj)

    if deduplicate_doc_fields:
        best_by_label: dict[str, dict[str, Any]] = {}
        doc_fields: list[dict[str, Any]] = []
        for field in raw_doc:
            lbl = field["label"]
            if lbl in REPEATABLE_DOC_FIELDS:
                doc_fields.append(field)
                continue
            prev = best_by_label.get(lbl)
            score = field["det_conf"] * max(field["ocr_conf"], 1e-4)
            prev_score = (prev["det_conf"] * max(prev["ocr_conf"], 1e-4)) if prev else -1.0
            if prev is None or score > prev_score:
                best_by_label[lbl] = field
        doc_fields.extend(best_by_label.values())
    else:
        doc_fields = raw_doc

    doc_fields.sort(key=lambda f: (f["bbox_2d"][1], f["bbox_2d"][0]))
    item_rows = _cluster_item_cells_into_rows(item_cells)
    return doc_fields, item_rows
