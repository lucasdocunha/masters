"""Construtor de dataset multi-tarefa (GVQA + Document KIE + Items KIE) para Qwen2.5-VL.

Lê diretamente a saída gerada por ``Generate-Synthetic-Brazil-Documents``
(``<synth_dir>/{danfe,nfe_portal}/{images_aug,images,labels,metadata}``), aplica
``smart_resize`` (fator 28), filtra campos ocluídos por carimbo/POS/assinatura e
gera os splits ``train.jsonl``, ``val.jsonl`` e ``test.jsonl`` com três tarefas:

1. ``document_kie``: todos os campos estruturais da NF-e (exclui ``item_*``).
2. ``items_kie``: tabela de itens agrupada por linha (``item``, ``row_bbox_2d``, ``fields``).
3. ``gvqa_qa``: perguntas em PT-BR por campo, grupo, item e negativas/ocluídas.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

from PIL import Image
from pydantic import BaseModel, Field, model_validator

from dados.gvqa.prompts import (
    PROMPT_DOCUMENT_KIE,
    PROMPT_ITEMS_KIE,
    SYSTEM_PROMPT,
    make_item_anchor_question,
    make_item_index_question,
    make_multi_field_question,
    make_single_field_question,
)
from dados.gvqa.schema import (
    ARTIFACT_TYPES,
    CRITICAL_DOC_FIELDS,
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    ITEM_SUBFIELD_ORDER,
    NEGATIVE_CANDIDATE_FIELDS,
    QWEN25_FACTOR,
    SUPPORTED_NFE_DOCTYPES,
    canonical_doc_label,
    covered_ratio,
    parse_item_field_id,
    smart_resize,
)

SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")


class GvqaDatasetConfig(BaseModel):
    """Configuração declarativa para geração do dataset multi-tarefa."""

    synth_dir: str = "/datasets/Images/nfe_sinteticas"
    out_dir: str = "/media/ssd2/lucas.ocunha/gvqa_nfe/dataset_nfe_50k"
    doctypes: list[str] = Field(default_factory=lambda: list(SUPPORTED_NFE_DOCTYPES))
    seed: int = 42
    workers: int = 8
    limit: int | None = None

    # Geometria Qwen2.5-VL (DEVEM ser idênticos no processor do treino e na inferência!)
    factor: int = QWEN25_FACTOR
    min_pixels: int = DEFAULT_MIN_PIXELS
    max_pixels: int = DEFAULT_MAX_PIXELS
    image_format: Literal["png", "jpg"] = "png"
    jpg_quality: int = Field(92, ge=1, le=100)
    pages: Literal["first", "all"] = "first"

    # Regras de filtragem espelhando export/qwen.py do gerador sintético
    occlusion_threshold: float = Field(0.5, ge=0.0, le=1.0)
    min_box_px: float = Field(4.0, ge=0.0)

    # Mix de tarefas por documento (página 1)
    include_document_kie: bool = True
    include_items_kie: bool = True
    empty_items_prob: float = Field(0.5, ge=0.0, le=1.0)
    qa_positive_per_doc: int = Field(2, ge=0)
    qa_multi_per_doc: int = Field(1, ge=0)
    qa_item_per_doc: int = Field(1, ge=0)
    qa_negative_per_doc: int = Field(1, ge=0)

    # Opção de reaproveitar imagens já redimensionadas em re-execuções
    overwrite_images: bool = False

    @model_validator(mode="after")
    def _validate(self) -> "GvqaDatasetConfig":
        if self.min_pixels > self.max_pixels:
            raise ValueError("min_pixels não pode ser maior que max_pixels")
        return self


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _save_image_atomic(img: Image.Image, path: Path, cfg: GvqaDatasetConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if cfg.image_format == "jpg":
        img.convert("RGB").save(tmp, format="JPEG", quality=cfg.jpg_quality)
    else:
        img.save(tmp, format="PNG")
    os.replace(tmp, path)


def _sample_rng(seed: int, sid: str, page: int) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{sid}:{page}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def extract_page_fields(
    label: dict[str, Any],
    page: int,
    new_w: int,
    new_h: int,
    occlusion_threshold: float = 0.5,
    min_box_px: float = 4.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str], Counter]:
    """Extrai campos de documento e tabela de itens de uma página em pixels absolutos.

    Retorna:
        - ``doc_items``: lista ``[{"label", "text", "bbox_2d"}]`` sem ``item_*``, em ordem de leitura;
        - ``item_rows``: lista ``[{"item", "row_bbox_2d", "fields": [...]}]`` ordenada por ``item``;
        - ``occluded_doc_labels``: rótulos de documento descartados por oclusão (ótimos para QA negativo!);
        - ``stats``: contador de campos mantidos e descartados.
    """
    stats: Counter = Counter()
    pages_info = label.get("pages") or []
    if page < 1 or page > len(pages_info):
        return [], [], set(), stats

    size_mm = pages_info[page - 1]["size_mm"]
    sx = new_w / float(size_mm["w"])
    sy = new_h / float(size_mm["h"])

    artifacts: list[dict[str, Any]] = []
    if page == 1:
        artifacts = [
            obj
            for obj in (label.get("layout") or {}).get("special_objects", [])
            if obj.get("type") in ARTIFACT_TYPES and obj.get("page", 1) == 1
        ]

    doc_rows: list[tuple[float, float, dict[str, Any]]] = []
    items_grouped: dict[int, list[tuple[int, float, dict[str, Any]]]] = {}
    occluded_doc_labels: set[str] = set()

    for el in label.get("elements", []):
        if el.get("page", 1) != page:
            continue
        fids = el.get("field_ids") or []
        if not fids:
            continue
        text = (el.get("text") or "").strip()
        if not text:
            continue

        bbox_mm = el.get("bbox")
        if not bbox_mm:
            continue

        if artifacts and occlusion_threshold < 1.0 and covered_ratio(bbox_mm, artifacts) >= occlusion_threshold:
            stats["occluded"] += len(fids)
            for fid in fids:
                if parse_item_field_id(fid) is None:
                    occluded_doc_labels.add(canonical_doc_label(fid))
            continue

        x1 = max(0.0, float(bbox_mm["x"]) * sx)
        y1 = max(0.0, float(bbox_mm["y"]) * sy)
        x2 = min(float(new_w), (float(bbox_mm["x"]) + float(bbox_mm["w"])) * sx)
        y2 = min(float(new_h), (float(bbox_mm["y"]) + float(bbox_mm["h"])) * sy)

        if (x2 - x1) < min_box_px or (y2 - y1) < min_box_px:
            stats["too_small"] += len(fids)
            continue

        box = [round(x1), round(y1), round(x2), round(y2)]
        if box[2] <= box[0] or box[3] <= box[1]:
            stats["degenerate"] += len(fids)
            continue

        for fid in fids:
            parsed = parse_item_field_id(fid)
            if parsed is not None:
                item_idx, subfield = parsed
                order = ITEM_SUBFIELD_ORDER.get(subfield, 99)
                items_grouped.setdefault(item_idx, []).append(
                    (order, x1, {"label": subfield, "text": text, "bbox_2d": box})
                )
            else:
                lbl = canonical_doc_label(fid)
                doc_rows.append((y1, x1, {"label": lbl, "text": text, "bbox_2d": box}))

    # Ordenação em ordem de leitura + deduplicação (mesmo label + mesma bbox)
    doc_rows.sort(key=lambda r: (r[0], r[1]))
    doc_items: list[dict[str, Any]] = []
    seen_doc: set[tuple[str, tuple[int, ...]]] = set()
    for _, _, item in doc_rows:
        key = (item["label"], tuple(item["bbox_2d"]))
        if key not in seen_doc:
            seen_doc.add(key)
            doc_items.append(item)

    # Agrupamento estruturado de itens por índice
    item_rows: list[dict[str, Any]] = []
    for item_idx in sorted(items_grouped):
        entries = sorted(items_grouped[item_idx], key=lambda r: (r[0], r[1]))
        fields: list[dict[str, Any]] = []
        seen_cell: set[tuple[str, tuple[int, ...]]] = set()
        for _, _, cell in entries:
            key = (cell["label"], tuple(cell["bbox_2d"]))
            if key not in seen_cell:
                seen_cell.add(key)
                fields.append(cell)
        if not fields:
            continue
        row_box = [
            min(c["bbox_2d"][0] for c in fields),
            min(c["bbox_2d"][1] for c in fields),
            max(c["bbox_2d"][2] for c in fields),
            max(c["bbox_2d"][3] for c in fields),
        ]
        item_rows.append({"item": item_idx, "row_bbox_2d": row_box, "fields": fields})

    stats["doc_fields"] += len(doc_items)
    stats["item_rows"] += len(item_rows)
    stats["item_cells"] += sum(len(r["fields"]) for r in item_rows)
    return doc_items, item_rows, occluded_doc_labels, stats


def _make_record(
    task: str,
    doctype: str,
    sid: str,
    page: int,
    image_rel: str,
    image_size: tuple[int, int],
    user_prompt: str,
    assistant_obj: Any,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "<image>" + user_prompt},
            {"role": "assistant", "content": json.dumps(assistant_obj, ensure_ascii=False)},
        ],
        "images": [image_rel],
        "task": task,
        "doctype": doctype,
        "doc_id": sid,
        "page": page,
        "image_width": image_size[0],
        "image_height": image_size[1],
        "meta": meta or {},
    }


def generate_page_records(
    *,
    doctype: str,
    sid: str,
    page: int,
    image_rel: str,
    image_size: tuple[int, int],
    doc_items: list[dict[str, Any]],
    item_rows: list[dict[str, Any]],
    occluded_doc_labels: set[str],
    cfg: GvqaDatasetConfig,
) -> list[dict[str, Any]]:
    """Constrói todos os registros multi-tarefa (document_kie, items_kie, gvqa_qa) de uma página."""
    rng = _sample_rng(cfg.seed, sid, page)
    records: list[dict[str, Any]] = []

    # 1) Task 1: Full-page Document KIE (sem item_*) — tipicamente página 1
    if cfg.include_document_kie and doc_items:
        records.append(
            _make_record(
                task="document_kie",
                doctype=doctype,
                sid=sid,
                page=page,
                image_rel=image_rel,
                image_size=image_size,
                user_prompt=PROMPT_DOCUMENT_KIE,
                assistant_obj=doc_items,
                meta={"n_fields": len(doc_items)},
            )
        )

    # 2) Task 2: Items Table KIE (focado apenas na tabela de produtos)
    if cfg.include_items_kie:
        if item_rows:
            records.append(
                _make_record(
                    task="items_kie",
                    doctype=doctype,
                    sid=sid,
                    page=page,
                    image_rel=image_rel,
                    image_size=image_size,
                    user_prompt=PROMPT_ITEMS_KIE,
                    assistant_obj=item_rows,
                    meta={"n_items": len(item_rows)},
                )
            )
        elif page == 1 and rng.random() < cfg.empty_items_prob:
            # Ex.: nfe_portal classic_fazenda (sem tabela de itens) -> ensina retornar []
            records.append(
                _make_record(
                    task="items_kie",
                    doctype=doctype,
                    sid=sid,
                    page=page,
                    image_rel=image_rel,
                    image_size=image_size,
                    user_prompt=PROMPT_ITEMS_KIE,
                    assistant_obj=[],
                    meta={"n_items": 0, "empty_table": True},
                )
            )

    # 3) Task 3: GVQA por pergunta (só na página 1 para campos do documento; itens em qualquer página)
    by_label: dict[str, list[dict[str, Any]]] = {}
    for item in doc_items:
        by_label.setdefault(item["label"], []).append(item)

    present_labels = list(by_label.keys())

    # 3a) Perguntas positivas de campo único (priorizando campos críticos do CEAP)
    if cfg.qa_positive_per_doc > 0 and present_labels:
        critical_present = [lbl for lbl in CRITICAL_DOC_FIELDS if lbl in by_label]
        other_present = [lbl for lbl in present_labels if lbl not in critical_present]
        rng.shuffle(critical_present)
        rng.shuffle(other_present)
        chosen = (critical_present + other_present)[: cfg.qa_positive_per_doc]
        for lbl in chosen:
            chosen_item = by_label[lbl][0]
            records.append(
                _make_record(
                    task="gvqa_qa",
                    doctype=doctype,
                    sid=sid,
                    page=page,
                    image_rel=image_rel,
                    image_size=image_size,
                    user_prompt=make_single_field_question(lbl, rng),
                    assistant_obj={
                        "found": True,
                        "label": lbl,
                        "text": chosen_item["text"],
                        "bbox_2d": chosen_item["bbox_2d"],
                    },
                    meta={"qa_type": "single_positive", "target_label": lbl},
                )
            )

    # 3b) Perguntas multi-campo (2 a 4 campos por pergunta, podendo misturar 1 ausente)
    if cfg.qa_multi_per_doc > 0 and len(present_labels) >= 2:
        for _ in range(cfg.qa_multi_per_doc):
            k = min(len(present_labels), rng.randint(2, 4))
            selected = rng.sample(present_labels, k)
            answers = [
                {
                    "found": True,
                    "label": lbl,
                    "text": by_label[lbl][0]["text"],
                    "bbox_2d": by_label[lbl][0]["bbox_2d"],
                }
                for lbl in selected
            ]
            records.append(
                _make_record(
                    task="gvqa_qa",
                    doctype=doctype,
                    sid=sid,
                    page=page,
                    image_rel=image_rel,
                    image_size=image_size,
                    user_prompt=make_multi_field_question(selected, rng),
                    assistant_obj=answers,
                    meta={"qa_type": "multi_positive", "target_labels": selected},
                )
            )

    # 3c) Perguntas sobre itens específicos (pelo índice ou pela descrição/código)
    if cfg.qa_item_per_doc > 0 and item_rows:
        n_q = min(cfg.qa_item_per_doc, len(item_rows))
        chosen_rows = rng.sample(item_rows, n_q)
        for row in chosen_rows:
            field_map = {f["label"]: f for f in row["fields"]}
            subfields = [f["label"] for f in row["fields"]]
            use_anchor = ("descricao" in field_map or "codigo" in field_map) and rng.random() < 0.4
            if use_anchor:
                anchor = (field_map.get("descricao") or field_map["codigo"])["text"]
                prompt = make_item_anchor_question(anchor, subfields, rng)
                qa_type = "item_by_anchor"
            else:
                prompt = make_item_index_question(row["item"], subfields, rng)
                qa_type = "item_by_index"
            records.append(
                _make_record(
                    task="gvqa_qa",
                    doctype=doctype,
                    sid=sid,
                    page=page,
                    image_rel=image_rel,
                    image_size=image_size,
                    user_prompt=prompt,
                    assistant_obj={
                        "found": True,
                        "item": row["item"],
                        "row_bbox_2d": row["row_bbox_2d"],
                        "fields": row["fields"],
                    },
                    meta={"qa_type": qa_type, "target_item": row["item"]},
                )
            )

    # 3d) Perguntas negativas (prioriza campos ocluídos por carimbo/POS, depois opcionais ausentes)
    if cfg.qa_negative_per_doc > 0 and page == 1:
        occluded_only = sorted(occluded_doc_labels - set(present_labels))
        absent_optional = [lbl for lbl in NEGATIVE_CANDIDATE_FIELDS if lbl not in by_label and lbl not in occluded_only]
        rng.shuffle(occluded_only)
        rng.shuffle(absent_optional)
        neg_pool = [(lbl, "negative_occluded") for lbl in occluded_only] + [
            (lbl, "negative_absent") for lbl in absent_optional
        ]
        for lbl, qa_type in neg_pool[: cfg.qa_negative_per_doc]:
            records.append(
                _make_record(
                    task="gvqa_qa",
                    doctype=doctype,
                    sid=sid,
                    page=page,
                    image_rel=image_rel,
                    image_size=image_size,
                    user_prompt=make_single_field_question(lbl, rng),
                    assistant_obj={
                        "found": False,
                        "label": lbl,
                        "text": None,
                        "bbox_2d": None,
                    },
                    meta={"qa_type": qa_type, "target_label": lbl},
                )
            )

    return records


def discover_synthetic_samples(
    synth_dir: Path,
    doctypes: list[str],
    limit: int | None = None,
) -> tuple[list[dict[str, str]], list[str]]:
    """Localiza amostras prontas em ``<synth_dir>/<doctype>/`` (``meta.json`` + ``labels`` + ``images_aug``)."""
    samples: list[dict[str, str]] = []
    missing: list[str] = []

    for doctype in doctypes:
        base = synth_dir / doctype
        meta_root = base / "metadata"
        if not meta_root.is_dir():
            continue
        for meta_path in sorted(meta_root.glob("*/*.meta.json")):
            shard = meta_path.parent.name
            sid = meta_path.name[: -len(".meta.json")]
            label_path = base / "labels" / shard / f"{sid}.json"
            aug_path = base / "images_aug" / shard / f"{sid}.png"
            if not aug_path.exists():
                # Fallback para .jpg caso algum lote tenha salvo JPG
                alt_aug = base / "images_aug" / shard / f"{sid}.jpg"
                if alt_aug.exists():
                    aug_path = alt_aug
            if label_path.exists() and aug_path.exists():
                samples.append(
                    {
                        "doctype": doctype,
                        "shard": shard,
                        "sid": sid,
                        "meta_path": str(meta_path),
                        "label_path": str(label_path),
                        "aug_path": str(aug_path),
                        "images_dir": str(base / "images" / shard),
                    }
                )
            else:
                missing.append(f"{doctype}/{shard}/{sid}")
            if limit is not None and len(samples) >= limit:
                return samples, missing
    return samples, missing


def _process_single_sample(sample: dict[str, str], cfg_dict: dict[str, Any]) -> dict[str, Any]:
    """Worker isolado: redimensiona imagem(ns), gera registros e grava fragmento JSON atômico."""
    cfg = GvqaDatasetConfig(**cfg_dict)
    out_root = Path(cfg.out_dir)

    meta = json.loads(Path(sample["meta_path"]).read_text(encoding="utf-8"))
    label = json.loads(Path(sample["label_path"]).read_text(encoding="utf-8"))
    split = meta.get("split", "train")
    doctype = sample["doctype"]
    shard = sample["shard"]
    sid = sample["sid"]

    n_pages = len(label.get("pages") or [1])
    page_numbers = [1] if cfg.pages == "first" else list(range(1, n_pages + 1))

    all_records: list[dict[str, Any]] = []
    totals: Counter = Counter()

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
            rgb = im.convert("RGB")
            new_h, new_w = smart_resize(rgb.height, rgb.width, cfg.factor, cfg.min_pixels, cfg.max_pixels)
            doc_items, item_rows, occluded_labels, page_stats = extract_page_fields(
                label=label,
                page=page,
                new_w=new_w,
                new_h=new_h,
                occlusion_threshold=cfg.occlusion_threshold,
                min_box_px=cfg.min_box_px,
            )
            totals.update(page_stats)

            if not doc_items and not item_rows and page > 1:
                totals["empty_extra_pages"] += 1
                continue

            fname = f"{sid}.{cfg.image_format}" if page == 1 else f"{sid}_p{page}.{cfg.image_format}"
            image_rel = f"images/{doctype}/{shard}/{fname}"
            dest_img = out_root / image_rel
            if cfg.overwrite_images or not dest_img.exists():
                resized = rgb.resize((new_w, new_h), Image.LANCZOS) if (new_w, new_h) != rgb.size else rgb
                _save_image_atomic(resized, dest_img, cfg)

        page_recs = generate_page_records(
            doctype=doctype,
            sid=sid,
            page=page,
            image_rel=image_rel,
            image_size=(new_w, new_h),
            doc_items=doc_items,
            item_rows=item_rows,
            occluded_doc_labels=occluded_labels,
            cfg=cfg,
        )
        all_records.extend(page_recs)
        for rec in page_recs:
            totals[f"task:{rec['task']}"] += 1
            if rec["task"] == "gvqa_qa":
                totals[f"qa:{rec['meta'].get('qa_type', 'unknown')}"] += 1

    fragment = {
        "split": split,
        "doctype": doctype,
        "sid": sid,
        "records": all_records,
        "stats": dict(totals),
    }
    frag_path = out_root / "records" / doctype / shard / f"{sid}.json"
    _atomic_write_text(frag_path, json.dumps(fragment, ensure_ascii=False))
    return {"split": split, "n_records": len(all_records), "stats": dict(totals)}


def merge_fragments(out_dir: Path, cfg: GvqaDatasetConfig) -> dict[str, Any]:
    """Concatena fragmentos em ``{train,val,test}.jsonl`` em ordem determinística e gera ``dataset_info.json``."""
    out_dir = Path(out_dir)
    lines_by_split: dict[str, list[str]] = {}
    totals: Counter = Counter()
    by_doctype: Counter = Counter()
    n_samples = 0

    for frag_path in sorted((out_dir / "records").glob("*/*/*.json")):
        frag = json.loads(frag_path.read_text(encoding="utf-8"))
        n_samples += 1
        by_doctype[frag["doctype"]] += 1
        totals.update(frag["stats"])
        split = frag["split"]
        buf = lines_by_split.setdefault(split, [])
        for rec in frag["records"]:
            buf.append(json.dumps(rec, ensure_ascii=False))

    for split in {*SPLIT_NAMES, *lines_by_split}:
        split_path = out_dir / f"{split}.jsonl"
        if split in lines_by_split:
            _atomic_write_text(split_path, "\n".join(lines_by_split[split]) + "\n")
        elif split_path.exists():
            split_path.unlink()

    info = {
        "format": "qwen2_5_vl_gvqa_multitask_jsonl",
        "model_family": "qwen2_5_vl",
        "factor": cfg.factor,
        "coord_mode": "abs_pixels",
        "min_pixels": cfg.min_pixels,
        "max_pixels": cfg.max_pixels,
        "image_format": cfg.image_format,
        "pages": cfg.pages,
        "occlusion_threshold": cfg.occlusion_threshold,
        "min_box_px": cfg.min_box_px,
        "seed": cfg.seed,
        "synth_dir": cfg.synth_dir,
        "samples": n_samples,
        "samples_by_doctype": dict(sorted(by_doctype.items())),
        "records_by_split": {s: len(v) for s, v in sorted(lines_by_split.items())},
        "stats": dict(sorted(totals.items())),
    }
    _atomic_write_text(out_dir / "dataset_info.json", json.dumps(info, ensure_ascii=False, indent=2))
    return info


def build_gvqa_dataset(cfg: GvqaDatasetConfig, log=print) -> dict[str, Any]:
    """Orquestra a construção completa do dataset multi-tarefa GVQA."""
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

    # Limpa fragmentos antigos antes de reconstruir (evita misturar rodadas com --limit diferente)
    records_dir = out_dir / "records"
    if records_dir.exists():
        for old in records_dir.glob("*/*/*.json"):
            old.unlink()

    cfg_dict = cfg.model_dump()
    log(f"Processando {len(samples)} documentos sintéticos ({cfg.doctypes}) com workers={cfg.workers}...")

    if cfg.workers <= 1:
        for idx, sample in enumerate(samples, start=1):
            _process_single_sample(sample, cfg_dict)
            if idx % 1000 == 0 or idx == len(samples):
                log(f"  {idx}/{len(samples)} concluídos")
    else:
        done = 0
        with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
            futs = [pool.submit(_process_single_sample, s, cfg_dict) for s in samples]
            for fut in as_completed(futs):
                fut.result()
                done += 1
                if done % 1000 == 0 or done == len(samples):
                    log(f"  {done}/{len(samples)} concluídos")

    info = merge_fragments(out_dir, cfg)
    log(f"Dataset pronto em {out_dir}: {info['records_by_split']}")
    return info
