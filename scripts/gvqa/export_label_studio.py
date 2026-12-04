#!/usr/bin/env python3
"""Utilitário de exportação em lotes para o Label Studio e conversão reversa (Stage-2).

Modos:
1. ``to-ls``: lê ``predictions_raw.jsonl`` e gera lotes filtrados por ``confidence_tier``
   (ex.: 500 tarefas por arquivo) + ``label_studio_config.xml``.
2. ``from-ls``: lê o JSON exportado do Label Studio após revisão humana e gera
   ``real_train.jsonl`` no mesmo formato multi-tarefa (``document_kie``, ``items_kie``,
   ``gvqa_qa``) para fine-tuning Stage-2 (sintético + real).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[2] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from dados.gvqa.dataset_builder import GvqaDatasetConfig
from dados.gvqa.label_studio import (
    build_label_studio_xml,
    ls_export_to_gvqa_records,
    prediction_to_ls_task,
)


def cmd_to_ls(args: argparse.Namespace) -> None:
    tiers = set(args.tiers.split(",")) if args.tiers else None
    prefix = args.image_url_prefix.rstrip("/")
    tasks: list[dict[str, Any]] = []

    with open(args.predictions_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            tier = (rec.get("validation") or {}).get("confidence_tier", "low")
            if tiers is not None and tier not in tiers:
                continue
            tasks.append(
                prediction_to_ls_task(
                    doc_id=rec["doc_id"],
                    page=rec.get("page", 1),
                    image_url=f"{prefix}/{rec['image_file']}",
                    img_w=int(rec["image_width"]),
                    img_h=int(rec["image_height"]),
                    doc_fields=rec["doc_fields"],
                    item_rows=rec["item_rows"],
                    validation=rec["validation"],
                    model_version=rec.get("model_version", "qwen25vl_gvqa"),
                    ceap_row=rec.get("ceap"),
                    include_item_row=args.include_item_row,
                )
            )

    if args.sort_order == "asc":
        tasks.sort(key=lambda t: t["predictions"][0]["score"])
    elif args.sort_order == "desc":
        tasks.sort(key=lambda t: t["predictions"][0]["score"], reverse=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "label_studio_config.xml").write_text(
        build_label_studio_xml(include_item_row=args.include_item_row), encoding="utf-8"
    )

    batch_size = args.batch_size or len(tasks) or 1
    for b_idx, start in enumerate(range(0, len(tasks), batch_size), start=1):
        chunk = tasks[start : start + batch_size]
        out_path = args.out_dir / f"label_studio_batch_{b_idx:03d}.json"
        out_path.write_text(json.dumps(chunk, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Exportadas {len(tasks)} tarefas em {args.out_dir} (lotes de até {batch_size}).")


def cmd_from_ls(args: argparse.Namespace) -> None:
    ls_tasks = json.loads(args.ls_export_json.read_text(encoding="utf-8"))
    img_prefix = args.image_rel_prefix.rstrip("/")

    def _resolve_img(task: dict[str, Any]) -> str:
        data = task.get("data") or {}
        doc_id = data.get("doc_id") or task.get("id")
        page = data.get("page", 1)
        return f"{img_prefix}/{doc_id}_p{page}.png"

    cfg = GvqaDatasetConfig(seed=args.seed)
    records = ls_export_to_gvqa_records(ls_tasks, image_rel_resolver=_resolve_img, cfg=cfg)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Convertidas {len(ls_tasks)} tarefas do Label Studio -> {len(records)} registros em {args.out_jsonl}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Conversor Label Studio <-> GVQA JSONL")
    sub = parser.add_subparsers(dest="command", required=True)

    p_to = sub.add_parser("to-ls", help="Filtra e divide predictions_raw.jsonl em lotes para o Label Studio")
    p_to.add_argument("--predictions-jsonl", type=Path, required=True)
    p_to.add_argument("--out-dir", type=Path, required=True)
    p_to.add_argument("--tiers", type=str, default=None, help="Ex: 'high' ou 'medium,low'")
    p_to.add_argument("--batch-size", type=int, default=500)
    p_to.add_argument("--sort-order", choices=["asc", "desc", "none"], default="asc")
    p_to.add_argument("--image-url-prefix", type=str, default="/data/local-files/?d=ceap_nfe_gvqa/images")
    p_to.add_argument("--include-item-row", action="store_true")
    p_to.set_defaults(func=cmd_to_ls)

    p_from = sub.add_parser("from-ls", help="Converte export revisado do Label Studio em JSONL Stage-2")
    p_from.add_argument("--ls-export-json", type=Path, required=True)
    p_from.add_argument("--out-jsonl", type=Path, required=True)
    p_from.add_argument("--image-rel-prefix", type=str, default="images")
    p_from.add_argument("--seed", type=int, default=42)
    p_from.set_defaults(func=cmd_from_ls)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
