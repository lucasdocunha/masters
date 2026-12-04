#!/usr/bin/env python3
"""Constrói o dataset multi-tarefa GVQA (document_kie + items_kie + gvqa_qa) para Qwen2.5-VL.

Lê diretamente a saída bruta de ``Generate-Synthetic-Brazil-Documents``
(``/datasets/Images/nfe_sinteticas/{danfe,nfe_portal}``).

Uso:
    uv run python scripts/gvqa/build_dataset.py --config configs/gvqa/dataset_nfe_50k.yaml
    uv run python scripts/gvqa/build_dataset.py -c configs/gvqa/dataset_nfe_50k.yaml --limit 100 --render-sanity 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[2] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import yaml
from PIL import Image, ImageDraw

from dados.config import SYNTH_NFE_DIR
from dados.gvqa.dataset_builder import GvqaDatasetConfig, build_gvqa_dataset


def render_sanity_overlays(dataset_dir: Path, n_samples: int = 5) -> None:
    """Desenha as bboxes do JSONL sobre as imagens redimensionadas para inspeção visual."""
    train_jsonl = dataset_dir / "train.jsonl"
    if not train_jsonl.exists() or n_samples <= 0:
        return

    out_dir = dataset_dir / "sanity_overlays"
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered = 0

    with open(train_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if rendered >= n_samples:
                break
            rec = json.loads(line)
            if rec.get("task") not in ("document_kie", "items_kie"):
                continue
            img_path = dataset_dir / rec["images"][0]
            if not img_path.exists():
                continue
            with Image.open(img_path) as im:
                canvas = im.convert("RGB")
            draw = ImageDraw.Draw(canvas)
            payload = json.loads(rec["messages"][-1]["content"])

            if rec["task"] == "document_kie":
                for item in payload:
                    x1, y1, x2, y2 = item["bbox_2d"]
                    draw.rectangle([x1, y1, x2, y2], outline=(37, 99, 235), width=2)
                    draw.text((x1 + 2, max(0, y1 - 12)), item["label"], fill=(37, 99, 235))
            else:
                for row in payload:
                    rx1, ry1, rx2, ry2 = row["row_bbox_2d"]
                    draw.rectangle([rx1, ry1, rx2, ry2], outline=(236, 72, 153), width=2)
                    for cell in row.get("fields", []):
                        x1, y1, x2, y2 = cell["bbox_2d"]
                        draw.rectangle([x1, y1, x2, y2], outline=(5, 150, 105), width=1)

            out_name = f"{rendered:02d}_{rec['task']}_{rec['doc_id']}_p{rec['page']}.png"
            canvas.save(out_dir / out_name)
            rendered += 1

    print(f"Overlays de sanity check salvos em {out_dir} ({rendered} arquivos).")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Construtor de dataset multi-tarefa GVQA (NF-e). Padrão: smoke test (100 docs + 10 overlays). Use --full para o lote completo."
    )
    parser.add_argument("-c", "--config", type=Path, default=Path("configs/gvqa/dataset_nfe_50k.yaml"))
    parser.add_argument("--synth-dir", type=Path, default=None, help="Sobrescreve synth_dir do YAML")
    parser.add_argument("--out-dir", type=Path, default=None, help="Sobrescreve out_dir do YAML")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--full", action="store_true", help="Processa o lote completo (desliga o smoke test padrão de 100 docs)")
    parser.add_argument("--limit", type=int, default=None, help="Limita nº de documentos (padrão sem --full: 100)")
    parser.add_argument("--pages", choices=["first", "all"], default=None)
    parser.add_argument("--render-sanity", type=int, default=None, help="Salva N overlays com bboxes (padrão: 10 no smoke, 20 no --full)")
    args = parser.parse_args()

    raw_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) if args.config.exists() else {}
    raw_cfg.setdefault("synth_dir", str(SYNTH_NFE_DIR))

    is_smoke = (not args.full) and (args.limit is None)
    if args.synth_dir is not None:
        raw_cfg["synth_dir"] = str(args.synth_dir)
    if args.out_dir is not None:
        raw_cfg["out_dir"] = str(args.out_dir)
    elif is_smoke:
        # No smoke test padrão, grava em pasta separada (*_mini) para não sujar o lote completo
        base_out = str(raw_cfg.get("out_dir", "/datasets/Images/nfe_sinteticas_gvqa")).rstrip("/")
        raw_cfg["out_dir"] = f"{base_out}_mini"

    if args.workers is not None:
        raw_cfg["workers"] = args.workers
    if args.full:
        raw_cfg["limit"] = None
    elif args.limit is not None:
        raw_cfg["limit"] = args.limit if args.limit > 0 else None
    else:
        raw_cfg["limit"] = 100

    if args.pages is not None:
        raw_cfg["pages"] = args.pages

    render_sanity = args.render_sanity if args.render_sanity is not None else (20 if args.full else 10)
    mode_label = "LOTE COMPLETO (--full)" if args.full else f"SMOKE TEST (limit={raw_cfg['limit']})"
    print(f"=== build_dataset [{mode_label}] | in={raw_cfg['synth_dir']} -> out={raw_cfg['out_dir']} ===")

    cfg = GvqaDatasetConfig(**raw_cfg)
    info = build_gvqa_dataset(cfg)
    print(json.dumps(info, ensure_ascii=False, indent=2))

    if render_sanity > 0:
        render_sanity_overlays(Path(cfg.out_dir), n_samples=render_sanity)


if __name__ == "__main__":
    main()
