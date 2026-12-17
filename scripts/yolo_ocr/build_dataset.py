#!/usr/bin/env python3
"""Constrói o dataset YOLO26 (77 classes NF-e) a partir das NF-es sintéticas.

Lê diretamente a saída bruta de ``Generate-Synthetic-Brazil-Documents``
(``/datasets/Images/nfe_sinteticas/{danfe,nfe_portal}``) e gera
``images/{train,val,test}``, ``labels/{train,val,test}`` e ``data.yaml``.

Uso:
    uv run python scripts/yolo_ocr/build_dataset.py                 # smoke (100 docs -> *_mini)
    uv run python scripts/yolo_ocr/build_dataset.py --full          # lote completo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[2] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from PIL import Image, ImageDraw

from dados.config import SYNTH_NFE_DIR
from dados.yolo_ocr import YOLO_NFE_CLASSES, YoloDatasetConfig, build_yolo_dataset


def render_sanity_overlays(dataset_dir: Path, n_samples: int = 5) -> None:
    """Desenha as caixas YOLO convertidas sobre as imagens para conferência visual."""
    if n_samples <= 0:
        return
    train_imgs = sorted((dataset_dir / "images" / "train").glob("*"))
    if not train_imgs:
        return

    out_dir = dataset_dir / "sanity_overlays"
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered = 0

    for img_path in train_imgs[:n_samples]:
        lbl_path = dataset_dir / "labels" / "train" / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        with Image.open(img_path) as im:
            canvas = im.convert("RGB")
        w, h = canvas.size
        draw = ImageDraw.Draw(canvas)

        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            cx, cy, bw, bh = (float(v) for v in parts[1:])
            x1 = round((cx - bw / 2.0) * w)
            y1 = round((cy - bh / 2.0) * h)
            x2 = round((cx + bw / 2.0) * w)
            y2 = round((cy + bh / 2.0) * h)
            label = YOLO_NFE_CLASSES[cls_id] if 0 <= cls_id < len(YOLO_NFE_CLASSES) else str(cls_id)
            color = (5, 150, 105) if label.startswith("item_") else (37, 99, 235)
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            draw.text((x1 + 2, max(0, y1 - 12)), label, fill=color)

        canvas.save(out_dir / f"{rendered:02d}_{img_path.stem}.png")
        rendered += 1

    print(f"Overlays de sanity check salvos em {out_dir} ({rendered} arquivos).")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Construtor de dataset YOLO26 (NF-e). Padrão: smoke (100 docs). Use --full para o lote completo."
    )
    parser.add_argument("--synth-dir", type=Path, default=SYNTH_NFE_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--full", action="store_true", help="Processa o lote completo (desliga o smoke de 100 docs)")
    parser.add_argument("--limit", type=int, default=None, help="Limita nº de documentos (padrão sem --full: 100)")
    parser.add_argument("--pages", choices=["first", "all"], default="first")
    parser.add_argument("--copy-images", action="store_true", help="Copia imagens em vez de criar symlinks")
    parser.add_argument("--render-sanity", type=int, default=None, help="Salva N overlays PNG de conferência")
    args = parser.parse_args()

    is_smoke = (not args.full) and (args.limit is None)
    default_out = Path("/datasets/Images/nfe_sinteticas_yolo26")
    out_dir = args.out_dir or (Path(f"{default_out}_mini") if is_smoke else default_out)

    if args.full:
        limit = None
    elif args.limit is not None:
        limit = args.limit if args.limit > 0 else None
    else:
        limit = 100

    render_sanity = args.render_sanity if args.render_sanity is not None else (20 if args.full else 10)
    mode_label = "LOTE COMPLETO (--full)" if args.full else f"SMOKE TEST (limit={limit})"
    print(f"=== build_yolo_dataset [{mode_label}] | in={args.synth_dir} -> out={out_dir} ===")

    cfg = YoloDatasetConfig(
        synth_dir=str(args.synth_dir),
        out_dir=str(out_dir),
        workers=args.workers,
        limit=limit,
        pages=args.pages,
        copy_images=args.copy_images,
    )
    info = build_yolo_dataset(cfg)
    print(json.dumps(info, ensure_ascii=False, indent=2))

    if render_sanity > 0:
        render_sanity_overlays(Path(cfg.out_dir), n_samples=render_sanity)


if __name__ == "__main__":
    main()
