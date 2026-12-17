#!/usr/bin/env python3
"""Treina um detector YOLO26 (77 classes NF-e) para uso no Ultralytics ``solutions.OCR``.

Uso:
    python scripts/yolo_ocr/train.py --config configs/yolo_ocr/train_yolo26_h100.yaml
    python scripts/yolo_ocr/train.py -c configs/yolo_ocr/train_yolo26_h100.yaml --model yolo26l.pt --epochs 60
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml


def _parse_device(raw: str) -> str | int | list[int]:
    if raw.lower() == "cpu":
        return "cpu"
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) == 1 and parts[0].isdigit():
        return int(parts[0])
    if parts and all(p.isdigit() for p in parts):
        return [int(p) for p in parts]
    return raw


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tuning YOLO26 nos dados sintéticos de NF-e")
    parser.add_argument("-c", "--config", type=Path, default=Path("configs/yolo_ocr/train_yolo26_h100.yaml"))
    parser.add_argument("--model", type=str, default=None, help="Checkpoint YOLO26 (ex.: yolo26m.pt, yolo26l.pt)")
    parser.add_argument("--data", type=Path, default=None, help="Sobrescreve data.yaml da config")
    parser.add_argument("--project", type=Path, default=None, help="Diretório raiz de saída dos runs")
    parser.add_argument("--name", type=str, default=None, help="Nome do experimento dentro de project")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None, help="Ex.: '0', '0,1', 'cpu'")
    parser.add_argument("--fraction", type=float, default=None, help="Fração do dataset de treino (útil p/ smoke)")
    parser.add_argument("--resume", type=Path, default=None, help="Caminho para weights/last.pt para retomar treino")
    args = parser.parse_args()

    cfg: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8")) if args.config.exists() else {}

    if args.resume is not None:
        from ultralytics import YOLO

        print(f"=== Retomando treino YOLO26 de {args.resume} ===")
        model = YOLO(str(args.resume))
        results = model.train(resume=True)
        print(f"Melhor peso salvo em: {Path(results.save_dir) / 'weights' / 'best.pt'}")
        return

    model_name = args.model or cfg.pop("model", "yolo26m.pt")
    cfg.pop("model", None)

    overrides: dict[str, Any] = {
        "data": str(args.data) if args.data is not None else None,
        "project": str(args.project) if args.project is not None else None,
        "name": args.name,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "device": _parse_device(args.device) if args.device is not None else None,
        "fraction": args.fraction,
    }
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v

    data_yaml = Path(cfg["data"])
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"data.yaml não encontrado em {data_yaml}. Rode scripts/yolo_ocr/build_dataset.py antes."
        )

    from ultralytics import YOLO

    print(f"=== Treino YOLO26 | model={model_name} | data={data_yaml} | imgsz={cfg.get('imgsz')} | epochs={cfg.get('epochs')} ===")
    model = YOLO(model_name)
    results = model.train(**cfg)
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    print(f"=== Concluído | best.pt: {best_pt} ===")


if __name__ == "__main__":
    main()
