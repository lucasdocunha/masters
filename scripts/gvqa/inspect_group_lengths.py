#!/usr/bin/env python3
"""Mede o comprimento real (tokens) das conversas agrupadas por imagem e a taxa de truncamento.

Serve para calibrar ``group_chars_per_token`` / ``group_token_margin`` da config de treino.

    python scripts/gvqa/inspect_group_lengths.py -c configs/gvqa/train_qwen25vl_7b_h100.yaml -n 500
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import yaml
from PIL import Image
from transformers import AutoProcessor

from dados.gvqa.collator import JsonlGvqaDataset, format_qwen_messages


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", type=Path, required=True)
    ap.add_argument("-n", "--num", type=int, default=500)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    d = cfg["data"]
    dataset_dir = Path(d["dataset_dir"])
    max_seq_len = int(d.get("max_seq_len", 8192))
    processor = AutoProcessor.from_pretrained(
        cfg["model"]["name_or_path"], min_pixels=int(d["min_pixels"]), max_pixels=int(d["max_pixels"]), use_fast=True
    )
    flat = JsonlGvqaDataset(dataset_dir / d.get("train_file", "train.jsonl"), image_root=dataset_dir)
    ds = JsonlGvqaDataset(
        dataset_dir / d.get("train_file", "train.jsonl"),
        image_root=dataset_dir,
        group_by_image=True,
        max_seq_len=max_seq_len,
        factor=int(d.get("factor", 28)),
        chars_per_token=float(d.get("group_chars_per_token", 2.5)),
        margin=int(d.get("group_token_margin", 256)),
    )
    print(f"registros: {len(flat)} | conversas agrupadas: {len(ds)} | redução: {len(flat) / max(len(ds), 1):.2f}x")

    idxs = random.Random(0).sample(range(len(ds)), min(args.num, len(ds)))
    lengths, turns = [], []
    for i in idxs:
        rec = ds[i]
        with Image.open(rec["_image_path"]) as im:
            img = im.convert("RGB")
        text = processor.apply_chat_template(format_qwen_messages(rec, img), tokenize=False)
        n = processor(text=[text], images=[img], return_tensors="pt")["input_ids"].shape[1]
        lengths.append(n)
        turns.append(sum(m["role"] == "assistant" for m in rec["messages"]))

    lengths.sort()
    q = lambda p: lengths[min(len(lengths) - 1, int(p * len(lengths)))]
    over = sum(n > max_seq_len for n in lengths)
    print(f"tokens  p50={q(0.5)}  p95={q(0.95)}  máx={lengths[-1]}  (max_seq_len={max_seq_len})")
    print(f"turnos/conversa médio: {sum(turns) / len(turns):.2f}")
    print(f"acima de max_seq_len: {over}/{len(lengths)} ({100 * over / len(lengths):.1f}%)")


if __name__ == "__main__":
    main()
