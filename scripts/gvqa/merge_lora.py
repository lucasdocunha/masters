#!/usr/bin/env python3
"""Faz merge do adapter LoRA (+ visual.merger) no modelo base Qwen2.5-VL.

Necessário para inferência em vLLM com 100% de fidelidade quando o treino usou
``modules_to_save: ["visual.merger"]``, além de eliminar overhead de LoRA.
Idempotente: se ``--out-dir/config.json`` já existir (e sem ``--force``), pula.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA + visual.merger para Qwen2.5-VL")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if (args.out_dir / "config.json").exists() and not args.force:
        print(f"Modelo merged já existe em {args.out_dir} (use --force para refazer).")
        return

    print(f"Carregando base '{args.base_model}' + adapter '{args.adapter_path}'...")
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )
    merged = PeftModel.from_pretrained(base, str(args.adapter_path)).merge_and_unload()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Salvando modelo merged bf16 em {args.out_dir}...")
    merged.save_pretrained(str(args.out_dir), safe_serialization=True)

    proc_src = str(args.adapter_path) if (args.adapter_path / "preprocessor_config.json").exists() else args.base_model
    processor = AutoProcessor.from_pretrained(proc_src, trust_remote_code=True)
    processor.save_pretrained(str(args.out_dir))
    print("Merge concluído com sucesso!")


if __name__ == "__main__":
    main()
