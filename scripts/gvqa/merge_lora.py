#!/usr/bin/env python3
"""Faz merge do adapter LoRA (+ visual.merger) no modelo base Qwen2.5-VL.

Necessário para inferência em vLLM com 100% de fidelidade quando o treino usou
``modules_to_save: ["visual.merger"]``, além de eliminar overhead de LoRA.
Idempotente: se ``--out-dir/config.json`` já existir (e sem ``--force``), pula.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


_ROPE_KEYS = ("rope_scaling", "rope_parameters")


def _fix_rope_scaling(node: Any) -> int:
    """Normaliza `rope_scaling` para o formato moderno (recursivo). Retorna nº de correções.

    O config original do Qwen2.5-VL traz {"type": "mrope", "mrope_section": [...]}. O vLLM converte
    isso em memória para rope_type="default" mas mantém type="mrope"; como `text_config.rope_scaling`
    e `rope_scaling` são o mesmo dict, a 2ª passada acusa conflito type/rope_type. Gravar só
    {"rope_type": "default", "mrope_section": [...]} evita isso (o vLLM detecta M-RoPE pelo mrope_section).
    """
    fixed = 0
    if isinstance(node, dict):
        for key in _ROPE_KEYS:
            rs = node.get(key)
            if not isinstance(rs, dict):
                continue
            before = dict(rs)
            legacy = rs.pop("type", None)
            if "rope_type" not in rs and legacy is not None:
                rs["rope_type"] = legacy
            if rs.get("rope_type") == "mrope":
                rs["rope_type"] = "default"
            if rs != before:
                print(f"[config] {key}: {before} -> {rs}")
                fixed += 1
        for value in node.values():
            fixed += _fix_rope_scaling(value)
    return fixed


def fix_config_for_vllm(out_dir: Path) -> None:
    cfg_path = out_dir / "config.json"
    if not cfg_path.exists():
        return
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    n = _fix_rope_scaling(cfg)
    if n:
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[config] rope_scaling ajustado para o vLLM ({n} ocorrência(s)) em {cfg_path}")
    else:
        print(f"[config] rope_scaling já compatível com o vLLM em {cfg_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA + visual.merger para Qwen2.5-VL")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if (args.out_dir / "config.json").exists() and not args.force:
        print(f"Modelo merged já existe em {args.out_dir} (use --force para refazer).")
        fix_config_for_vllm(args.out_dir)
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
    fix_config_for_vllm(args.out_dir)
    print("Merge concluído com sucesso!")


if __name__ == "__main__":
    main()
