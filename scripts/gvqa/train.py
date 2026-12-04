#!/usr/bin/env python3
"""Fine-tuning distribuído (8x H100 DeepSpeed) ou local (RTX 3090 QLoRA) do Qwen2.5-VL para GVQA.

Suporta ``Qwen2.5-VL-7B-Instruct``, ``32B-Instruct`` e ``72B-Instruct`` via config YAML.

Exemplos:
    # Local smoke test (1x RTX 3090, QLoRA 4-bit)
    uv run python scripts/gvqa/train.py --config configs/gvqa/train_qwen25vl_7b_local_3090.yaml

    # 8x H100 (DeepSpeed ZeRO-2 / ZeRO-3)
    torchrun --nproc_per_node=8 scripts/gvqa/train.py --config configs/gvqa/train_qwen25vl_7b_h100.yaml
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import os
import sys
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[2] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch
import yaml
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
    set_seed,
)

from dados.gvqa.collator import (
    JsonlGvqaDataset,
    Qwen25VLDataCollator,
    verify_dataset_geometry,
)


def _resolve_dtype(name: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
    }
    return mapping.get(name.lower(), torch.bfloat16)


def _resolve_attn_implementation(requested: str) -> str:
    if requested == "flash_attention_2" and importlib.util.find_spec("flash_attn") is None:
        print(
            "[aviso] `flash_attn` não instalado neste ambiente; usando `sdpa` "
            "(PyTorch SDPA já despacha kernels FlashAttention nativos na H100)."
        )
        return "sdpa"
    return requested


def _build_model(cfg: dict[str, Any]) -> Any:
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    method = train_cfg.get("method", "lora").lower()
    torch_dtype = _resolve_dtype(model_cfg.get("torch_dtype", "bfloat16"))
    attn_impl = _resolve_attn_implementation(model_cfg.get("attn_implementation", "sdpa"))

    load_kwargs: dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "attn_implementation": attn_impl,
        "trust_remote_code": model_cfg.get("trust_remote_code", True),
    }

    if method == "qlora":
        from transformers import BitsAndBytesConfig

        qcfg = cfg.get("quantization") or {}
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=qcfg.get("load_in_4bit", True),
            bnb_4bit_quant_type=qcfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=_resolve_dtype(qcfg.get("bnb_4bit_compute_dtype", "bfloat16")),
            bnb_4bit_use_double_quant=qcfg.get("bnb_4bit_use_double_quant", True),
        )
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        load_kwargs["device_map"] = {"": local_rank}

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_cfg["name_or_path"],
        **load_kwargs,
    )
    model.config.use_cache = False

    if method in ("lora", "qlora"):
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        if method == "qlora":
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=train_cfg.get("gradient_checkpointing", True),
            )
        elif train_cfg.get("gradient_checkpointing", True):
            model.enable_input_require_grads()

        peft_cfg = cfg.get("peft") or {}
        lora_config = LoraConfig(
            r=peft_cfg.get("r", 32),
            lora_alpha=peft_cfg.get("lora_alpha", 64),
            lora_dropout=peft_cfg.get("lora_dropout", 0.05),
            bias=peft_cfg.get("bias", "none"),
            task_type="CAUSAL_LM",
            target_modules=peft_cfg.get(
                "target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ),
            modules_to_save=peft_cfg.get("modules_to_save"),
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tuning Qwen2.5-VL para GVQA (NF-e)")
    parser.add_argument("-c", "--config", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume-from-checkpoint", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="Interrompe após N passos (benchmark)")
    parser.add_argument("--local_rank", type=int, default=-1, help="Passado pelo DeepSpeed/torchrun")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    set_seed(int(cfg.get("seed", 42)))

    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    if args.dataset_dir is not None:
        data_cfg["dataset_dir"] = str(args.dataset_dir)
    if args.output_dir is not None:
        train_cfg["output_dir"] = str(args.output_dir)

    dataset_dir = Path(data_cfg["dataset_dir"])
    factor = int(data_cfg.get("factor", 28))
    min_pixels = int(data_cfg.get("min_pixels", 200704))
    max_pixels = int(data_cfg.get("max_pixels", 1605632))

    # Trava de segurança: aborta se min_pixels/max_pixels não baterem com dataset_info.json
    verify_dataset_geometry(dataset_dir, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)

    processor = AutoProcessor.from_pretrained(
        cfg["model"]["name_or_path"],
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        trust_remote_code=cfg["model"].get("trust_remote_code", True),
        use_fast=bool(data_cfg.get("use_fast_processor", True)),
    )

    max_seq_len = int(data_cfg.get("max_seq_len", 8192))
    grouping_kwargs: dict[str, Any] = {
        "group_by_image": bool(data_cfg.get("group_by_image", False)),
        "max_seq_len": max_seq_len,
        "factor": factor,
        "chars_per_token": float(data_cfg.get("group_chars_per_token", 2.5)),
        "margin": int(data_cfg.get("group_token_margin", 256)),
        "seed": int(cfg.get("seed", 42)),
    }

    train_dataset = JsonlGvqaDataset(
        dataset_dir / data_cfg.get("train_file", "train.jsonl"),
        image_root=dataset_dir,
        allowed_tasks=data_cfg.get("allowed_tasks"),
        max_samples=data_cfg.get("max_train_samples"),
        **grouping_kwargs,
    )
    val_path = dataset_dir / data_cfg.get("val_file", "val.jsonl")
    eval_dataset = (
        JsonlGvqaDataset(
            val_path,
            image_root=dataset_dir,
            allowed_tasks=data_cfg.get("allowed_tasks"),
            max_samples=data_cfg.get("max_val_samples"),
            **grouping_kwargs,
        )
        if val_path.exists()
        else None
    )

    print(
        f"[dados] treino: {len(train_dataset)} itens"
        + (f" | validação: {len(eval_dataset)} itens" if eval_dataset is not None else "")
        + (" (agrupados por imagem)" if grouping_kwargs["group_by_image"] else "")
    )

    collator = Qwen25VLDataCollator(
        processor=processor,
        max_seq_len=max_seq_len,
    )

    output_dir = Path(train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_strategy = train_cfg.get("eval_strategy", "steps") if eval_dataset is not None else "no"
    report_to = train_cfg.get("report_to", "none")
    if report_to == "tensorboard" and importlib.util.find_spec("tensorboard") is None:
        print("[aviso] `tensorboard` não instalado; desabilitando report_to.")
        report_to = "none"

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    deepspeed_cfg = train_cfg.get("deepspeed")
    if world_size <= 1 and deepspeed_cfg:
        print("[aviso] Execução em 1 GPU (WORLD_SIZE=1); ignorando DeepSpeed para rodar direto em PyTorch bf16.")
        deepspeed_cfg = None

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    warmup_kwargs: dict[str, Any] = {}
    if "warmup_ratio" in ta_params:
        warmup_kwargs["warmup_ratio"] = float(train_cfg.get("warmup_ratio", 0.03))
        if "warmup_steps" in train_cfg:
            warmup_kwargs["warmup_steps"] = int(train_cfg["warmup_steps"])
    else:
        # transformers >= 5.0 unificou warmup_ratio em warmup_steps (aceita float em [0, 1) ou int)
        warmup_kwargs["warmup_steps"] = float(
            train_cfg.get("warmup_steps", train_cfg.get("warmup_ratio", 0.03))
        )

    num_workers = int(train_cfg.get("dataloader_num_workers", 4))

    # Instancia TrainingArguments ANTES de _build_model (necessário p/ ZeRO-3 sharded init em 32B/72B)
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=float(train_cfg.get("num_train_epochs", 2)),
        per_device_train_batch_size=int(train_cfg.get("per_device_train_batch_size", 1)),
        per_device_eval_batch_size=int(train_cfg.get("per_device_eval_batch_size", 1)),
        gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 4)),
        learning_rate=float(train_cfg.get("learning_rate", 1.0e-4)),
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        max_grad_norm=float(train_cfg.get("max_grad_norm", 1.0)),
        optim=train_cfg.get("optim", "adamw_torch"),
        bf16=bool(train_cfg.get("bf16", True)),
        tf32=bool(train_cfg.get("tf32", True)),
        gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=num_workers,
        dataloader_pin_memory=bool(train_cfg.get("dataloader_pin_memory", True)),
        dataloader_persistent_workers=bool(train_cfg.get("dataloader_persistent_workers", True)) and num_workers > 0,
        dataloader_prefetch_factor=int(train_cfg.get("dataloader_prefetch_factor", 4)) if num_workers > 0 else None,
        max_steps=args.max_steps if args.max_steps is not None else -1,
        logging_steps=int(train_cfg.get("logging_steps", 20)),
        eval_strategy=eval_strategy,
        eval_steps=int(train_cfg.get("eval_steps", 500)) if eval_strategy == "steps" else None,
        save_strategy=train_cfg.get("save_strategy", "steps"),
        save_steps=int(train_cfg.get("save_steps", 500)),
        save_total_limit=int(train_cfg.get("save_total_limit", 3)),
        deepspeed=deepspeed_cfg,
        report_to=report_to,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        **warmup_kwargs,
    )

    model = _build_model(cfg)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
    )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    final_dir = output_dir / "final_adapter"
    trainer.save_model(str(final_dir))
    if trainer.is_world_process_zero():
        processor.save_pretrained(str(final_dir))
        (final_dir / "train_config.yaml").write_text(
            yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        print(f"Checkpoint final salvo em {final_dir}")


if __name__ == "__main__":
    main()
