#!/usr/bin/env python3
"""Avalia um checkpoint Qwen2.5-VL (base ou LoRA) no split sintético val/test.

Calcula IoU@0.5 / IoU@0.75, Grounded F1 (document_kie e items_kie), erro médio
de contagem de itens e taxa de alucinação em perguntas negativas/ocluídas.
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

from PIL import Image
from tqdm import tqdm

from dados.gvqa.collator import format_qwen_messages, verify_dataset_geometry
from dados.gvqa.metrics import (
    aggregate_synthetic_report,
    evaluate_field_list,
    evaluate_gvqa_qa,
    evaluate_items_kie,
)
from dados.gvqa.parsers import parse_document_kie, parse_gvqa_qa, parse_items_kie
from dados.gvqa.schema import DEFAULT_MAX_PIXELS, DEFAULT_MIN_PIXELS, QWEN25_FACTOR


def _max_tokens_for_task(task: str) -> int:
    if task == "items_kie":
        return 6144
    if task == "document_kie":
        return 2048
    return 512


def _run_hf_eval(
    records: list[dict[str, Any]],
    dataset_dir: Path,
    model_name: str,
    adapter_path: Path | None,
    min_pixels: int,
    max_pixels: int,
    device: str,
) -> list[str]:
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(
        str(adapter_path) if (adapter_path and (adapter_path / "preprocessor_config.json").exists()) else model_name,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        trust_remote_code=True,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True,
    )
    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()

    outputs: list[str] = []
    for rec in tqdm(records, desc="Avaliação sintética (HF)"):
        img_path = dataset_dir / rec["images"][0]
        with Image.open(img_path) as im:
            pil_img = im.convert("RGB")
        # Remove o turno do assistente antes de gerar
        prompt_rec = {"messages": rec["messages"][:-1]}
        messages = format_qwen_messages(prompt_rec, pil_img)
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[pil_img], return_tensors="pt").to(model.device)
        with torch.inference_mode():
            gen = model.generate(
                **inputs,
                max_new_tokens=_max_tokens_for_task(rec["task"]),
                do_sample=False,
            )
        gen_ids = gen[0, inputs["input_ids"].shape[1] :]
        outputs.append(processor.decode(gen_ids, skip_special_tokens=True).strip())
    return outputs


def _run_vllm_eval(
    records: list[dict[str, Any]],
    dataset_dir: Path,
    model_name: str,
    adapter_path: Path | None,
    min_pixels: int,
    max_pixels: int,
    tensor_parallel_size: int,
    max_model_len: int = 12288,
    gpu_memory_utilization: float = 0.90,
    enforce_eager: bool = True,
) -> list[str]:
    if enforce_eager:
        import os

        os.environ.setdefault("VLLM_TORCH_COMPILE_LEVEL", "0")
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    processor = AutoProcessor.from_pretrained(
        model_name, min_pixels=min_pixels, max_pixels=max_pixels, trust_remote_code=True
    )
    llm = LLM(
        model=model_name,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        enforce_eager=enforce_eager,
        enable_lora=adapter_path is not None,
        max_lora_rank=64,
        limit_mm_per_prompt={"image": 1},
        mm_processor_kwargs={"min_pixels": min_pixels, "max_pixels": max_pixels},
        trust_remote_code=True,
    )
    lora_req = LoRARequest("gvqa_adapter", 1, str(adapter_path)) if adapter_path is not None else None

    # Agrupa por task para ajustar max_tokens eficientemente
    outputs = [""] * len(records)
    for task in ("document_kie", "items_kie", "gvqa_qa"):
        idxs = [i for i, r in enumerate(records) if r["task"] == task]
        if not idxs:
            continue
        batch_inputs = []
        for i in idxs:
            rec = records[i]
            with Image.open(dataset_dir / rec["images"][0]) as im:
                pil_img = im.convert("RGB")
            prompt_rec = {"messages": rec["messages"][:-1]}
            messages = format_qwen_messages(prompt_rec, pil_img)
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            batch_inputs.append({"prompt": prompt, "multi_modal_data": {"image": pil_img}})
        params = SamplingParams(temperature=0.0, max_tokens=_max_tokens_for_task(task))
        gens = llm.generate(batch_inputs, sampling_params=params, lora_request=lora_req)
        for i, g in zip(idxs, gens):
            outputs[i] = g.outputs[0].text.strip()
    return outputs


def _format_markdown(report: dict[str, Any]) -> str:
    d = report["document_kie"]
    it = report["items_kie"]
    qa = report["gvqa_qa"]
    return (
        "# Relatório de Avaliação Sintética (Qwen2.5-VL GVQA)\n\n"
        "## 1. Document KIE (Full-Page sem itens)\n"
        f"- Amostras: **{d['samples']}** | Parse OK: **{d['parse_rate'] * 100:.2f}%**\n"
        f"- BBox IoU@0.5 F1: **{d['bbox50']['f1']:.4f}** | IoU@0.75 F1: **{d['bbox75']['f1']:.4f}**\n"
        f"- **Grounded F1 (Texto + IoU≥0.5)**: **{d['grounded']['f1']:.4f}** "
        f"(P={d['grounded']['precision']:.4f}, R={d['grounded']['recall']:.4f})\n\n"
        "## 2. Items KIE (Tabela de Produtos)\n"
        f"- Amostras: **{it['samples']}** | Parse OK: **{it['parse_rate'] * 100:.2f}%**\n"
        f"- **Células Grounded F1**: **{it['cells_grounded']['f1']:.4f}** "
        f"(P={it['cells_grounded']['precision']:.4f}, R={it['cells_grounded']['recall']:.4f})\n"
        f"- Erro médio absoluto na contagem de itens: **{it['mean_item_count_abs_err']:.3f}**\n\n"
        "## 3. GVQA por Pergunta (Positivas + Negativas/Ocluídas)\n"
        f"- Amostras: **{qa['samples']}** | Parse OK: **{qa['parse_rate'] * 100:.2f}%**\n"
        f"- **Acurácia Positivas (Texto + IoU≥0.5)**: **{qa['positive_grounded_acc'] * 100:.2f}%** ({qa['positive_samples']} amostras)\n"
        f"- **Especificidade Negativas (sem alucinação)**: **{qa['negative_specificity'] * 100:.2f}%** "
        f"(alucinação={qa['negative_hallucination_rate'] * 100:.2f}% em {qa['negative_samples']} amostras)\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Avaliação sintética Qwen2.5-VL GVQA")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=12288)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument(
        "--use-cuda-graphs",
        action="store_true",
        help="Liga torch.compile/CUDA graphs no vLLM (requer nvcc + ninja no nó; padrão: eager)",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--min-pixels", type=int, default=DEFAULT_MIN_PIXELS)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    verify_dataset_geometry(args.dataset_dir, factor=QWEN25_FACTOR, min_pixels=args.min_pixels, max_pixels=args.max_pixels)

    jsonl_path = args.dataset_dir / f"{args.split}.jsonl"
    records: list[dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
            if args.limit is not None and len(records) >= args.limit:
                break

    if args.backend == "vllm":
        raw_preds = _run_vllm_eval(
            records, args.dataset_dir, args.model, args.adapter_path,
            args.min_pixels, args.max_pixels, args.tensor_parallel_size,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enforce_eager=not args.use_cuda_graphs,
        )
    else:
        raw_preds = _run_hf_eval(
            records, args.dataset_dir, args.model, args.adapter_path,
            args.min_pixels, args.max_pixels, args.device,
        )

    detailed: list[dict[str, Any]] = []
    for rec, raw in zip(records, raw_preds):
        w, h = int(rec["image_width"]), int(rec["image_height"])
        gt = json.loads(rec["messages"][-1]["content"])
        task = rec["task"]

        if task == "document_kie":
            pred, pmeta = parse_document_kie(raw, w, h)
            metrics = evaluate_field_list(gt, pred)
        elif task == "items_kie":
            pred, pmeta = parse_items_kie(raw, w, h)
            metrics = evaluate_items_kie(gt, pred)
        else:
            pred, pmeta = parse_gvqa_qa(raw, w, h)
            metrics = evaluate_gvqa_qa(gt, pred, meta=rec.get("meta"))

        detailed.append(
            {
                "doc_id": rec["doc_id"],
                "task": task,
                "parse_ok": pmeta["ok"],
                "metrics": metrics,
                "raw_pred": raw,
            }
        )

    report = aggregate_synthetic_report(detailed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out_dir / "eval_report.md").write_text(_format_markdown(report), encoding="utf-8")
    with open(args.out_dir / "eval_predictions.jsonl", "w", encoding="utf-8") as f:
        for row in detailed:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(_format_markdown(report))


if __name__ == "__main__":
    main()
