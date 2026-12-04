#!/usr/bin/env python3
"""Inferência em lote nos PDFs reais do CEAP (NF-e) + pré-anotações para Label Studio.

Executa duas passadas principais por página (``document_kie`` + ``items_kie``) e
uma passada opcional de recuperação (``gvqa_qa``) caso campos críticos estejam
ausentes ou divirjam da validação fiscal/CEAP. Suporta backend ``vllm`` (alta
vazão em 8x H100 ou 2x 3090) e ``hf`` (Transformers), com checkpoint/resume.

Uso:
    uv run python scripts/gvqa/predict_real_ceap.py \
      --model Qwen/Qwen2.5-VL-7B-Instruct \
      --adapter-path /media/ssd2/lucas.ocunha/gvqa_nfe/checkpoints/qwen25vl_7b_h100/final_adapter \
      --csv data/ceap_nfe_selecionadas.csv \
      --limit 200 \
      --out-dir /media/ssd2/lucas.ocunha/gvqa_nfe/preds_ceap_200 \
      --render-overlays 15
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[2] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import pymupdf
from PIL import Image, ImageDraw
from tqdm import tqdm

from dados.config import DATA_DIR, PDF_DIR
from dados.gvqa.label_studio import build_label_studio_xml, prediction_to_ls_task
from dados.gvqa.parsers import parse_document_kie, parse_gvqa_qa, parse_items_kie
from dados.gvqa.prompts import (
    PROMPT_DOCUMENT_KIE,
    PROMPT_ITEMS_KIE,
    SYSTEM_PROMPT,
    make_single_field_question,
)
from dados.gvqa.schema import DEFAULT_MAX_PIXELS, DEFAULT_MIN_PIXELS, QWEN25_FACTOR, smart_resize
from dados.gvqa.validators import score_nfe_prediction

FALLBACK_CRITICAL_FIELDS: tuple[str, ...] = (
    "chave_acesso",
    "emit_cnpj_cpf",
    "total_vnf",
    "data_emissao",
    "ident_numero",
)


def render_pdf_page_resized(
    pdf_path: Path,
    page_index: int,
    dpi: int,
    min_pixels: int,
    max_pixels: int,
) -> tuple[Image.Image, int]:
    """Renderiza página do PDF e aplica o ``smart_resize`` exato do Qwen2.5-VL (fator 28)."""
    doc = pymupdf.open(pdf_path)
    try:
        n_pages = doc.page_count
        if page_index >= n_pages:
            raise IndexError(f"página {page_index} fora do intervalo (total={n_pages})")
        pix = doc[page_index].get_pixmap(dpi=dpi)
        img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
    finally:
        doc.close()

    new_h, new_w = smart_resize(img.height, img.width, QWEN25_FACTOR, min_pixels, max_pixels)
    if (new_w, new_h) != img.size:
        img = img.resize((new_w, new_h), Image.LANCZOS)
    return img, n_pages


def _make_chat_messages(pil_img: Image.Image, prompt_text: str) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_img},
                {"type": "text", "text": prompt_text},
            ],
        },
    ]


class _HfInferenceEngine:
    def __init__(
        self,
        model_name: str,
        adapter_path: Path | None,
        min_pixels: int,
        max_pixels: int,
        device: str,
    ) -> None:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(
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
        self.model = model

    def generate_batch(self, items: list[tuple[Image.Image, str]], max_new_tokens: int) -> list[str]:
        results: list[str] = []
        for pil_img, prompt_text in items:
            messages = _make_chat_messages(pil_img, prompt_text)
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text], images=[pil_img], return_tensors="pt").to(self.model.device)
            with self.torch.inference_mode():
                out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            gen_ids = out[0, inputs["input_ids"].shape[1] :]
            results.append(self.processor.decode(gen_ids, skip_special_tokens=True).strip())
        return results


class _VllmInferenceEngine:
    def __init__(
        self,
        model_name: str,
        adapter_path: Path | None,
        min_pixels: int,
        max_pixels: int,
        tensor_parallel_size: int,
        max_model_len: int = 12288,
        gpu_memory_utilization: float = 0.90,
        enforce_eager: bool = True,
    ) -> None:
        if enforce_eager:
            import os

            os.environ.setdefault("VLLM_TORCH_COMPILE_LEVEL", "0")
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        self.SamplingParams = SamplingParams
        self.processor = AutoProcessor.from_pretrained(
            model_name, min_pixels=min_pixels, max_pixels=max_pixels, trust_remote_code=True
        )
        self.llm = LLM(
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
        self.lora_req = LoRARequest("gvqa_adapter", 1, str(adapter_path)) if adapter_path is not None else None

    def generate_batch(self, items: list[tuple[Image.Image, str]], max_new_tokens: int) -> list[str]:
        if not items:
            return []
        batch_inputs = []
        for pil_img, prompt_text in items:
            messages = _make_chat_messages(pil_img, prompt_text)
            prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            batch_inputs.append({"prompt": prompt, "multi_modal_data": {"image": pil_img}})
        params = self.SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
        gens = self.llm.generate(batch_inputs, sampling_params=params, lora_request=self.lora_req)
        return [g.outputs[0].text.strip() for g in gens]


def _draw_overlay(
    pil_img: Image.Image,
    doc_fields: list[dict[str, Any]],
    item_rows: list[dict[str, Any]],
    dest_path: Path,
) -> None:
    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for f in doc_fields:
        x1, y1, x2, y2 = f["bbox_2d"]
        draw.rectangle([x1, y1, x2, y2], outline=(37, 99, 235), width=2)
        draw.text((x1 + 2, max(0, y1 - 12)), f["label"], fill=(37, 99, 235))
    for row in item_rows:
        if row.get("row_bbox_2d"):
            rx1, ry1, rx2, ry2 = row["row_bbox_2d"]
            draw.rectangle([rx1, ry1, rx2, ry2], outline=(236, 72, 153), width=2)
        for c in row.get("fields", []):
            x1, y1, x2, y2 = c["bbox_2d"]
            draw.rectangle([x1, y1, x2, y2], outline=(5, 150, 105), width=1)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest_path)


def _load_ceap_rows(csv_path: Path, limit: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _load_done_ids(jsonl_path: Path) -> set[str]:
    done: set[str] = set()
    if not jsonl_path.exists():
        return done
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                done.add(f"{rec['doc_id']}_p{rec.get('page', 1)}")
            except Exception:
                continue
    return done


def _write_summary(jsonl_path: Path, out_dir: Path) -> None:
    tiers: Counter = Counter()
    total = mod11_ok = key_len_ok = ceap_cnpj = ceap_val = ceap_dt = ceap_total = 0
    scores: list[float] = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            val = rec.get("validation") or {}
            total += 1
            tiers[val.get("confidence_tier", "low")] += 1
            scores.append(float(val.get("score", 0.0)))
            sefaz = val.get("sefaz_key") or {}
            key_len_ok += int(bool(sefaz.get("len_ok")))
            mod11_ok += int(bool(sefaz.get("mod11_valid")))
            ceap = val.get("ceap_agreement")
            if ceap:
                ceap_total += 1
                ceap_cnpj += int(bool(ceap.get("cnpj_match")))
                ceap_val += int(bool(ceap.get("valor_match")))
                ceap_dt += int(bool(ceap.get("data_match")))

    pct = lambda x, n: round((x / n) * 100.0, 2) if n else 0.0
    summary = {
        "total_pages": total,
        "mean_confidence_score": round(sum(scores) / len(scores), 4) if scores else 0.0,
        "confidence_tiers": dict(tiers),
        "sefaz_key_44_digits_pct": pct(key_len_ok, total),
        "sefaz_key_mod11_valid_pct": pct(mod11_ok, total),
        "ceap_evaluated": ceap_total,
        "ceap_cnpj_acc_pct": pct(ceap_cnpj, ceap_total),
        "ceap_valor_acc_pct": pct(ceap_val, ceap_total),
        "ceap_data_acc_pct": pct(ceap_dt, ceap_total),
    }
    (out_dir / "validation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md = (
        "# Resumo de Predições Reais CEAP (Qwen2.5-VL GVQA)\n\n"
        f"- Total de páginas processadas: **{total}**\n"
        f"- Score médio de confiança: **{summary['mean_confidence_score']:.4f}**\n"
        f"- Distribuição de tiers: `high={tiers['high']}`, `medium={tiers['medium']}`, `low={tiers['low']}`\n"
        f"- Chave de acesso 44 dígitos: **{summary['sefaz_key_44_digits_pct']}%** | "
        f"**Módulo 11 SEFAZ válido: {summary['sefaz_key_mod11_valid_pct']}%**\n"
        f"- Acurácia vs Ground Truth CEAP ({ceap_total} docs): "
        f"CNPJ=**{summary['ceap_cnpj_acc_pct']}%** | "
        f"Valor=**{summary['ceap_valor_acc_pct']}%** | "
        f"Data=**{summary['ceap_data_acc_pct']}%**\n"
    )
    (out_dir / "validation_summary.md").write_text(md, encoding="utf-8")
    print(md)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predição em lote nos PDFs reais do CEAP + Label Studio")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--model-version", type=str, default=None)
    parser.add_argument("--backend", choices=["hf", "vllm"], default="vllm")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=12288)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument(
        "--use-cuda-graphs",
        action="store_true",
        help="Liga torch.compile/CUDA graphs no vLLM (requer nvcc + ninja no nó; padrão: eager)",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--csv", type=Path, default=DATA_DIR / "ceap_nfe_selecionadas.csv")
    parser.add_argument("--pdf-dir", type=Path, default=PDF_DIR)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--min-pixels", type=int, default=DEFAULT_MIN_PIXELS)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--batch-size", type=int, default=16, help="Docs por lote de inferência")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--enable-qa-fallback", action="store_true", help="Dispara GVQA pontual p/ campos críticos faltantes")
    parser.add_argument("--include-item-row", action="store_true", help="Inclui caixa item_row no Label Studio")
    parser.add_argument(
        "--image-url-prefix",
        type=str,
        default="/data/local-files/?d=ceap_nfe_gvqa/images",
        help="Prefixo da URL da imagem no JSON do Label Studio",
    )
    parser.add_argument("--render-overlays", type=int, default=0, help="Salva N overlays PNG para conferência")
    args = parser.parse_args()

    out_dir = args.out_dir
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    raw_jsonl = out_dir / "predictions_raw.jsonl"
    model_version = args.model_version or (args.adapter_path.parent.name if args.adapter_path else Path(args.model).name)

    rows = _load_ceap_rows(args.csv, limit=args.limit)
    done_ids = _load_done_ids(raw_jsonl)
    pending = [r for r in rows if f"{r['doc_id']}_p1" not in done_ids]
    print(f"Total no CSV: {len(rows)} | Já concluídos: {len(done_ids)} | Pendentes: {len(pending)}")

    if pending:
        if args.backend == "vllm":
            engine = _VllmInferenceEngine(
                args.model, args.adapter_path, args.min_pixels, args.max_pixels, args.tensor_parallel_size,
                max_model_len=args.max_model_len,
                gpu_memory_utilization=args.gpu_memory_utilization,
                enforce_eager=not args.use_cuda_graphs,
            )
        else:
            engine = _HfInferenceEngine(
                args.model, args.adapter_path, args.min_pixels, args.max_pixels, args.device
            )

        overlays_left = args.render_overlays
        with open(raw_jsonl, "a", encoding="utf-8") as fout:
            for start in tqdm(range(0, len(pending), args.batch_size), desc="Inferência CEAP"):
                chunk = pending[start : start + args.batch_size]
                rendered: list[tuple[dict[str, Any], Image.Image, str]] = []
                for row in chunk:
                    doc_id = str(row["doc_id"])
                    pdf_path = Path(row.get("caminho_arquivo") or (args.pdf_dir / f"{doc_id}.pdf"))
                    if not pdf_path.exists():
                        pdf_path = args.pdf_dir / f"{doc_id}.pdf"
                    if not pdf_path.exists():
                        continue
                    try:
                        img, _ = render_pdf_page_resized(
                            pdf_path, page_index=0, dpi=args.dpi,
                            min_pixels=args.min_pixels, max_pixels=args.max_pixels,
                        )
                    except Exception:
                        continue
                    img_fname = f"{doc_id}_p1.png"
                    img.save(images_dir / img_fname, format="PNG")
                    rendered.append((row, img, img_fname))

                if not rendered:
                    continue

                # Passada 1: document_kie
                doc_raws = engine.generate_batch([(im, PROMPT_DOCUMENT_KIE) for _, im, _ in rendered], max_new_tokens=2048)
                # Passada 2: items_kie
                items_raws = engine.generate_batch([(im, PROMPT_ITEMS_KIE) for _, im, _ in rendered], max_new_tokens=6144)

                for (row, img, img_fname), doc_raw, items_raw in zip(rendered, doc_raws, items_raws):
                    w, h = img.size
                    doc_fields, doc_meta = parse_document_kie(doc_raw, w, h)
                    item_rows, items_meta = parse_items_kie(items_raw, w, h)

                    # Passada 3 (opcional): GVQA pontual para campos críticos ausentes
                    qa_recovered: list[str] = []
                    if args.enable_qa_fallback:
                        present = {f["label"] for f in doc_fields}
                        missing_crit = [lbl for lbl in FALLBACK_CRITICAL_FIELDS if lbl not in present]
                        if missing_crit:
                            qa_prompts = [(img, make_single_field_question(lbl)) for lbl in missing_crit]
                            qa_raws = engine.generate_batch(qa_prompts, max_new_tokens=256)
                            for lbl, qa_raw in zip(missing_crit, qa_raws):
                                qa_obj, qa_meta = parse_gvqa_qa(qa_raw, w, h)
                                if qa_meta["ok"] and isinstance(qa_obj, dict) and qa_obj.get("found"):
                                    doc_fields.append(
                                        {"label": lbl, "text": qa_obj["text"], "bbox_2d": qa_obj["bbox_2d"]}
                                    )
                                    qa_recovered.append(lbl)

                    validation = score_nfe_prediction(
                        doc_fields=doc_fields,
                        item_rows=item_rows,
                        ceap_row=row,
                        doc_parse_meta=doc_meta,
                        items_parse_meta=items_meta,
                    )

                    record = {
                        "doc_id": str(row["doc_id"]),
                        "page": 1,
                        "image_file": img_fname,
                        "image_width": w,
                        "image_height": h,
                        "model_version": model_version,
                        "doc_fields": doc_fields,
                        "item_rows": item_rows,
                        "qa_recovered": qa_recovered,
                        "parse_meta": {"document_kie": doc_meta, "items_kie": items_meta},
                        "validation": validation,
                        "ceap": row,
                    }
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fout.flush()

                    if overlays_left > 0:
                        _draw_overlay(
                            img,
                            doc_fields,
                            item_rows,
                            out_dir / "overlays" / f"{validation['confidence_tier']}_{row['doc_id']}_p1.png",
                        )
                        overlays_left -= 1

    # Gera XML + tarefas pré-anotadas do Label Studio + resumo de validação
    (out_dir / "label_studio_config.xml").write_text(
        build_label_studio_xml(include_item_row=args.include_item_row),
        encoding="utf-8",
    )

    ls_tasks: list[dict[str, Any]] = []
    prefix = args.image_url_prefix.rstrip("/")
    with open(raw_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            ls_tasks.append(
                prediction_to_ls_task(
                    doc_id=rec["doc_id"],
                    page=rec.get("page", 1),
                    image_url=f"{prefix}/{rec['image_file']}",
                    img_w=int(rec["image_width"]),
                    img_h=int(rec["image_height"]),
                    doc_fields=rec["doc_fields"],
                    item_rows=rec["item_rows"],
                    validation=rec["validation"],
                    model_version=rec.get("model_version", model_version),
                    ceap_row=rec.get("ceap"),
                    include_item_row=args.include_item_row,
                )
            )

    # Ordena por menor score primeiro (revisão ativa) ou salva por tier
    ls_tasks.sort(key=lambda t: t["predictions"][0]["score"])
    (out_dir / "label_studio_tasks.json").write_text(json.dumps(ls_tasks, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_summary(raw_jsonl, out_dir)
    print(f"Label Studio pronto em {out_dir / 'label_studio_tasks.json'} ({len(ls_tasks)} tarefas).")


if __name__ == "__main__":
    main()
