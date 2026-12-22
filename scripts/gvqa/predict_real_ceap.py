#!/usr/bin/env python3
"""Inferência em lote nos PDFs reais do CEAP (NF-e) + pré-anotações para Label Studio.

Suporta leitura local (`--pdf-dir`) OU download automático pelo `link_documento`
do CSV (`data/ceap_nfe_selecionadas.csv`, ~62.8k NF-es) com prefetch paralelo,
retries, sharding (Slurm `--array`) e checkpoint/resume por `doc_id`.

Executa duas passadas por página (`document_kie` + `items_kie`) e uma passada
opcional de recuperação (`gvqa_qa`) para campos críticos ausentes.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# O torch toca na CUDA neste processo antes do vLLM subir o EngineCore; com fork o filho quebra
# ("Cannot re-initialize CUDA in forked subprocess"). Precisa ser definido antes de importar torch/vLLM.
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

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


def _patch_transformers_v5_for_vllm() -> None:
    """Shims para rodar o vLLM 0.10 (feito para transformers 4.x) com transformers 5.

    Cobre o que o caminho Qwen2.5-VL do vLLM lê e o v5 removeu/moveu (auditado; ver preflight_vllm.py):
    tokenizer.all_special_tokens_extended, image_processor.min_pixels/max_pixels e os campos do LM
    no config do topo. Fica no nível do módulo para valer também nos subprocessos (spawn) do vLLM.
    """
    try:
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
    except Exception:
        return
    if "all_special_tokens_extended" not in dir(PreTrainedTokenizerBase):
        PreTrainedTokenizerBase.all_special_tokens_extended = property(lambda self: list(self.all_special_tokens))

    # transformers 5: Qwen2VLImageProcessor(Fast) não expõe mais `min_pixels`/`max_pixels`
    # (ficam em size["shortest_edge"]/size["longest_edge"]), mas o vLLM 0.10 ainda os lê.
    import importlib

    def _pixels_prop(attr: str, size_key: str) -> property:
        def _get(self: Any) -> Any:
            if f"_shim_{attr}" in self.__dict__:
                return self.__dict__[f"_shim_{attr}"]
            size = getattr(self, "size", None)
            for key in (size_key, attr):
                try:
                    value = size[key]
                except Exception:
                    value = getattr(size, key, None)
                if value is not None:
                    return value
            return None

        def _set(self: Any, value: Any) -> None:
            self.__dict__[f"_shim_{attr}"] = value

        return property(_get, _set)

    for modname in (
        "transformers.models.qwen2_vl.image_processing_qwen2_vl",
        "transformers.models.qwen2_vl.image_processing_qwen2_vl_fast",
        "transformers.models.qwen2_vl.image_processing_pil_qwen2_vl",
    ):
        try:
            mod = importlib.import_module(modname)
        except Exception:
            continue
        for cls in list(vars(mod).values()):
            name = getattr(cls, "__name__", "")
            if isinstance(cls, type) and name.startswith("Qwen2VLImageProcessor") and not name.endswith("Kwargs"):
                for attr, size_key in (("min_pixels", "shortest_edge"), ("max_pixels", "longest_edge")):
                    if attr not in dir(cls):
                        setattr(cls, attr, _pixels_prop(attr, size_key))

    # transformers 5: Qwen2_5_VLConfig (topo) não expõe mais os campos do LM (hidden_size, vocab_size,
    # num_hidden_layers, rope_scaling, ...), só o text_config. O vLLM 0.10 monta o Qwen2ForCausalLM com o
    # config do topo: sem isto quebra em `hidden_size` e, pior, getattr(config, "rope_scaling", None) vira
    # None em silêncio e desliga o M-RoPE. __getattr__ só roda quando a busca normal falha.
    def _delegate_to_text_config(self: Any, name: str) -> Any:
        if name.startswith("__") or name in ("text_config", "vision_config"):
            raise AttributeError(name)
        text_cfg = object.__getattribute__(self, "__dict__").get("text_config")
        if text_cfg is not None and not isinstance(text_cfg, dict):
            try:
                return getattr(text_cfg, name)
            except AttributeError:
                pass
            if name == "rope_theta":
                rope = getattr(text_cfg, "rope_parameters", None) or {}
                if "rope_theta" in rope:
                    return rope["rope_theta"]
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    for modname, clsname in (
        ("transformers.models.qwen2_5_vl.configuration_qwen2_5_vl", "Qwen2_5_VLConfig"),
        ("transformers.models.qwen2_vl.configuration_qwen2_vl", "Qwen2VLConfig"),
    ):
        try:
            cls = getattr(importlib.import_module(modname), clsname)
        except Exception:
            continue
        if "__getattr__" not in vars(cls):
            cls.__getattr__ = _delegate_to_text_config

    # transformers >= 5.2x: ProcessorMixin.validate_inputs recusa texto com <|image_pad|>/<|video_pad|>
    # sem a imagem/vídeo correspondente. O vLLM 0.10 (com cache multimodal) tokeniza todo prompt assim
    # (_apply_hf_processor_text_only) e espera os placeholders intactos, como no v4. Só a validação
    # ignora os placeholders das modalidades ausentes; a tokenização segue com o texto original.
    try:
        from transformers.processing_utils import ProcessorMixin
    except Exception:
        ProcessorMixin = None  # type: ignore[assignment]
    orig_validate = getattr(ProcessorMixin, "validate_inputs", None)
    if orig_validate is not None and not getattr(orig_validate, "_vllm_shim", False):

        def validate_inputs(self: Any, images: Any = None, text: Any = None, videos: Any = None,
                            audio: Any = None, **kwargs: Any) -> Any:
            if text is not None:
                absent = [
                    tok for tok, data in (
                        (getattr(self, "image_token", None), images),
                        (getattr(self, "video_token", None), videos),
                        (getattr(self, "audio_token", None), audio),
                    ) if isinstance(tok, str) and tok and data is None
                ]
                samples = [text] if isinstance(text, str) else text
                if absent and isinstance(samples, list) and all(isinstance(s, str) for s in samples):
                    for tok in absent:
                        samples = [s.replace(tok, "") for s in samples]
                    text = samples[0] if isinstance(text, str) else samples
            return orig_validate(self, images=images, text=text, videos=videos, audio=audio, **kwargs)

        validate_inputs._vllm_shim = True  # type: ignore[attr-defined]
        ProcessorMixin.validate_inputs = validate_inputs


_patch_transformers_v5_for_vllm()

FALLBACK_CRITICAL_FIELDS: tuple[str, ...] = (
    "chave_acesso",
    "emit_cnpj_cpf",
    "total_vnf",
    "data_emissao",
    "ident_numero",
)

_HTTP_HEADERS = {"User-Agent": "Mozilla/5.0"}


def _resize_for_qwen(img: Image.Image, min_pixels: int, max_pixels: int) -> Image.Image:
    new_h, new_w = smart_resize(img.height, img.width, QWEN25_FACTOR, min_pixels, max_pixels)
    if (new_w, new_h) != img.size:
        return img.resize((new_w, new_h), Image.LANCZOS)
    return img


def render_pdf_bytes_resized(
    raw_bytes: bytes,
    url_hint: str,
    page_index: int,
    dpi: int,
    min_pixels: int,
    max_pixels: int,
) -> tuple[Image.Image, int]:
    """Renderiza página de bytes PDF (ou imagem direta) com `smart_resize` do Qwen2.5-VL."""
    if raw_bytes[:4] == b"%PDF" or url_hint.lower().endswith(".pdf"):
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
        try:
            n_pages = doc.page_count
            if page_index >= n_pages:
                raise IndexError(f"página {page_index} fora do intervalo (total={n_pages})")
            pix = doc[page_index].get_pixmap(dpi=dpi)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        finally:
            doc.close()
        return _resize_for_qwen(img, min_pixels, max_pixels), n_pages

    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    return _resize_for_qwen(img, min_pixels, max_pixels), 1


def download_bytes_with_retries(url: str, timeout: int = 30, retries: int = 3) -> bytes:
    """Baixa PDF/imagem de `link_documento` com retries e backoff exponencial."""
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=_HTTP_HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (2**attempt))
    raise RuntimeError(f"Falha ao baixar {url} após {retries} tentativas: {last_err}")


def fetch_and_render_row(
    row: dict[str, Any],
    pdf_dir: Path,
    dpi: int,
    min_pixels: int,
    max_pixels: int,
    prefer_url: bool = False,
    timeout: int = 30,
) -> tuple[dict[str, Any], Image.Image | None, str | None]:
    """Carrega a página 1 do documento (disco local se existir, senão via `link_documento`)."""
    doc_id = str(row["doc_id"])
    url = str(row.get("link_documento") or "").strip()

    if not prefer_url:
        candidates = []
        if row.get("caminho_arquivo"):
            candidates.append(Path(row["caminho_arquivo"]))
        candidates.append(pdf_dir / f"{doc_id}.pdf")
        for path in candidates:
            if path.exists():
                try:
                    raw = path.read_bytes()
                    img, _ = render_pdf_bytes_resized(raw, str(path), 0, dpi, min_pixels, max_pixels)
                    return row, img, None
                except Exception as exc:
                    return row, None, f"local_render_error:{exc}"

    if not url:
        return row, None, "missing_local_file_and_url"

    try:
        raw = download_bytes_with_retries(url, timeout=timeout, retries=3)
        img, _ = render_pdf_bytes_resized(raw, url, 0, dpi, min_pixels, max_pixels)
        return row, img, None
    except Exception as exc:
        return row, None, f"download_or_render_error:{exc}"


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
            attn_implementation="sdpa",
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
            os.environ.setdefault("VLLM_TORCH_COMPILE_LEVEL", "0")
        print(f"[vllm] VLLM_WORKER_MULTIPROC_METHOD={os.environ.get('VLLM_WORKER_MULTIPROC_METHOD')}", flush=True)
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
            limit_mm_per_prompt={"image": 1, "video": 0},  # sem vídeo: o transformers 5 recusa o <|video_pad|> sem vídeo que o vLLM 0.10 manda no profiling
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


def _load_ceap_rows(
    csv_path: Path,
    limit: int | None,
    shard_id: int = 0,
    num_shards: int = 1,
    classes: set[str] | None = None,
    origens: set[str] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Lê o CSV, filtra por classe/origem e só então divide em shards (todo shard vê só o filtrado).

    Retorna (linhas do shard, total filtrado em todos os shards).
    """
    rows: list[dict[str, Any]] = []
    kept = 0
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if classes and (row.get("classe") or "").strip().lower() not in classes:
                continue
            if origens and (row.get("origem_selecao") or "").strip() not in origens:
                continue
            idx = kept
            kept += 1
            if num_shards > 1 and (idx % num_shards) != shard_id:
                continue
            if limit is None or len(rows) < limit:
                rows.append(row)
    return rows, kept


class _LoteWriter:
    """Grava predições em arquivos de lote (predictions_00000.jsonl, ...) com `lote_size` registros cada.

    Cada execução começa num lote novo (nunca reabre um lote antigo); cada linha vai para o disco na hora.
    """

    def __init__(self, shard_dir: Path, lote_size: int) -> None:
        self.shard_dir = shard_dir
        self.lote_size = max(1, lote_size)
        shard_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(shard_dir.glob("predictions_*.jsonl"))
        self.next_idx = (int(existing[-1].stem.split("_")[-1]) + 1) if existing else 0
        self.fh: Any = None
        self.count = 0

    def write(self, line: str) -> None:
        if self.fh is None or self.count >= self.lote_size:
            self.close()
            path = self.shard_dir / f"predictions_{self.next_idx:05d}.jsonl"
            self.next_idx += 1
            self.fh = open(path, "a", encoding="utf-8")
            self.count = 0
            print(f"[lote] gravando em {path}", flush=True)
        self.fh.write(line)
        self.fh.flush()
        self.count += 1

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()
            self.fh = None


def _prediction_files(out_dir: Path, shard_dir: Path | None = None) -> list[Path]:
    """Arquivos de predição de um shard (ou de todos, se shard_dir=None), incluindo o formato antigo."""
    if shard_dir is not None:
        files = sorted(shard_dir.glob("predictions_*.jsonl"))
    else:
        files = sorted((out_dir / "lotes").glob("shard_*/predictions_*.jsonl"))
    return files


def _load_done_ids(jsonl_paths: list[Path]) -> set[str]:
    done: set[str] = set()
    for jsonl_path in jsonl_paths:
        if jsonl_path.exists():
            done |= _load_done_ids_one(jsonl_path)
    return done


def _load_done_ids_one(jsonl_path: Path) -> set[str]:
    done: set[str] = set()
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


def _image_rel_for_doc(doc_id: str, image_format: str) -> str:
    bucket = f"{int(doc_id) // 10000:04d}" if doc_id.isdigit() else "misc"
    return f"{bucket}/{doc_id}_p1.{image_format}"


def _save_resized_image(img: Image.Image, dest_path: Path, image_format: str, jpg_quality: int = 92) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if image_format == "jpg":
        img.convert("RGB").save(dest_path, format="JPEG", quality=jpg_quality)
    else:
        img.save(dest_path, format="PNG")


def _iter_records(jsonl_paths: list[Path]) -> Any:
    for jsonl_path in jsonl_paths:
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue  # linha truncada por job morto no meio da escrita


def _write_summary(jsonl_paths: list[Path], out_dir: Path, suffix: str = "") -> None:
    tiers: Counter = Counter()
    origens: Counter = Counter()
    total = mod11_ok = key_len_ok = ceap_cnpj = ceap_val = ceap_dt = ceap_total = 0
    scores: list[float] = []

    for rec in _iter_records(jsonl_paths):
        origens[(rec.get("ceap") or {}).get("origem_selecao", "?")] += 1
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
        "origem_selecao": dict(origens),
        "files": len(jsonl_paths),
    }
    (out_dir / f"validation_summary{suffix}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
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
    md += f"- Origem da seleção: `{dict(origens)}`\n- Arquivos de lote lidos: {len(jsonl_paths)}\n"
    (out_dir / f"validation_summary{suffix}.md").write_text(md, encoding="utf-8")
    print(md)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predição em lote nos PDFs reais do CEAP (disco ou link) + Label Studio")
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
    parser.add_argument("--prefer-url", action="store_true", help="Baixa sempre pelo link_documento (ignora disco local)")
    parser.add_argument("--download-workers", type=int, default=8, help="Threads paralelas p/ download dos PDFs por lote")
    parser.add_argument("--http-timeout", type=int, default=30)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--min-pixels", type=int, default=DEFAULT_MIN_PIXELS)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--image-format", choices=["jpg", "png"], default="jpg")
    parser.add_argument("--no-save-images", action="store_true", help="Não grava as imagens renderizadas em disco")
    parser.add_argument("--batch-size", type=int, default=24, help="Docs por lote de inferência")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shard-id", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    parser.add_argument("--num-shards", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", "1")))
    parser.add_argument("--enable-qa-fallback", action="store_true", help="Dispara GVQA pontual p/ campos críticos faltantes")
    parser.add_argument("--include-item-row", action="store_true", help="Inclui caixa item_row no Label Studio")
    parser.add_argument(
        "--image-url-prefix",
        type=str,
        default="/data/local-files/?d=ceap_nfe_gvqa/images",
        help="Prefixo da URL da imagem no JSON do Label Studio",
    )
    parser.add_argument("--render-overlays", type=int, default=0, help="Salva N overlays PNG para conferência")
    parser.add_argument("--skip-label-studio-export", action="store_true", help="Pula geração final do label_studio_tasks.json")
    parser.add_argument("--classes", type=str, default="nfe",
                        help="Classes do CSV (coluna `classe`) a processar, separadas por vírgula; vazio = todas")
    parser.add_argument("--origens", type=str, default="",
                        help="Filtra `origem_selecao` (ex.: arcface_sim_95,base_historica); vazio = todas")
    parser.add_argument("--lote-size", type=int, default=1000, help="Registros por arquivo de lote")
    parser.add_argument("--summarize-all", action="store_true",
                        help="Não infere: consolida o resumo de todos os shards/lotes em out-dir")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    if not args.no_save_images:
        images_dir.mkdir(parents=True, exist_ok=True)

    if args.summarize_all:
        files = _prediction_files(out_dir)
        print(f"[resumo] {len(files)} arquivos de lote em {out_dir / 'lotes'}")
        _write_summary(files, out_dir)
        return

    shard_dir = out_dir / "lotes" / f"shard_{args.shard_id:03d}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    failed_jsonl = shard_dir / "failed_downloads.jsonl"
    model_version = args.model_version or (
        args.adapter_path.parent.name if args.adapter_path else Path(args.model).name
    )

    classes = {c.strip().lower() for c in args.classes.split(",") if c.strip()} or None
    origens = {o.strip() for o in args.origens.split(",") if o.strip()} or None
    rows, total_filtrado = _load_ceap_rows(
        args.csv, limit=args.limit, shard_id=args.shard_id, num_shards=args.num_shards,
        classes=classes, origens=origens,
    )
    done_ids = _load_done_ids(_prediction_files(out_dir, shard_dir))
    pending = [r for r in rows if f"{r['doc_id']}_p1" not in done_ids]
    print(
        f"Filtro classes={sorted(classes) if classes else 'todas'} origens={sorted(origens) if origens else 'todas'} "
        f"-> {total_filtrado} docs no total\n"
        f"Shard {args.shard_id + 1}/{args.num_shards} | Docs do shard: {len(rows)} | "
        f"Já concluídos: {len(done_ids)} | Pendentes: {len(pending)} | Lotes de {args.lote_size} em {shard_dir}"
    )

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
        fout = _LoteWriter(shard_dir, args.lote_size)
        with (
            open(failed_jsonl, "a", encoding="utf-8") as ffail,
            ThreadPoolExecutor(max_workers=max(1, args.download_workers)) as dl_pool,
        ):
            for start in tqdm(range(0, len(pending), args.batch_size), desc=f"Inferência CEAP ({args.shard_id + 1}/{args.num_shards})"):
                chunk = pending[start : start + args.batch_size]
                futs = [
                    dl_pool.submit(
                        fetch_and_render_row,
                        row,
                        args.pdf_dir,
                        args.dpi,
                        args.min_pixels,
                        args.max_pixels,
                        args.prefer_url,
                        args.http_timeout,
                    )
                    for row in chunk
                ]
                rendered: list[tuple[dict[str, Any], Image.Image, str]] = []
                for fut in futs:
                    row, img, err = fut.result()
                    if img is None:
                        ffail.write(
                            json.dumps(
                                {
                                    "doc_id": str(row.get("doc_id")),
                                    "link_documento": row.get("link_documento"),
                                    "error": err,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        ffail.flush()
                        continue
                    img_rel = _image_rel_for_doc(str(row["doc_id"]), args.image_format)
                    if not args.no_save_images:
                        _save_resized_image(img, images_dir / img_rel, args.image_format)
                    rendered.append((row, img, img_rel))

                if not rendered:
                    continue

                # Passada 1: document_kie (cabeçalho, partes, totais, chave)
                doc_raws = engine.generate_batch([(im, PROMPT_DOCUMENT_KIE) for _, im, _ in rendered], max_new_tokens=2048)
                # Passada 2: items_kie (tabela de produtos)
                items_raws = engine.generate_batch([(im, PROMPT_ITEMS_KIE) for _, im, _ in rendered], max_new_tokens=6144)

                for (row, img, img_rel), doc_raw, items_raw in zip(rendered, doc_raws, items_raws):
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
                        "link_documento": row.get("link_documento"),
                        "page": 1,
                        "image_file": img_rel,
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

                    if overlays_left > 0:
                        _draw_overlay(
                            img,
                            doc_fields,
                            item_rows,
                            out_dir / "overlays" / f"{validation['confidence_tier']}_{row['doc_id']}_p1.png",
                        )
                        overlays_left -= 1
        fout.close()

    shard_files = _prediction_files(out_dir, shard_dir)
    if shard_files:
        _write_summary(shard_files, shard_dir)

    if not args.skip_label_studio_export and shard_files:
        (out_dir / "label_studio_config.xml").write_text(
            build_label_studio_xml(include_item_row=args.include_item_row),
            encoding="utf-8",
        )
        ls_tasks: list[dict[str, Any]] = []
        prefix = args.image_url_prefix.rstrip("/")
        for rec in _iter_records(shard_files):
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
        ls_tasks.sort(key=lambda t: t["predictions"][0]["score"])
        ls_path = shard_dir / "label_studio_tasks.json"
        ls_path.write_text(json.dumps(ls_tasks, ensure_ascii=False), encoding="utf-8")
        print(f"Label Studio pronto em {ls_path} ({len(ls_tasks)} tarefas).")


if __name__ == "__main__":
    main()
