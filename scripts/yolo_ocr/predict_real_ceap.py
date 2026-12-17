#!/usr/bin/env python3
"""Inferência em lote nos PDFs reais do CEAP (NF-e) com YOLO26 + Ultralytics ``solutions.OCR`` (PP-OCRv6).

Espelha ``scripts/gvqa/predict_real_ceap.py`` (Qwen2.5-VL):
- Lê ``data/ceap_nfe_selecionadas.csv`` (disco local ou download paralelo via ``link_documento``);
- Suporta sharding (Slurm ``--array``) e checkpoint/resume por ``doc_id``;
- Roda o detector YOLO26 treinado nos dados sintéticos dentro de ``ultralytics.solutions.OCR``
  (PP-OCRv6 em ONNX Runtime ou TensorRT, com correção automática de rotação);
- Valida contra SEFAZ Módulo 11 + ground truth oficial do CEAP (``score_nfe_prediction``);
- Grava ``predictions_raw.jsonl``, ``validation_summary.{json,md}``, overlays PNG e
  pré-anotações prontas para o Label Studio (mesmo formato do pipeline Qwen).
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

_SRC_DIR = str(Path(__file__).resolve().parents[2] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np
import pymupdf
from PIL import Image, ImageDraw
from tqdm import tqdm

from dados.config import DATA_DIR, PDF_DIR
from dados.gvqa.label_studio import build_label_studio_xml, prediction_to_ls_task
from dados.gvqa.validators import score_nfe_prediction
from dados.yolo_ocr import ocr_result_to_nfe_fields

_HTTP_HEADERS = {"User-Agent": "Mozilla/5.0"}


def render_pdf_bytes(raw_bytes: bytes, url_hint: str, page_index: int, dpi: int) -> tuple[Image.Image, int]:
    """Renderiza página de bytes PDF (ou imagem direta) em RGB na resolução nativa do DPI."""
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
        return img, n_pages
    return Image.open(io.BytesIO(raw_bytes)).convert("RGB"), 1


def download_bytes_with_retries(url: str, timeout: int = 30, retries: int = 3) -> bytes:
    """Baixa PDF/imagem de ``link_documento`` com retries e backoff exponencial."""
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
    prefer_url: bool = False,
    timeout: int = 30,
) -> tuple[dict[str, Any], Image.Image | None, str | None]:
    """Carrega a página 1 do documento (disco local se existir, senão via ``link_documento``)."""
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
                    img, _ = render_pdf_bytes(path.read_bytes(), str(path), 0, dpi)
                    return row, img, None
                except Exception as exc:
                    return row, None, f"local_render_error:{exc}"

    if not url:
        return row, None, "missing_local_file_and_url"

    try:
        raw = download_bytes_with_retries(url, timeout=timeout, retries=3)
        img, _ = render_pdf_bytes(raw, url, 0, dpi)
        return row, img, None
    except Exception as exc:
        return row, None, f"download_or_render_error:{exc}"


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
        tag = f"{f['label']}: {f['text'][:32]}"
        draw.text((x1 + 2, max(0, y1 - 12)), tag, fill=(37, 99, 235))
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
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            if num_shards > 1 and (idx % num_shards) != shard_id:
                continue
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


def _image_rel_for_doc(doc_id: str, image_format: str) -> str:
    bucket = f"{int(doc_id) // 10000:04d}" if doc_id.isdigit() else "misc"
    return f"{bucket}/{doc_id}_p1.{image_format}"


def _save_image(img: Image.Image, dest_path: Path, image_format: str, jpg_quality: int = 92) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if image_format == "jpg":
        img.convert("RGB").save(dest_path, format="JPEG", quality=jpg_quality)
    else:
        img.save(dest_path, format="PNG")


def _write_summary(jsonl_path: Path, out_dir: Path, suffix: str = "") -> None:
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
    (out_dir / f"validation_summary{suffix}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = (
        "# Resumo de Predições Reais CEAP (YOLO26 + Ultralytics OCR / PP-OCRv6)\n\n"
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
    (out_dir / f"validation_summary{suffix}.md").write_text(md, encoding="utf-8")
    print(md)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predição em lote nos PDFs reais do CEAP com YOLO26 + solutions.OCR (PP-OCRv6)"
    )
    parser.add_argument("--weights", type=Path, required=True, help="Caminho para weights/best.pt do YOLO26 treinado")
    parser.add_argument("--model-version", type=str, default=None)
    parser.add_argument("--imgsz", type=int, default=1280, help="Tamanho usado no treino do YOLO26 (padrão: 1280)")
    parser.add_argument("--conf", type=float, default=0.25, help="Threshold de confiança do detector YOLO26")
    parser.add_argument("--iou", type=float, default=0.45, help="Threshold IoU para NMS do detector")
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument(
        "--recognizer",
        type=str,
        default="paddleocr",
        help="Backend de reconhecimento do solutions.OCR: 'paddleocr' (PP-OCRv6 ONNX) ou 'tensorrt'",
    )
    parser.add_argument("--device", type=str, default="0", help="GPU (ex.: '0') ou 'cpu'")
    parser.add_argument("--csv", type=Path, default=DATA_DIR / "ceap_nfe_selecionadas.csv")
    parser.add_argument("--pdf-dir", type=Path, default=PDF_DIR)
    parser.add_argument("--prefer-url", action="store_true", help="Baixa sempre pelo link_documento")
    parser.add_argument("--download-workers", type=int, default=8)
    parser.add_argument("--http-timeout", type=int, default=30)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--image-format", choices=["jpg", "png"], default="jpg")
    parser.add_argument("--no-save-images", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32, help="Docs baixados/renderizados por lote")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shard-id", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    parser.add_argument("--num-shards", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", "1")))
    parser.add_argument("--include-item-row", action="store_true")
    parser.add_argument(
        "--image-url-prefix",
        type=str,
        default="/data/local-files/?d=ceap_nfe_yolo26/images",
    )
    parser.add_argument("--render-overlays", type=int, default=0)
    parser.add_argument("--skip-label-studio-export", action="store_true")
    args = parser.parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(f"Pesos YOLO26 não encontrados: {args.weights}")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    if not args.no_save_images:
        images_dir.mkdir(parents=True, exist_ok=True)

    shard_suffix = f"_shard_{args.shard_id}" if args.num_shards > 1 else ""
    raw_jsonl = out_dir / f"predictions_raw{shard_suffix}.jsonl"
    failed_jsonl = out_dir / f"failed_downloads{shard_suffix}.jsonl"
    model_version = args.model_version or f"yolo26_ocr_{args.weights.parent.parent.name}"

    rows = _load_ceap_rows(args.csv, limit=args.limit, shard_id=args.shard_id, num_shards=args.num_shards)
    done_ids = _load_done_ids(raw_jsonl)
    pending = [r for r in rows if f"{r['doc_id']}_p1" not in done_ids]
    print(
        f"Shard {args.shard_id + 1}/{args.num_shards} | CSV: {len(rows)} | "
        f"Já concluídos: {len(done_ids)} | Pendentes: {len(pending)}"
    )

    if pending:
        from ultralytics import solutions

        device_arg: str | int = int(args.device) if args.device.isdigit() else args.device
        ocr = solutions.OCR(
            model=str(args.weights),
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            max_det=args.max_det,
            device=device_arg,
            recognizer=args.recognizer,
            show=False,
            verbose=False,
        )

        overlays_left = args.render_overlays
        with (
            open(raw_jsonl, "a", encoding="utf-8") as fout,
            open(failed_jsonl, "a", encoding="utf-8") as ffail,
            ThreadPoolExecutor(max_workers=max(1, args.download_workers)) as dl_pool,
        ):
            for start in tqdm(
                range(0, len(pending), args.batch_size),
                desc=f"YOLO26+OCR CEAP ({args.shard_id + 1}/{args.num_shards})",
            ):
                chunk = pending[start : start + args.batch_size]
                futs = [
                    dl_pool.submit(
                        fetch_and_render_row,
                        row,
                        args.pdf_dir,
                        args.dpi,
                        args.prefer_url,
                        args.http_timeout,
                    )
                    for row in chunk
                ]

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
                        _save_image(img, images_dir / img_rel, args.image_format)

                    w, h = img.size
                    im_bgr = np.ascontiguousarray(np.asarray(img)[:, :, ::-1])
                    try:
                        res = ocr(im_bgr)
                        doc_fields, item_rows = ocr_result_to_nfe_fields(
                            texts=res.texts,
                            clss=ocr.clss,
                            names=ocr.names,
                            img_w=w,
                            img_h=h,
                        )
                    except Exception as exc:
                        ffail.write(
                            json.dumps(
                                {
                                    "doc_id": str(row.get("doc_id")),
                                    "link_documento": row.get("link_documento"),
                                    "error": f"ocr_inference_error:{exc}",
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        ffail.flush()
                        continue

                    validation = score_nfe_prediction(
                        doc_fields=doc_fields,
                        item_rows=item_rows,
                        ceap_row=row,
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

    if raw_jsonl.exists():
        _write_summary(raw_jsonl, out_dir, suffix=shard_suffix)

    if not args.skip_label_studio_export and raw_jsonl.exists():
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
        ls_tasks.sort(key=lambda t: t["predictions"][0]["score"])
        ls_path = out_dir / f"label_studio_tasks{shard_suffix}.json"
        ls_path.write_text(json.dumps(ls_tasks, ensure_ascii=False), encoding="utf-8")
        print(f"Label Studio pronto em {ls_path} ({len(ls_tasks)} tarefas).")


if __name__ == "__main__":
    main()
