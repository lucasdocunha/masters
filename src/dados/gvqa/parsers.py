"""Parsers tolerantes de saída JSON e conversores geométricos para Qwen2.5-VL GVQA."""

from __future__ import annotations

import json
import re
from typing import Any

from dados.gvqa.schema import ITEM_SUBFIELD_ORDER, canonical_doc_label

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _strip_fences(raw: str) -> str:
    text = (raw or "").strip()
    m = _CODE_FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    return text


def _recover_truncated_json_array(text: str) -> tuple[list[Any] | None, bool]:
    """Tenta recuperar um array JSON truncado (comum em notas com 30+ itens).

    Encontra o último objeto completo de nível 1 dentro de ``[...]`` e fecha o array.
    """
    start = text.find("[")
    if start == -1:
        return None, False
    s = text[start:]
    depth = 0
    in_str = False
    escape = False
    last_complete_end = -1

    for idx, ch in enumerate(s):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
            if depth == 1 and ch == "}":
                last_complete_end = idx
            elif depth == 0 and ch == "]":
                try:
                    val = json.loads(s[: idx + 1])
                    if isinstance(val, list):
                        return val, False
                except json.JSONDecodeError:
                    break

    if last_complete_end != -1:
        candidate = s[: last_complete_end + 1] + "]"
        try:
            val = json.loads(candidate)
            if isinstance(val, list):
                return val, True
        except json.JSONDecodeError:
            pass
    return None, False


def extract_json_payload(raw_text: str) -> tuple[Any, dict[str, Any]]:
    """Extrai objeto ou lista JSON da resposta textual do VLM com recuperação de truncamento."""
    meta: dict[str, Any] = {"ok": False, "truncated_recovered": False, "error": None}
    cleaned = _strip_fences(raw_text)
    if not cleaned:
        meta["error"] = "empty_response"
        return None, meta

    # 1) Parse direto
    try:
        data = json.loads(cleaned)
        meta["ok"] = True
        return data, meta
    except json.JSONDecodeError:
        pass

    # 2) Isolar primeiro bloco [...] ou {...}
    first_arr = cleaned.find("[")
    first_obj = cleaned.find("{")
    prefer_array = first_arr != -1 and (first_obj == -1 or first_arr < first_obj)

    if prefer_array:
        last_arr = cleaned.rfind("]")
        if last_arr > first_arr:
            try:
                data = json.loads(cleaned[first_arr : last_arr + 1])
                meta["ok"] = True
                return data, meta
            except json.JSONDecodeError:
                pass
        recovered, was_trunc = _recover_truncated_json_array(cleaned)
        if recovered is not None:
            meta["ok"] = True
            meta["truncated_recovered"] = was_trunc
            return recovered, meta
    elif first_obj != -1:
        last_obj = cleaned.rfind("}")
        if last_obj > first_obj:
            try:
                data = json.loads(cleaned[first_obj : last_obj + 1])
                meta["ok"] = True
                return data, meta
            except json.JSONDecodeError:
                pass

    meta["error"] = "json_decode_error"
    return None, meta


def sanitize_bbox(
    bbox: Any,
    img_w: int,
    img_h: int,
    min_side: float = 2.0,
) -> list[int] | None:
    """Valida e ajusta ``bbox_2d = [x1, y1, x2, y2]`` para pixels dentro de ``[0..img_w, 0..img_h]``."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None

    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1

    x1 = max(0.0, min(float(img_w), x1))
    x2 = max(0.0, min(float(img_w), x2))
    y1 = max(0.0, min(float(img_h), y1))
    y2 = max(0.0, min(float(img_h), y2))

    if (x2 - x1) < min_side or (y2 - y1) < min_side:
        return None
    return [round(x1), round(y1), round(x2), round(y2)]


def parse_document_kie(
    raw_text: str,
    img_w: int,
    img_h: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Faz parse da saída de ``document_kie`` em lista saneada ``[{label, text, bbox_2d}]``."""
    payload, meta = extract_json_payload(raw_text)
    if not meta["ok"] or not isinstance(payload, list):
        meta["ok"] = False
        meta["error"] = meta["error"] or "expected_list"
        return [], meta

    items: list[dict[str, Any]] = []
    dropped = 0
    seen: set[tuple[str, tuple[int, ...]]] = set()
    for entry in payload:
        if not isinstance(entry, dict):
            dropped += 1
            continue
        label = str(entry.get("label") or "").strip()
        text = str(entry.get("text") or "").strip()
        box = sanitize_bbox(entry.get("bbox_2d"), img_w, img_h)
        if not label or not text or box is None:
            dropped += 1
            continue
        label = canonical_doc_label(label)
        key = (label, tuple(box))
        if key in seen:
            continue
        seen.add(key)
        items.append({"label": label, "text": text, "bbox_2d": box})

    meta["dropped_entries"] = dropped
    return items, meta


def parse_items_kie(
    raw_text: str,
    img_w: int,
    img_h: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Faz parse da saída de ``items_kie`` em lista saneada ``[{item, row_bbox_2d, fields}]``."""
    payload, meta = extract_json_payload(raw_text)
    if not meta["ok"] or not isinstance(payload, list):
        meta["ok"] = False
        meta["error"] = meta["error"] or "expected_list"
        return [], meta

    rows: list[dict[str, Any]] = []
    dropped_cells = 0
    for seq_idx, raw_row in enumerate(payload, start=1):
        if not isinstance(raw_row, dict):
            continue
        try:
            item_num = int(raw_row.get("item", seq_idx))
        except (TypeError, ValueError):
            item_num = seq_idx

        raw_fields = raw_row.get("fields")
        if not isinstance(raw_fields, list):
            continue

        clean_fields: list[dict[str, Any]] = []
        seen: set[tuple[str, tuple[int, ...]]] = set()
        for f in raw_fields:
            if not isinstance(f, dict):
                dropped_cells += 1
                continue
            label = str(f.get("label") or "").strip()
            text = str(f.get("text") or "").strip()
            box = sanitize_bbox(f.get("bbox_2d"), img_w, img_h)
            if not label or not text or box is None:
                dropped_cells += 1
                continue
            # Remove eventual prefixo item_k_ se o modelo emitir no formato plano
            m = re.match(r"^item_\d+_(.+)$", label)
            if m:
                label = m.group(1)
            key = (label, tuple(box))
            if key in seen:
                continue
            seen.add(key)
            clean_fields.append({"label": label, "text": text, "bbox_2d": box})

        if not clean_fields:
            continue

        clean_fields.sort(key=lambda c: (ITEM_SUBFIELD_ORDER.get(c["label"], 99), c["bbox_2d"][0]))
        row_box = sanitize_bbox(raw_row.get("row_bbox_2d"), img_w, img_h)
        if row_box is None:
            row_box = [
                min(c["bbox_2d"][0] for c in clean_fields),
                min(c["bbox_2d"][1] for c in clean_fields),
                max(c["bbox_2d"][2] for c in clean_fields),
                max(c["bbox_2d"][3] for c in clean_fields),
            ]
        rows.append({"item": item_num, "row_bbox_2d": row_box, "fields": clean_fields})

    meta["dropped_cells"] = dropped_cells
    return rows, meta


def parse_gvqa_qa(
    raw_text: str,
    img_w: int,
    img_h: int,
) -> tuple[Any, dict[str, Any]]:
    """Faz parse da saída de ``gvqa_qa`` (dict único, item ou lista multi-campo)."""
    payload, meta = extract_json_payload(raw_text)
    if not meta["ok"] or not isinstance(payload, (dict, list)):
        meta["ok"] = False
        meta["error"] = meta["error"] or "expected_dict_or_list"
        return None, meta

    def _clean_single(obj: dict[str, Any]) -> dict[str, Any]:
        found = bool(obj.get("found", False))
        if "fields" in obj and isinstance(obj["fields"], list):
            clean_fields = []
            for f in obj["fields"]:
                if not isinstance(f, dict):
                    continue
                lbl = str(f.get("label") or "").strip()
                txt = str(f.get("text") or "").strip()
                box = sanitize_bbox(f.get("bbox_2d"), img_w, img_h)
                if lbl and txt and box is not None:
                    clean_fields.append({"label": lbl, "text": txt, "bbox_2d": box})
            row_box = sanitize_bbox(obj.get("row_bbox_2d"), img_w, img_h)
            if row_box is None and clean_fields:
                row_box = [
                    min(c["bbox_2d"][0] for c in clean_fields),
                    min(c["bbox_2d"][1] for c in clean_fields),
                    max(c["bbox_2d"][2] for c in clean_fields),
                    max(c["bbox_2d"][3] for c in clean_fields),
                ]
            return {
                "found": found and bool(clean_fields),
                "item": obj.get("item"),
                "row_bbox_2d": row_box,
                "fields": clean_fields,
            }

        lbl = str(obj.get("label") or "").strip()
        txt = obj.get("text")
        txt_clean = str(txt).strip() if txt is not None else None
        box = sanitize_bbox(obj.get("bbox_2d"), img_w, img_h) if found else None
        if found and (not txt_clean or box is None):
            found = False
            txt_clean = None
            box = None
        return {"found": found, "label": lbl, "text": txt_clean, "bbox_2d": box}

    if isinstance(payload, list):
        return [_clean_single(x) for x in payload if isinstance(x, dict)], meta
    return _clean_single(payload), meta


# --- Conversores geométricos (pixels absolutos <-> Label Studio 0..100%) ----------

def abs_px_to_pct(bbox_2d: list[int | float], img_w: int, img_h: int) -> dict[str, float]:
    """Converte ``[x1, y1, x2, y2]`` em pixels absolutos para ``{x, y, width, height}`` em ``0..100%``."""
    x1, y1, x2, y2 = (float(v) for v in bbox_2d)
    x_pct = max(0.0, min(100.0, (x1 / img_w) * 100.0))
    y_pct = max(0.0, min(100.0, (y1 / img_h) * 100.0))
    w_pct = max(0.0, min(100.0 - x_pct, ((x2 - x1) / img_w) * 100.0))
    h_pct = max(0.0, min(100.0 - y_pct, ((y2 - y1) / img_h) * 100.0))
    return {
        "x": round(x_pct, 4),
        "y": round(y_pct, 4),
        "width": round(w_pct, 4),
        "height": round(h_pct, 4),
    }


def pct_to_abs_px(
    x: float,
    y: float,
    width: float,
    height: float,
    img_w: int,
    img_h: int,
) -> list[int]:
    """Converte coordenadas percentuais ``0..100%`` do Label Studio para ``[x1, y1, x2, y2]`` em pixels."""
    x1 = max(0.0, min(float(img_w), (x / 100.0) * img_w))
    y1 = max(0.0, min(float(img_h), (y / 100.0) * img_h))
    x2 = max(0.0, min(float(img_w), ((x + width) / 100.0) * img_w))
    y2 = max(0.0, min(float(img_h), ((y + height) / 100.0) * img_h))
    return [round(x1), round(y1), round(x2), round(y2)]
