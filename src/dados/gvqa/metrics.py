"""Métricas de avaliação sintética (IoU, Grounded F1, Items Table F1 e Negative QA)."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from typing import Any


def compute_iou(box_a: list[int | float], box_b: list[int | float]) -> float:
    """Intersection-over-Union entre duas caixas ``[x1, y1, x2, y2]``."""
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def normalize_eval_text(text: Any) -> str:
    """Normaliza texto para comparação de conteúdo (NFKC, sem acentos, espaços colapsados)."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
    s = re.sub(r"\s+", " ", s).strip().casefold()
    return s


def _texts_match(gt_text: Any, pred_text: Any) -> bool:
    a = normalize_eval_text(gt_text)
    b = normalize_eval_text(pred_text)
    if a == b and a != "":
        return True
    # Comparação sem pontuação para datas/CNPJs/chaves com espaçamento ligeiramente distinto
    a_alnum = re.sub(r"[^\w]", "", a)
    b_alnum = re.sub(r"[^\w]", "", b)
    return bool(a_alnum and a_alnum == b_alnum)


def _match_boxes(
    gt_boxes: list[list[int | float]],
    pred_boxes: list[list[int | float]],
) -> list[tuple[int, int, float]]:
    """Pareamento 1-para-1 maximizando IoU (Hungarian via SciPy com fallback guloso)."""
    if not gt_boxes or not pred_boxes:
        return []
    n_gt, n_pr = len(gt_boxes), len(pred_boxes)
    ious = [[compute_iou(gt_boxes[i], pred_boxes[j]) for j in range(n_pr)] for i in range(n_gt)]

    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        cost = -np.asarray(ious, dtype=float)
        row_ind, col_ind = linear_sum_assignment(cost)
        return [(int(r), int(c), float(ious[r][c])) for r, c in zip(row_ind, col_ind)]
    except Exception:
        # Fallback determinístico guloso por maior IoU
        pairs = sorted(
            ((ious[i][j], i, j) for i in range(n_gt) for j in range(n_pr)),
            reverse=True,
        )
        used_g, used_p, out = set(), set(), []
        for score, i, j in pairs:
            if i in used_g or j in used_p:
                continue
            used_g.add(i)
            used_p.add(j)
            out.append((i, j, score))
        return out


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def evaluate_field_list(
    gt_items: list[dict[str, Any]],
    pred_items: list[dict[str, Any]],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Avalia uma lista ``[{label, text, bbox_2d}]`` com IoU@0.5, IoU@0.75 e Grounded F1."""
    gt_by_lbl: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pr_by_lbl: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in gt_items:
        gt_by_lbl[g["label"]].append(g)
    for p in pred_items:
        pr_by_lbl[p["label"]].append(p)

    all_labels = sorted(set(gt_by_lbl) | set(pr_by_lbl))
    tp_bbox50 = tp_bbox75 = tp_grounded = tp_text_only = 0
    total_gt = len(gt_items)
    total_pred = len(pred_items)
    matched_ious: list[float] = []
    per_label: dict[str, dict[str, int]] = {}

    for lbl in all_labels:
        gs = gt_by_lbl.get(lbl, [])
        ps = pr_by_lbl.get(lbl, [])
        matches = _match_boxes([g["bbox_2d"] for g in gs], [p["bbox_2d"] for p in ps])
        lbl_tp_g = 0
        for gi, pi, iou in matches:
            matched_ious.append(iou)
            txt_ok = _texts_match(gs[gi]["text"], ps[pi]["text"])
            if txt_ok:
                tp_text_only += 1
            if iou >= iou_threshold:
                tp_bbox50 += 1
                if txt_ok:
                    tp_grounded += 1
                    lbl_tp_g += 1
            if iou >= 0.75:
                tp_bbox75 += 1
        per_label[lbl] = {"gt": len(gs), "pred": len(ps), "tp_grounded": lbl_tp_g}

    return {
        "n_gt": total_gt,
        "n_pred": total_pred,
        "tp_bbox50": tp_bbox50,
        "tp_bbox75": tp_bbox75,
        "tp_grounded": tp_grounded,
        "tp_text_only": tp_text_only,
        "mean_iou": round(sum(matched_ious) / len(matched_ious), 4) if matched_ious else 0.0,
        "bbox50": _prf(tp_bbox50, total_pred - tp_bbox50, total_gt - tp_bbox50),
        "bbox75": _prf(tp_bbox75, total_pred - tp_bbox75, total_gt - tp_bbox75),
        "grounded": _prf(tp_grounded, total_pred - tp_grounded, total_gt - tp_grounded),
        "per_label": per_label,
    }


def evaluate_items_kie(
    gt_rows: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Avalia tabela de itens (detecção de linhas ``row_bbox_2d`` + células + contagem)."""
    # 1) Pareamento de linhas por row_bbox_2d
    gt_row_boxes = [r["row_bbox_2d"] for r in gt_rows if r.get("row_bbox_2d")]
    pr_row_boxes = [r["row_bbox_2d"] for r in pred_rows if r.get("row_bbox_2d")]
    row_matches = _match_boxes(gt_row_boxes, pr_row_boxes)
    tp_rows = sum(1 for _, _, iou in row_matches if iou >= iou_threshold)
    row_prf = _prf(tp_rows, len(pr_row_boxes) - tp_rows, len(gt_row_boxes) - tp_rows)

    # 2) Avaliação agregada das células (achatadas por subcampo)
    gt_cells = [f for r in gt_rows for f in r.get("fields", [])]
    pr_cells = [f for r in pred_rows for f in r.get("fields", [])]
    cell_eval = evaluate_field_list(gt_cells, pr_cells, iou_threshold=iou_threshold)

    return {
        "gt_n_items": len(gt_rows),
        "pred_n_items": len(pred_rows),
        "item_count_abs_err": abs(len(gt_rows) - len(pred_rows)),
        "exact_empty_match": (len(gt_rows) == 0 and len(pred_rows) == 0),
        "row_detection": row_prf,
        "cells": cell_eval,
    }


def evaluate_gvqa_qa(
    gt_obj: Any,
    pred_obj: Any,
    meta: dict[str, Any] | None = None,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Avalia uma amostra ``gvqa_qa`` (positiva, multi-campo, item ou negativa/ocluída)."""
    qa_type = (meta or {}).get("qa_type", "unknown")

    if isinstance(gt_obj, list):
        # Multi-campo
        pr_list = pred_obj if isinstance(pred_obj, list) else []
        pr_by_lbl = {x.get("label"): x for x in pr_list if isinstance(x, dict)}
        hits = 0
        for g in gt_obj:
            p = pr_by_lbl.get(g.get("label"))
            if not p:
                continue
            if g.get("found") is False:
                hits += 1 if p.get("found") is False else 0
            elif p.get("found") and p.get("bbox_2d") and g.get("bbox_2d"):
                if _texts_match(g["text"], p["text"]) and compute_iou(g["bbox_2d"], p["bbox_2d"]) >= iou_threshold:
                    hits += 1
        acc = hits / len(gt_obj) if gt_obj else 1.0
        return {"qa_type": qa_type, "is_negative": False, "grounded_correct": acc == 1.0, "partial_acc": round(acc, 4)}

    if isinstance(gt_obj, dict) and "fields" in gt_obj:
        # Pergunta sobre item específico
        if not isinstance(pred_obj, dict) or not pred_obj.get("found"):
            return {"qa_type": qa_type, "is_negative": False, "grounded_correct": False, "f1": 0.0}
        ev = evaluate_field_list(gt_obj.get("fields", []), pred_obj.get("fields", []), iou_threshold=iou_threshold)
        f1 = ev["grounded"]["f1"]
        return {"qa_type": qa_type, "is_negative": False, "grounded_correct": f1 >= 0.8, "f1": f1}

    # Campo único (positivo ou negativo/ocluído)
    gt_found = bool(isinstance(gt_obj, dict) and gt_obj.get("found"))
    pr_found = bool(isinstance(pred_obj, dict) and pred_obj.get("found"))

    if not gt_found:
        # Negativa: acerto = modelo respondeu found=False (zero alucinação!)
        correct = not pr_found
        return {
            "qa_type": qa_type,
            "is_negative": True,
            "grounded_correct": correct,
            "hallucinated": pr_found,
        }

    if not pr_found or not pred_obj.get("bbox_2d") or not gt_obj.get("bbox_2d"):
        return {"qa_type": qa_type, "is_negative": False, "grounded_correct": False, "text_ok": False, "iou": 0.0}

    iou = compute_iou(gt_obj["bbox_2d"], pred_obj["bbox_2d"])
    txt_ok = _texts_match(gt_obj.get("text"), pred_obj.get("text"))
    return {
        "qa_type": qa_type,
        "is_negative": False,
        "text_ok": txt_ok,
        "iou": round(iou, 4),
        "grounded_correct": bool(txt_ok and iou >= iou_threshold),
    }


def aggregate_synthetic_report(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Agrega resultados por tarefa (``document_kie``, ``items_kie``, ``gvqa_qa``) em relatório consolidado."""
    doc_gt = doc_pr = doc_tp_g = doc_tp_50 = doc_tp_75 = 0
    doc_parse_ok = doc_total = 0

    item_cell_gt = item_cell_pr = item_cell_tp_g = 0
    item_count_errs: list[int] = []
    item_parse_ok = item_total = 0

    qa_pos_ok = qa_pos_tot = 0
    qa_neg_ok = qa_neg_tot = 0
    qa_parse_ok = qa_total = 0

    for r in results:
        task = r["task"]
        ok = bool(r.get("parse_ok", False))
        m = r.get("metrics") or {}
        if task == "document_kie":
            doc_total += 1
            doc_parse_ok += int(ok)
            doc_gt += m.get("n_gt", 0)
            doc_pr += m.get("n_pred", 0)
            doc_tp_g += m.get("tp_grounded", 0)
            doc_tp_50 += m.get("tp_bbox50", 0)
            doc_tp_75 += m.get("tp_bbox75", 0)
        elif task == "items_kie":
            item_total += 1
            item_parse_ok += int(ok)
            cells = m.get("cells") or {}
            item_cell_gt += cells.get("n_gt", 0)
            item_cell_pr += cells.get("n_pred", 0)
            item_cell_tp_g += cells.get("tp_grounded", 0)
            if "item_count_abs_err" in m:
                item_count_errs.append(m["item_count_abs_err"])
        elif task == "gvqa_qa":
            qa_total += 1
            qa_parse_ok += int(ok)
            if m.get("is_negative"):
                qa_neg_tot += 1
                qa_neg_ok += int(bool(m.get("grounded_correct")))
            else:
                qa_pos_tot += 1
                qa_pos_ok += int(bool(m.get("grounded_correct")))

    return {
        "document_kie": {
            "samples": doc_total,
            "parse_rate": round(doc_parse_ok / doc_total, 4) if doc_total else 0.0,
            "bbox50": _prf(doc_tp_50, doc_pr - doc_tp_50, doc_gt - doc_tp_50),
            "bbox75": _prf(doc_tp_75, doc_pr - doc_tp_75, doc_gt - doc_tp_75),
            "grounded": _prf(doc_tp_g, doc_pr - doc_tp_g, doc_gt - doc_tp_g),
        },
        "items_kie": {
            "samples": item_total,
            "parse_rate": round(item_parse_ok / item_total, 4) if item_total else 0.0,
            "cells_grounded": _prf(item_cell_tp_g, item_cell_pr - item_cell_tp_g, item_cell_gt - item_cell_tp_g),
            "mean_item_count_abs_err": round(sum(item_count_errs) / len(item_count_errs), 4) if item_count_errs else 0.0,
        },
        "gvqa_qa": {
            "samples": qa_total,
            "parse_rate": round(qa_parse_ok / qa_total, 4) if qa_total else 0.0,
            "positive_samples": qa_pos_tot,
            "positive_grounded_acc": round(qa_pos_ok / qa_pos_tot, 4) if qa_pos_tot else 0.0,
            "negative_samples": qa_neg_tot,
            "negative_specificity": round(qa_neg_ok / qa_neg_tot, 4) if qa_neg_tot else 0.0,
            "negative_hallucination_rate": round(1.0 - (qa_neg_ok / qa_neg_tot), 4) if qa_neg_tot else 0.0,
        },
    }
