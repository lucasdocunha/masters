"""Validação fiscal, autoconsistência e pontuação de confiança para NF-e reais do CEAP.

Permite ranquear predições por ``confidence_tier`` (``high`` / ``medium`` / ``low``)
antes da importação no Label Studio e medir acurácia contra o ground truth oficial
da Câmara dos Deputados (``ceap_nfe_selecionadas.csv``).
"""

from __future__ import annotations

import re
from typing import Any

from dados.extraction.evaluate_extraction import (
    clean_digits,
    clean_doc_number,
    compute_text_similarity,
    parse_date_to_iso,
)


def parse_br_number(val: Any) -> float | None:
    """Converte strings monetárias BR/EN (``'1.234,56'``, ``'R$ 100,00'``, ``'4774.03'``) em float."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if not s:
        return None
    s = re.sub(r"[^\d,.\-]", "", s)
    if not s or s in ("-", ".", ","):
        return None
    if "," in s and "." in s:
        # Decide pelo último separador qual é decimal
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        parts = s.split(",")
        if len(parts) == 2 and len(parts[1]) <= 4:
            s = s.replace(",", ".")
        else:
            s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def validate_sefaz_access_key(key_raw: Any) -> dict[str, Any]:
    """Valida chave de acesso NF-e de 44 dígitos pelo algoritmo Módulo 11 da SEFAZ."""
    digits = clean_digits(key_raw)
    if len(digits) != 44:
        return {
            "digits": digits,
            "len_ok": False,
            "mod11_valid": False,
            "cnpj_embedded": None,
            "serie_embedded": None,
            "numero_embedded": None,
        }

    # Pesos 2..9 da direita para a esquerda nos 43 primeiros dígitos
    total = 0
    weight = 2
    for ch in reversed(digits[:43]):
        total += int(ch) * weight
        weight = 2 if weight == 9 else weight + 1
    rem = total % 11
    expected_dv = 0 if rem in (0, 1) else 11 - rem
    actual_dv = int(digits[43])

    return {
        "digits": digits,
        "len_ok": True,
        "mod11_valid": actual_dv == expected_dv,
        "cnpj_embedded": digits[6:20],
        "serie_embedded": clean_doc_number(digits[22:25]),
        "numero_embedded": clean_doc_number(digits[25:34]),
    }


def _first_field_text(doc_fields: list[dict[str, Any]], label: str) -> str | None:
    for f in doc_fields:
        if f.get("label") == label and f.get("text"):
            return str(f["text"]).strip()
    return None


def score_nfe_prediction(
    doc_fields: list[dict[str, Any]],
    item_rows: list[dict[str, Any]],
    ceap_row: dict[str, Any] | None = None,
    doc_parse_meta: dict[str, Any] | None = None,
    items_parse_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Calcula validações fiscais, cruzamento CEAP e score de confiança ``0.0..1.0``.

    O score combina sinais independentes ponderados apenas sobre os sinais
    disponíveis no documento (ex.: se ``ceap_row`` não for passado, avalia
    apenas sinais intrínsecos da NF-e).
    """
    warnings: list[str] = []
    checks: list[tuple[float, float]] = []  # (peso, valor 0..1)

    # 1) Saúde do parse JSON
    doc_ok = bool((doc_parse_meta or {}).get("ok", True))
    items_ok = bool((items_parse_meta or {}).get("ok", True))
    items_trunc = bool((items_parse_meta or {}).get("truncated_recovered", False))
    if not doc_ok:
        warnings.append("falha_parse_document_kie")
    if not items_ok:
        warnings.append("falha_parse_items_kie")
    if items_trunc:
        warnings.append("items_kie_truncado_recuperado")
    checks.append((0.10, 1.0 if (doc_ok and items_ok and not items_trunc) else (0.5 if doc_ok else 0.0)))

    # 2) Cobertura mínima de campos críticos
    core_labels = ("emit_cnpj_cpf", "ident_numero", "data_emissao", "total_vnf", "chave_acesso")
    present_core = sum(1 for lbl in core_labels if _first_field_text(doc_fields, lbl))
    core_ratio = present_core / len(core_labels)
    if present_core < len(core_labels):
        missing = [lbl for lbl in core_labels if not _first_field_text(doc_fields, lbl)]
        warnings.append(f"campos_criticos_ausentes:{','.join(missing)}")
    checks.append((0.15, core_ratio))

    # 3) Validação SEFAZ Módulo 11 + autoconsistência chave <-> campos extraídos
    key_raw = _first_field_text(doc_fields, "chave_acesso")
    sefaz = validate_sefaz_access_key(key_raw)
    emit_cnpj = clean_digits(_first_field_text(doc_fields, "emit_cnpj_cpf"))
    ident_num = clean_doc_number(_first_field_text(doc_fields, "ident_numero"))
    ident_ser = clean_doc_number(_first_field_text(doc_fields, "ident_serie"))

    key_matches_cnpj = bool(sefaz["len_ok"] and emit_cnpj and sefaz["cnpj_embedded"] == emit_cnpj)
    key_matches_num = bool(sefaz["len_ok"] and ident_num and sefaz["numero_embedded"] == ident_num)
    key_matches_ser = bool(sefaz["len_ok"] and ident_ser and sefaz["serie_embedded"] == ident_ser)

    sefaz["matches_emit_cnpj"] = key_matches_cnpj
    sefaz["matches_numero"] = key_matches_num
    sefaz["matches_serie"] = key_matches_ser

    if key_raw:
        if not sefaz["mod11_valid"]:
            warnings.append("chave_acesso_invalida_mod11")
        if sefaz["len_ok"] and emit_cnpj and not key_matches_cnpj:
            warnings.append("divergencia_chave_vs_cnpj_emitente")
        if sefaz["len_ok"] and ident_num and not key_matches_num:
            warnings.append("divergencia_chave_vs_numero_nota")

    sefaz_score = 0.0
    if sefaz["mod11_valid"]:
        sefaz_score += 0.6
        sefaz_score += 0.25 if key_matches_cnpj else 0.0
        sefaz_score += 0.15 if key_matches_num else 0.0
    elif sefaz["len_ok"]:
        sefaz_score = 0.2
    checks.append((0.25, sefaz_score))

    # 4) Consistência soma de itens vs total_vProd / total_vnf
    item_totals: list[float] = []
    for row in item_rows:
        for f in row.get("fields", []):
            if f.get("label") == "vtotal":
                v = parse_br_number(f.get("text"))
                if v is not None:
                    item_totals.append(v)
    sum_items = round(sum(item_totals), 2) if item_totals else None
    ref_vprod = parse_br_number(_first_field_text(doc_fields, "total_vProd"))
    ref_vnf = parse_br_number(_first_field_text(doc_fields, "total_vnf"))
    ref_total = ref_vprod if ref_vprod is not None else ref_vnf

    items_consistency: dict[str, Any] = {
        "n_items": len(item_rows),
        "n_items_with_vtotal": len(item_totals),
        "sum_vtotal": sum_items,
        "ref_total": ref_total,
        "rel_diff": None,
        "consistent": None,
    }
    if sum_items is not None and ref_total is not None and ref_total > 0:
        rel_diff = abs(sum_items - ref_total) / ref_total
        abs_diff = abs(sum_items - ref_total)
        is_consistent = rel_diff <= 0.02 or abs_diff <= 0.50
        items_consistency["rel_diff"] = round(rel_diff, 4)
        items_consistency["consistent"] = is_consistent
        if not is_consistent:
            warnings.append(f"soma_itens_diverge_total:{sum_items:.2f}_vs_{ref_total:.2f}")
        checks.append((0.15, 1.0 if is_consistent else 0.2))

    # 5) Cruzamento com o ground truth oficial do CEAP (se fornecido)
    ceap_check: dict[str, Any] | None = None
    if ceap_row:
        exp_cnpj = clean_digits(ceap_row.get("cnpj_cpf") or ceap_row.get("cnpjCPF"))
        cnpj_match = bool(exp_cnpj and emit_cnpj and (exp_cnpj == emit_cnpj or exp_cnpj in emit_cnpj or emit_cnpj in exp_cnpj))

        exp_val_doc = parse_br_number(ceap_row.get("valor_documento") or ceap_row.get("valorDocumento"))
        exp_val_liq = parse_br_number(ceap_row.get("valor_liquido") or ceap_row.get("valorLiquido"))
        valor_match = False
        if ref_vnf is not None:
            diffs = [abs(ref_vnf - v) for v in (exp_val_doc, exp_val_liq) if v is not None]
            if diffs:
                valor_match = min(diffs) <= 0.10

        exp_date = parse_date_to_iso(ceap_row.get("data_emissao") or ceap_row.get("dataEmissao"))
        pred_date = parse_date_to_iso(_first_field_text(doc_fields, "data_emissao"))
        date_match = bool(exp_date and pred_date and exp_date == pred_date)

        exp_forn = str(ceap_row.get("fornecedor") or "")
        pred_forn = _first_field_text(doc_fields, "emit_xNome") or ""
        forn_sim = compute_text_similarity(exp_forn, pred_forn) if (exp_forn and pred_forn) else 0.0
        forn_match = forn_sim >= 0.45

        ceap_matches = [cnpj_match, valor_match, date_match, forn_match]
        ceap_ratio = sum(1 for m in ceap_matches if m) / len(ceap_matches)

        if not cnpj_match and exp_cnpj:
            warnings.append("ceap_divergencia_cnpj")
        if not valor_match and (exp_val_doc is not None or exp_val_liq is not None):
            warnings.append("ceap_divergencia_valor")
        if not date_match and exp_date:
            warnings.append("ceap_divergencia_data")

        ceap_check = {
            "cnpj_match": cnpj_match,
            "valor_match": valor_match,
            "data_match": date_match,
            "fornecedor_match": forn_match,
            "fornecedor_similarity": round(forn_sim, 3),
            "match_rate": round(ceap_ratio, 3),
        }
        checks.append((0.35, ceap_ratio))

    total_w = sum(w for w, _ in checks) or 1.0
    score = round(sum(w * v for w, v in checks) / total_w, 4)
    if score >= 0.80:
        tier = "high"
    elif score >= 0.50:
        tier = "medium"
    else:
        tier = "low"

    return {
        "score": score,
        "confidence_tier": tier,
        "warnings": warnings,
        "sefaz_key": sefaz,
        "items_consistency": items_consistency,
        "ceap_agreement": ceap_check,
    }
