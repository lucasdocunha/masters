"""Integração bidirecional com o Label Studio para pré-anotação GVQA/KIE de NF-e.

1. Gera a configuração XML (``RectangleLabels`` + ``TextArea`` ``perRegion="true"``);
2. Converte predições do Qwen2.5-VL (``document_kie`` + ``items_kie``) em JSON de
   tasks pré-anotadas (coordenadas em ``0..100%``, ``score`` de confiança fiscal);
3. Converte anotações revisadas exportadas do Label Studio de volta para o formato
   JSONL multi-tarefa do Qwen2.5-VL (para Stage-2 fine-tuning sintético + real).
"""

from __future__ import annotations

import uuid
from typing import Any

from dados.gvqa.dataset_builder import GvqaDatasetConfig, generate_page_records
from dados.gvqa.parsers import abs_px_to_pct, pct_to_abs_px
from dados.gvqa.schema import DOC_FIELD_GROUPS, ITEM_SUBFIELD_ORDER, ITEM_SUBFIELDS

# Paleta por grupo semântico para facilitar leitura visual no Label Studio
_GROUP_COLORS: dict[str, str] = {
    "identificacao": "#2563EB",   # azul
    "emitente": "#059669",        # verde esmeralda
    "destinatario": "#7C3AED",    # roxo
    "totais": "#DC2626",          # vermelho
    "transporte": "#D97706",      # âmbar
    "cobranca": "#0891B2",        # ciano
    "retirada_entrega": "#4B5563",# cinza escuro
    "item": "#DB2777",            # rosa (células da tabela de produtos)
    "item_row": "#EC4899",        # rosa claro (envelope da linha)
}

ITEM_LABEL_PREFIX = "item_"


def build_label_studio_xml(include_item_row: bool = False) -> str:
    """Gera o template XML completo do Label Studio para anotação de NF-e com bbox + texto."""
    label_lines: list[str] = []
    for group_name, fields in DOC_FIELD_GROUPS.items():
        color = _GROUP_COLORS.get(group_name, "#64748B")
        for field in fields:
            label_lines.append(f'    <Label value="{field}" background="{color}"/>')
    # Duplicata canônica (pode aparecer várias vezes)
    label_lines.append(f'    <Label value="dup_numero_venc_valor" background="{_GROUP_COLORS["cobranca"]}"/>')
    # Subcampos de itens
    for sub in ITEM_SUBFIELDS:
        label_lines.append(f'    <Label value="{ITEM_LABEL_PREFIX}{sub}" background="{_GROUP_COLORS["item"]}"/>')
    if include_item_row:
        label_lines.append(f'    <Label value="item_row" background="{_GROUP_COLORS["item_row"]}"/>')

    labels_block = "\n".join(label_lines)
    return f"""<View>
  <Header value="CEAP NF-e · GVQA / KIE (Pré-anotação Qwen2.5-VL)" size="5"/>
  <View style="display: flex; flex-wrap: wrap; gap: 14px; margin-bottom: 10px; background: #f8fafc; padding: 10px; border-radius: 8px; font-size: 13px; border: 1px solid #e2e8f0;">
    <Text name="doc_meta" value="Doc: $doc_id (p.$page) | Ano: $ano | Confiança: $confidence_tier ($confidence_score)"/>
    <Text name="ceap_meta" value="CEAP -> Fornecedor: $ceap_fornecedor | CNPJ: $ceap_cnpj | Valor: R$ $ceap_valor | Data: $ceap_data"/>
    <Text name="warn_meta" value="Alertas: $validation_warnings"/>
  </View>

  <Image name="image" value="$image" zoom="true" zoomControl="true" rotateControl="true" maxWidth="1100px"/>

  <RectangleLabels name="label" toName="image" strokeWidth="2" opacity="0.22">
{labels_block}
  </RectangleLabels>

  <Header value="Transcrição da região selecionada:" size="6" style="margin-top: 8px;"/>
  <TextArea name="transcription" toName="image" editable="true" perRegion="true" required="true" maxSubmissions="1" rows="2" placeholder="Texto exatamente como impresso na caixa"/>
</View>
"""


def _make_region_pair(
    label: str,
    text: str,
    bbox_2d: list[int],
    img_w: int,
    img_h: int,
    region_id: str | None = None,
) -> list[dict[str, Any]]:
    """Cria o par ``(rectanglelabels, textarea)`` compartilhando o mesmo ``id`` no Label Studio."""
    rid = region_id or uuid.uuid4().hex[:10]
    pct = abs_px_to_pct(bbox_2d, img_w, img_h)
    base = {
        "id": rid,
        "original_width": img_w,
        "original_height": img_h,
        "image_rotation": 0,
        "to_name": "image",
    }
    rect = {
        **base,
        "from_name": "label",
        "type": "rectanglelabels",
        "value": {**pct, "rotation": 0, "rectanglelabels": [label]},
    }
    txt = {
        **base,
        "from_name": "transcription",
        "type": "textarea",
        "value": {**pct, "rotation": 0, "text": [text]},
    }
    return [rect, txt]


def prediction_to_ls_task(
    *,
    doc_id: str | int,
    page: int,
    image_url: str,
    img_w: int,
    img_h: int,
    doc_fields: list[dict[str, Any]],
    item_rows: list[dict[str, Any]],
    validation: dict[str, Any],
    model_version: str,
    ceap_row: dict[str, Any] | None = None,
    include_item_row: bool = False,
) -> dict[str, Any]:
    """Monta uma tarefa JSON pronta para importação no Label Studio com pré-anotações."""
    results: list[dict[str, Any]] = []

    for idx, field in enumerate(doc_fields):
        results.extend(
            _make_region_pair(
                label=field["label"],
                text=field["text"],
                bbox_2d=field["bbox_2d"],
                img_w=img_w,
                img_h=img_h,
                region_id=f"d{idx:03d}_{uuid.uuid4().hex[:6]}",
            )
        )

    for row in item_rows:
        item_num = row.get("item", 0)
        if include_item_row and row.get("row_bbox_2d"):
            results.extend(
                _make_region_pair(
                    label="item_row",
                    text=f"item_{item_num}",
                    bbox_2d=row["row_bbox_2d"],
                    img_w=img_w,
                    img_h=img_h,
                    region_id=f"r{item_num:03d}_{uuid.uuid4().hex[:6]}",
                )
            )
        for c_idx, cell in enumerate(row.get("fields", [])):
            results.extend(
                _make_region_pair(
                    label=f"{ITEM_LABEL_PREFIX}{cell['label']}",
                    text=cell["text"],
                    bbox_2d=cell["bbox_2d"],
                    img_w=img_w,
                    img_h=img_h,
                    region_id=f"i{item_num:03d}c{c_idx:02d}_{uuid.uuid4().hex[:4]}",
                )
            )

    ceap = ceap_row or {}
    warnings = validation.get("warnings") or []
    score = float(validation.get("score", 0.0))
    tier = str(validation.get("confidence_tier", "low"))

    return {
        "data": {
            "image": image_url,
            "doc_id": str(doc_id),
            "page": page,
            "ano": str(ceap.get("ano", "")),
            "ceap_fornecedor": str(ceap.get("fornecedor", "")),
            "ceap_cnpj": str(ceap.get("cnpj_cpf", ceap.get("cnpjCPF", ""))),
            "ceap_valor": str(ceap.get("valor_documento", ceap.get("valorDocumento", ""))),
            "ceap_data": str(ceap.get("data_emissao", ceap.get("dataEmissao", "")))[:10],
            "confidence_tier": tier,
            "confidence_score": f"{score:.2f}",
            "validation_warnings": ", ".join(warnings) if warnings else "nenhum",
            "image_width": img_w,
            "image_height": img_h,
        },
        "predictions": [
            {
                "model_version": model_version,
                "score": score,
                "result": results,
            }
        ],
    }


def _cluster_item_cells_into_rows(
    item_cells: list[dict[str, Any]],
    row_boxes: list[list[int]] | None = None,
) -> list[dict[str, Any]]:
    """Agrupa células ``item_*`` anotadas no Label Studio de volta em linhas ``[{item, row_bbox_2d, fields}]``."""
    if not item_cells:
        return []

    rows_cells: list[list[dict[str, Any]]] = []
    if row_boxes:
        # Se houver caixas explícitas item_row, associa cada célula ao row_box que contém seu centro
        sorted_rows = sorted(row_boxes, key=lambda b: b[1])
        buckets: list[list[dict[str, Any]]] = [[] for _ in sorted_rows]
        unassigned: list[dict[str, Any]] = []
        for cell in item_cells:
            cx = (cell["bbox_2d"][0] + cell["bbox_2d"][2]) / 2.0
            cy = (cell["bbox_2d"][1] + cell["bbox_2d"][3]) / 2.0
            placed = False
            for idx, rb in enumerate(sorted_rows):
                if rb[0] - 4 <= cx <= rb[2] + 4 and rb[1] - 4 <= cy <= rb[3] + 4:
                    buckets[idx].append(cell)
                    placed = True
                    break
            if not placed:
                unassigned.append(cell)
        rows_cells = [b for b in buckets if b]
        if unassigned:
            rows_cells.extend(_cluster_by_vertical_overlap(unassigned))
    else:
        rows_cells = _cluster_by_vertical_overlap(item_cells)

    out: list[dict[str, Any]] = []
    for item_idx, cells in enumerate(rows_cells, start=1):
        cells.sort(key=lambda c: (ITEM_SUBFIELD_ORDER.get(c["label"], 99), c["bbox_2d"][0]))
        row_box = [
            min(c["bbox_2d"][0] for c in cells),
            min(c["bbox_2d"][1] for c in cells),
            max(c["bbox_2d"][2] for c in cells),
            max(c["bbox_2d"][3] for c in cells),
        ]
        out.append({"item": item_idx, "row_bbox_2d": row_box, "fields": cells})
    return out


def _cluster_by_vertical_overlap(cells: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Agrupa células na mesma linha horizontal usando sobreposição no eixo Y."""
    ordered = sorted(cells, key=lambda c: ((c["bbox_2d"][1] + c["bbox_2d"][3]) / 2.0, c["bbox_2d"][0]))
    groups: list[list[dict[str, Any]]] = []
    for cell in ordered:
        y1, y2 = cell["bbox_2d"][1], cell["bbox_2d"][3]
        cy = (y1 + y2) / 2.0
        placed = False
        for grp in groups:
            gy1 = min(c["bbox_2d"][1] for c in grp)
            gy2 = max(c["bbox_2d"][3] for c in grp)
            if gy1 <= cy <= gy2 or (y1 <= (gy1 + gy2) / 2.0 <= y2):
                grp.append(cell)
                placed = True
                break
        if not placed:
            groups.append([cell])
    groups.sort(key=lambda g: min(c["bbox_2d"][1] for c in g))
    return groups


def ls_export_to_gvqa_records(
    ls_tasks: list[dict[str, Any]],
    image_rel_resolver,
    cfg: GvqaDatasetConfig | None = None,
    doctype: str = "ceap_nfe_real",
) -> list[dict[str, Any]]:
    """Converte um export JSON do Label Studio (anotações humanas revisadas) em registros GVQA.

    ``image_rel_resolver(task) -> str`` devolve o caminho relativo da imagem ``smart_resize``d
    para gravar no campo ``images`` do JSONL de Stage-2.
    """
    cfg = cfg or GvqaDatasetConfig()
    all_records: list[dict[str, Any]] = []

    for task in ls_tasks:
        annotations = task.get("annotations") or []
        completed = [a for a in annotations if not a.get("was_cancelled")]
        if not completed:
            continue
        # Usa a anotação humana mais recente
        ann = completed[-1]
        data = task.get("data") or {}
        doc_id = str(data.get("doc_id") or task.get("id"))
        page = int(data.get("page", 1))

        # Agrupa rectanglelabels + textarea pelo mesmo region_id
        by_rid: dict[str, dict[str, Any]] = {}
        img_w = int(data.get("image_width") or 0)
        img_h = int(data.get("image_height") or 0)

        for res in ann.get("result", []):
            rid = res.get("id")
            if not rid:
                continue
            if not img_w and res.get("original_width"):
                img_w = int(res["original_width"])
            if not img_h and res.get("original_height"):
                img_h = int(res["original_height"])
            slot = by_rid.setdefault(rid, {})
            val = res.get("value") or {}
            rtype = res.get("type")
            if rtype == "rectanglelabels":
                labels = val.get("rectanglelabels") or []
                if labels:
                    slot["label"] = labels[0]
                slot["pct"] = (val["x"], val["y"], val["width"], val["height"])
            elif rtype == "textarea":
                texts = val.get("text") or []
                if texts:
                    slot["text"] = str(texts[0]).strip()
                if "pct" not in slot and all(k in val for k in ("x", "y", "width", "height")):
                    slot["pct"] = (val["x"], val["y"], val["width"], val["height"])

        if not img_w or not img_h:
            continue

        doc_fields: list[dict[str, Any]] = []
        item_cells: list[dict[str, Any]] = []
        row_boxes: list[list[int]] = []

        for slot in by_rid.values():
            lbl = slot.get("label")
            pct = slot.get("pct")
            txt = slot.get("text", "")
            if not lbl or not pct:
                continue
            bbox = pct_to_abs_px(pct[0], pct[1], pct[2], pct[3], img_w, img_h)
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            if lbl == "item_row":
                row_boxes.append(bbox)
            elif lbl.startswith(ITEM_LABEL_PREFIX):
                if txt:
                    item_cells.append({"label": lbl[len(ITEM_LABEL_PREFIX) :], "text": txt, "bbox_2d": bbox})
            else:
                if txt:
                    doc_fields.append({"label": lbl, "text": txt, "bbox_2d": bbox})

        doc_fields.sort(key=lambda d: (d["bbox_2d"][1], d["bbox_2d"][0]))
        item_rows = _cluster_item_cells_into_rows(item_cells, row_boxes or None)
        image_rel = image_rel_resolver(task)

        recs = generate_page_records(
            doctype=doctype,
            sid=doc_id,
            page=page,
            image_rel=image_rel,
            image_size=(img_w, img_h),
            doc_items=doc_fields,
            item_rows=item_rows,
            occluded_doc_labels=set(),
            cfg=cfg,
        )
        all_records.extend(recs)

    return all_records
