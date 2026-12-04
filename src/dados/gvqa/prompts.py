"""Prompts canônicos para treino, avaliação e inferência GVQA no Qwen2.5-VL.

Manter todos os prompts em um único módulo garante zero drift entre a geração
do dataset sintético, o fine-tuning e a predição nos PDFs reais do CEAP.
"""

from __future__ import annotations

import random

from dados.gvqa.schema import field_description_pt

SYSTEM_PROMPT = (
    "Você é um sistema especializado em Document AI e GVQA para Notas Fiscais Eletrônicas "
    "brasileiras (NF-e / DANFE / Portal NF-e). Responda EXCLUSIVAMENTE em JSON válido, sem "
    "markdown ou explicações extras. Todas as coordenadas `bbox_2d` devem estar no formato "
    "`[x1, y1, x2, y2]` em pixels absolutos da imagem fornecida."
)

PROMPT_DOCUMENT_KIE = (
    "Extraia todos os campos estruturais desta NF-e (cabeçalho, identificação, chave de acesso, "
    "emitente, destinatário, totais, transporte, cobrança, retirada e entrega — exclua a tabela "
    "de itens/produtos). Retorne um array JSON ordenado em ordem de leitura com objetos no formato "
    '{"label": "...", "text": "...", "bbox_2d": [x1, y1, x2, y2]}. '
    "Ignore campos ilegíveis ou cobertos por carimbos, comprovantes POS ou assinaturas."
)

PROMPT_ITEMS_KIE = (
    "Extraia exclusivamente os itens/produtos da tabela desta NF-e com todas as suas informações "
    "(codigo, descricao, ncm, cst, cfop, unidade, qtd, vunit, vtotal, vicms). "
    "Retorne um array JSON agrupado por item no formato "
    '[{"item": 1, "row_bbox_2d": [x1, y1, x2, y2], "fields": [{"label": "...", "text": "...", "bbox_2d": [x1, y1, x2, y2]}]}]. '
    "Se não houver tabela de itens visível nesta página, retorne []."
)

SINGLE_FIELD_TEMPLATES: tuple[str, ...] = (
    'Qual é o campo "{desc}" (`{label}`) nesta NF-e e onde ele está localizado? '
    'Retorne JSON: {{"found": true/false, "label": "{label}", "text": "..." ou null, "bbox_2d": [x1, y1, x2, y2] ou null}}.',
    'Localize e transcreva "{desc}" (`{label}`) neste documento fiscal. '
    'Se o campo estiver ausente ou ilegível/coberto, retorne found=false. '
    'Formato JSON: {{"found": true/false, "label": "{label}", "text": "..." ou null, "bbox_2d": [x1, y1, x2, y2] ou null}}.',
    'Encontre o valor e a caixa delimitadora de `{label}` ({desc}). '
    'Responda em JSON: {{"found": true/false, "label": "{label}", "text": "..." ou null, "bbox_2d": [x1, y1, x2, y2] ou null}}.',
)

MULTI_FIELD_TEMPLATES: tuple[str, ...] = (
    "Localize e extraia os seguintes campos desta NF-e: {fields_spec}. "
    'Retorne um array JSON com objetos {{"found": true/false, "label": "...", "text": "..." ou null, "bbox_2d": [x1, y1, x2, y2] ou null}} '
    "na mesma ordem solicitada.",
)

ITEM_BY_INDEX_TEMPLATES: tuple[str, ...] = (
    "Localize o item {item_idx} na tabela de produtos desta NF-e e extraia seus campos ({subfields_str}) com `bbox_2d`. "
    'Retorne JSON: {{"found": true/false, "item": {item_idx}, "row_bbox_2d": [x1, y1, x2, y2] ou null, "fields": [...]}}.',
    "Quais são as informações ({subfields_str}) do item {item_idx} da tabela de produtos e onde elas estão localizadas? "
    'Responda em JSON: {{"found": true/false, "item": {item_idx}, "row_bbox_2d": [x1, y1, x2, y2] ou null, "fields": [...]}}.',
)

ITEM_BY_TEXT_TEMPLATES: tuple[str, ...] = (
    'Localize na tabela de produtos o item referente a "{anchor}" e extraia seus campos ({subfields_str}) com `bbox_2d`. '
    'Retorne JSON: {{"found": true/false, "item": numero ou null, "row_bbox_2d": [x1, y1, x2, y2] ou null, "fields": [...]}}.',
)


def make_single_field_question(label: str, rng: random.Random | None = None) -> str:
    """Gera uma pergunta GVQA para um único campo estrutural do documento."""
    desc = field_description_pt(label)
    tpl = SINGLE_FIELD_TEMPLATES[0] if rng is None else rng.choice(SINGLE_FIELD_TEMPLATES)
    return tpl.format(desc=desc, label=label)


def make_multi_field_question(labels: list[str], rng: random.Random | None = None) -> str:
    """Gera uma pergunta GVQA para um pequeno grupo de campos (2-4 campos)."""
    spec = ", ".join(f"`{lbl}` ({field_description_pt(lbl)})" for lbl in labels)
    tpl = MULTI_FIELD_TEMPLATES[0] if rng is None else rng.choice(MULTI_FIELD_TEMPLATES)
    return tpl.format(fields_spec=spec)


def make_item_index_question(
    item_idx: int,
    subfields: list[str] | None = None,
    rng: random.Random | None = None,
) -> str:
    """Gera uma pergunta GVQA direcionada a um item específico pelo número da linha."""
    sub_str = ", ".join(subfields) if subfields else "todos os campos disponíveis"
    tpl = ITEM_BY_INDEX_TEMPLATES[0] if rng is None else rng.choice(ITEM_BY_INDEX_TEMPLATES)
    return tpl.format(item_idx=item_idx, subfields_str=sub_str)


def make_item_anchor_question(
    anchor_text: str,
    subfields: list[str] | None = None,
    rng: random.Random | None = None,
) -> str:
    """Gera uma pergunta GVQA localizando um item pela descrição ou código."""
    sub_str = ", ".join(subfields) if subfields else "todos os campos disponíveis"
    clean_anchor = anchor_text.replace('"', "'").strip()[:60]
    tpl = ITEM_BY_TEXT_TEMPLATES[0] if rng is None else rng.choice(ITEM_BY_TEXT_TEMPLATES)
    return tpl.format(anchor=clean_anchor, subfields_str=sub_str)
