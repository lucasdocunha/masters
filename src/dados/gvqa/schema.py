"""Schema canônico de campos NF-e (DANFE + Portal NF-e) e geometria Qwen2.5-VL.

Espelha os ``field_id``s gerados em ``Generate-Synthetic-Brazil-Documents``
(``generator/labels/layout.py``), a regra de oclusão (``htmlgen/occlusion.py``)
e o ``smart_resize`` nativo do Qwen2.5-VL (``export/qwen.py``).
"""

from __future__ import annotations

import math
import re
from typing import Any

# Patch 14 x merge 2 = 28 (Qwen2.5-VL). Coordenadas são pixels absolutos na imagem redimensionada.
QWEN25_FACTOR = 28
DEFAULT_MIN_PIXELS = 256 * QWEN25_FACTOR * QWEN25_FACTOR  # 200_704
DEFAULT_MAX_PIXELS = 2048 * QWEN25_FACTOR * QWEN25_FACTOR  # 1_605_632

# Artefatos de degradação física que podem ocluir campos na página 1 (espelha htmlgen/occlusion.py)
ARTIFACT_TYPES: frozenset[str] = frozenset({"stamp", "pos_receipt", "signature"})

# Tipos suportados no escopo NF-e
SUPPORTED_NFE_DOCTYPES: tuple[str, ...] = ("danfe", "nfe_portal")

# Regex para identificar campos pertencentes à tabela de produtos/itens
ITEM_FIELD_RE = re.compile(r"^item_(\d+)_([a-zA-Z0-9_]+)$")
DUP_FIELD_RE = re.compile(r"^dup_(\d+)_(.+)$")

# Subcampos canônicos de cada item na tabela de produtos
ITEM_SUBFIELDS: tuple[str, ...] = (
    "codigo",
    "descricao",
    "ncm",
    "cst",
    "cfop",
    "unidade",
    "qtd",
    "vunit",
    "vtotal",
    "vicms",
)

# Ordem preferencial das colunas dentro de um item (esquerda -> direita típica no DANFE)
ITEM_SUBFIELD_ORDER: dict[str, int] = {name: i for i, name in enumerate(ITEM_SUBFIELDS)}

# Campos críticos priorizados em GVQA e validação contra o ground truth oficial do CEAP
CRITICAL_DOC_FIELDS: tuple[str, ...] = (
    "chave_acesso",
    "emit_cnpj_cpf",
    "emit_xNome",
    "dest_cnpj_cpf",
    "dest_xNome",
    "ident_numero",
    "ident_serie",
    "data_emissao",
    "total_vnf",
)

# Taxonomia agrupada de campos estruturais do documento (exclui item_*)
DOC_FIELD_GROUPS: dict[str, tuple[str, ...]] = {
    "identificacao": (
        "chave_acesso",
        "ident_numero",
        "ident_serie",
        "data_emissao",
        "natureza_operacao",
        "protocolo_autorizacao",
    ),
    "emitente": (
        "emit_cnpj_cpf",
        "emit_xNome",
        "emit_IE",
        "emit_endereco_logradouro",
        "emit_endereco_bairro",
        "emit_endereco_municipio",
        "emit_endereco_uf",
        "emit_endereco_cep",
        "emit_fone",
    ),
    "destinatario": (
        "dest_cnpj_cpf",
        "dest_xNome",
        "dest_IE",
        "dest_endereco_logradouro",
        "dest_endereco_bairro",
        "dest_endereco_municipio",
        "dest_endereco_uf",
        "dest_endereco_cep",
        "dest_fone",
    ),
    "totais": (
        "total_vnf",
        "total_vProd",
        "total_vBC",
        "total_vICMS",
        "total_vBCST",
        "total_vST",
        "total_vFrete",
        "total_vSeg",
        "total_vDesc",
        "total_vOutro",
        "total_vIPI",
        "total_vTotTrib",
    ),
    "transporte": (
        "transp_cnpj_cpf",
        "transp_xNome",
        "transp_IE",
        "transp_xEnder",
        "transp_xMun",
        "transp_placa",
        "transp_rntc",
        "vol_qvol",
        "vol_especie",
        "vol_marca",
        "vol_numeracao",
        "vol_peso_bruto",
        "vol_peso_liquido",
    ),
    "cobranca": (
        "fatura_numero",
    ),
    "retirada_entrega": (
        "retirada_cnpj_cpf",
        "retirada_xNome",
        "retirada_endereco_logradouro",
        "retirada_endereco_bairro",
        "retirada_endereco_municipio",
        "retirada_endereco_cep",
        "retirada_fone",
        "retirada_IE",
        "entrega_cnpj_cpf",
        "entrega_xNome",
        "entrega_endereco_logradouro",
        "entrega_endereco_bairro",
        "entrega_endereco_municipio",
        "entrega_endereco_cep",
        "entrega_fone",
        "entrega_IE",
    ),
}

ALL_KNOWN_DOC_FIELDS: tuple[str, ...] = tuple(
    field for group in DOC_FIELD_GROUPS.values() for field in group
)

# Descrições legíveis em PT-BR usadas na geração de perguntas GVQA e na interface
FIELD_DESCRIPTIONS_PT: dict[str, str] = {
    "chave_acesso": "chave de acesso da NF-e (44 dígitos)",
    "ident_numero": "número da nota fiscal",
    "ident_serie": "série da nota fiscal",
    "data_emissao": "data de emissão da nota",
    "natureza_operacao": "natureza da operação",
    "protocolo_autorizacao": "protocolo de autorização de uso",
    "emit_cnpj_cpf": "CNPJ/CPF do emitente",
    "emit_xNome": "razão social / nome do emitente",
    "emit_IE": "inscrição estadual (IE) do emitente",
    "emit_endereco_logradouro": "endereço (logradouro) do emitente",
    "emit_endereco_bairro": "bairro do emitente",
    "emit_endereco_municipio": "município do emitente",
    "emit_endereco_uf": "UF do emitente",
    "emit_endereco_cep": "CEP do emitente",
    "emit_fone": "telefone do emitente",
    "dest_cnpj_cpf": "CNPJ ou CPF do destinatário",
    "dest_xNome": "nome ou razão social do destinatário",
    "dest_IE": "inscrição estadual (IE) do destinatário",
    "dest_endereco_logradouro": "endereço (logradouro) do destinatário",
    "dest_endereco_bairro": "bairro do destinatário",
    "dest_endereco_municipio": "município do destinatário",
    "dest_endereco_uf": "UF do destinatário",
    "dest_endereco_cep": "CEP do destinatário",
    "dest_fone": "telefone do destinatário",
    "total_vnf": "valor total da nota fiscal",
    "total_vProd": "valor total dos produtos",
    "total_vBC": "base de cálculo do ICMS",
    "total_vICMS": "valor total do ICMS",
    "total_vBCST": "base de cálculo do ICMS ST",
    "total_vST": "valor do ICMS substituição tributária (ST)",
    "total_vFrete": "valor do frete",
    "total_vSeg": "valor do seguro",
    "total_vDesc": "valor do desconto",
    "total_vOutro": "outras despesas acessórias",
    "total_vIPI": "valor total do IPI",
    "total_vTotTrib": "valor aproximado dos tributos",
    "transp_cnpj_cpf": "CNPJ/CPF da transportadora",
    "transp_xNome": "razão social da transportadora",
    "transp_IE": "inscrição estadual da transportadora",
    "transp_xEnder": "endereço da transportadora",
    "transp_xMun": "município da transportadora",
    "transp_placa": "placa do veículo de transporte",
    "transp_rntc": "código ANTT / RNTC do veículo",
    "vol_qvol": "quantidade de volumes transportados",
    "vol_especie": "espécie dos volumes",
    "vol_marca": "marca dos volumes",
    "vol_numeracao": "numeração dos volumes",
    "vol_peso_bruto": "peso bruto total",
    "vol_peso_liquido": "peso líquido total",
    "fatura_numero": "número da fatura",
    "retirada_cnpj_cpf": "CNPJ/CPF do local de retirada",
    "retirada_xNome": "nome do local de retirada",
    "entrega_cnpj_cpf": "CNPJ/CPF do local de entrega",
    "entrega_xNome": "nome do local de entrega",
}

# Campos opcionais bons candidatos para perguntas negativas quando ausentes no documento
NEGATIVE_CANDIDATE_FIELDS: tuple[str, ...] = (
    "protocolo_autorizacao",
    "dest_IE",
    "transp_cnpj_cpf",
    "transp_xNome",
    "transp_placa",
    "transp_rntc",
    "vol_peso_bruto",
    "vol_peso_liquido",
    "fatura_numero",
    "total_vFrete",
    "total_vSeg",
    "total_vDesc",
    "total_vOutro",
    "total_vIPI",
    "total_vBCST",
    "total_vST",
    "retirada_cnpj_cpf",
    "entrega_cnpj_cpf",
)


def parse_item_field_id(field_id: str) -> tuple[int, str] | None:
    """Se ``field_id`` for ``item_<idx>_<subcampo>``, retorna ``(idx, subcampo)``."""
    m = ITEM_FIELD_RE.match(field_id)
    if not m:
        return None
    return int(m.group(1)), m.group(2)


def is_item_field(field_id: str) -> bool:
    """Retorna True se o campo pertence à tabela de itens (``item_*``)."""
    return ITEM_FIELD_RE.match(field_id) is not None


def canonical_doc_label(field_id: str) -> str:
    """Normaliza rótulos dinâmicos do documento (ex.: ``dup_3_numero_venc_valor`` -> ``dup_numero_venc_valor``)."""
    m = DUP_FIELD_RE.match(field_id)
    if m:
        return f"dup_{m.group(2)}"
    return field_id


def field_description_pt(field_id: str) -> str:
    """Descrição em português para uso em perguntas GVQA."""
    if field_id in FIELD_DESCRIPTIONS_PT:
        return FIELD_DESCRIPTIONS_PT[field_id]
    canon = canonical_doc_label(field_id)
    if canon == "dup_numero_venc_valor":
        return "dados da duplicata/parcela (número, vencimento e valor)"
    return field_id.replace("_", " ")


def smart_resize(
    height: int,
    width: int,
    factor: int = QWEN25_FACTOR,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> tuple[int, int]:
    """Retorna ``(new_h, new_w)`` múltiplos de ``factor`` com área em ``[min_pixels, max_pixels]``.

    Idêntico ao ``smart_resize`` de ``qwen_vl_utils`` e ``Generate-Synthetic-Brazil-Documents/export/qwen.py``,
    preservando o ``round`` bancário do Python para evitar divergência de 1 patch.
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"dimensões inválidas: {width}x{height}")
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"proporção absoluta acima de 200: {width}x{height}")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def covered_ratio(bbox_mm: dict[str, Any], artifacts: list[dict[str, Any]]) -> float:
    """Fração máxima da área de ``bbox_mm`` coberta por um artefato físico (carimbo/POS/assinatura)."""
    x0 = float(bbox_mm["x"])
    y0 = float(bbox_mm["y"])
    w = float(bbox_mm["w"])
    h = float(bbox_mm["h"])
    area = max(w * h, 1e-9)
    best = 0.0
    for art in artifacts:
        b = art.get("bbox")
        if not b:
            continue
        bx, by, bw, bh = float(b["x"]), float(b["y"]), float(b["w"]), float(b["h"])
        ix = max(0.0, min(x0 + w, bx + bw) - max(x0, bx))
        iy = max(0.0, min(y0 + h, by + bh) - max(y0, by))
        best = max(best, (ix * iy) / area)
    return best
