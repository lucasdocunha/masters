"""Subpacote GVQA (Grounded Visual Question Answering) para NF-e com Qwen2.5-VL."""

from dados.gvqa.dataset_builder import GvqaDatasetConfig, build_gvqa_dataset
from dados.gvqa.label_studio import (
    build_label_studio_xml,
    ls_export_to_gvqa_records,
    prediction_to_ls_task,
)
from dados.gvqa.parsers import (
    abs_px_to_pct,
    parse_document_kie,
    parse_gvqa_qa,
    parse_items_kie,
    pct_to_abs_px,
)
from dados.gvqa.schema import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    QWEN25_FACTOR,
    smart_resize,
)
from dados.gvqa.validators import score_nfe_prediction, validate_sefaz_access_key

__all__ = [
    "DEFAULT_MAX_PIXELS",
    "DEFAULT_MIN_PIXELS",
    "QWEN25_FACTOR",
    "GvqaDatasetConfig",
    "abs_px_to_pct",
    "build_gvqa_dataset",
    "build_label_studio_xml",
    "ls_export_to_gvqa_records",
    "parse_document_kie",
    "parse_gvqa_qa",
    "parse_items_kie",
    "pct_to_abs_px",
    "prediction_to_ls_task",
    "score_nfe_prediction",
    "smart_resize",
    "validate_sefaz_access_key",
]
