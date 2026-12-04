"""Dataset lazy em JSONL e DataCollator SFT para Qwen2.5-VL com mascaramento estrito.

Características principais:
- Indexação por byte offset no JSONL (memória O(N) minúscula mesmo em 250k+ registros);
- Carregamento sob demanda das imagens já redimensionadas via ``smart_resize``;
- Validação obrigatória de ``factor`` / ``min_pixels`` / ``max_pixels`` contra ``dataset_info.json``;
- Mascaramento ``-100`` em todos os tokens de sistema, usuário, visão e padding: a loss
  incide exclusivamente na resposta JSON + ``bbox_2d`` do assistente.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from dados.gvqa.schema import DEFAULT_MAX_PIXELS, DEFAULT_MIN_PIXELS, QWEN25_FACTOR


def verify_dataset_geometry(
    dataset_dir: Path,
    factor: int = QWEN25_FACTOR,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> dict[str, Any] | None:
    """Confere se ``dataset_info.json`` bate com ``factor/min_pixels/max_pixels`` do treino."""
    info_path = Path(dataset_dir) / "dataset_info.json"
    if not info_path.exists():
        return None
    info = json.loads(info_path.read_text(encoding="utf-8"))
    for key, expected in (("factor", factor), ("min_pixels", min_pixels), ("max_pixels", max_pixels)):
        actual = info.get(key)
        if actual is not None and int(actual) != int(expected):
            raise ValueError(
                f"Divergência geométrica em {info_path}: {key}={actual}, mas a config de treino pede {expected}. "
                "Reconstrua o dataset com os mesmos parâmetros ou ajuste a config de treino para não desalinhar bbox_2d."
            )
    return info


def mask_assistant_labels(
    input_ids: list[int],
    assistant_header_ids: list[int],
    pad_token_id: int | None = None,
) -> list[int]:
    """Retorna ``labels`` mascarando com ``-100`` tudo até o cabeçalho da última resposta do assistente."""
    labels = [-100] * len(input_ids)
    h_len = len(assistant_header_ids)
    if h_len == 0 or len(input_ids) < h_len:
        return labels

    # Encontra a última ocorrência de `<|im_start|>assistant\n`
    start_pos = -1
    for i in range(len(input_ids) - h_len, -1, -1):
        if input_ids[i : i + h_len] == assistant_header_ids:
            start_pos = i + h_len
            break

    if start_pos == -1:
        return labels

    for i in range(start_pos, len(input_ids)):
        tok = input_ids[i]
        if pad_token_id is not None and tok == pad_token_id:
            labels[i] = -100
        else:
            labels[i] = tok
    return labels


def format_qwen_messages(record: dict[str, Any], pil_image: Image.Image) -> list[dict[str, Any]]:
    """Converte um registro JSONL (``<image>...``) para a estrutura multimodal do Qwen2.5-VL."""
    formatted: list[dict[str, Any]] = []
    image_inserted = False
    for msg in record["messages"]:
        role = msg["role"]
        content = msg["content"]
        if role == "user" and isinstance(content, str):
            text = content.replace("<image>", "", 1).lstrip()
            parts: list[dict[str, Any]] = []
            if not image_inserted:
                parts.append({"type": "image", "image": pil_image})
                image_inserted = True
            parts.append({"type": "text", "text": text})
            formatted.append({"role": role, "content": parts})
        else:
            formatted.append({"role": role, "content": content})
    return formatted


class JsonlGvqaDataset:
    """Dataset PyTorch-compatível com acesso aleatório por byte offset em arquivos JSONL grandes."""

    def __init__(
        self,
        jsonl_path: str | Path,
        image_root: str | Path | None = None,
        allowed_tasks: list[str] | None = None,
        max_samples: int | None = None,
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.image_root = Path(image_root) if image_root is not None else self.jsonl_path.parent
        self.offsets: list[int] = []
        allowed = set(allowed_tasks) if allowed_tasks else None

        with open(self.jsonl_path, "rb") as f:
            while True:
                pos = f.tell()
                raw = f.readline()
                if not raw:
                    break
                if not raw.strip():
                    continue
                if allowed is not None:
                    rec = json.loads(raw.decode("utf-8"))
                    if rec.get("task") not in allowed:
                        continue
                self.offsets.append(pos)
                if max_samples is not None and len(self.offsets) >= max_samples:
                    break

    def __len__(self) -> int:
        return len(self.offsets)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        with open(self.jsonl_path, "rb") as f:
            f.seek(self.offsets[idx])
            raw = f.readline().decode("utf-8")
        rec = json.loads(raw)
        img_rel = rec["images"][0]
        rec["_image_path"] = str((self.image_root / img_rel).resolve())
        return rec


class Qwen25VLDataCollator:
    """Colator para ``Qwen2_5_VLForConditionalGeneration`` com truncamento seguro e loss só no assistente."""

    def __init__(
        self,
        processor: Any,
        max_seq_len: int = 8192,
        assistant_header: str = "<|im_start|>assistant\n",
    ) -> None:
        self.processor = processor
        self.max_seq_len = max_seq_len
        tokenizer = processor.tokenizer
        self.pad_token_id = tokenizer.pad_token_id
        self.assistant_header_ids = tokenizer.encode(assistant_header, add_special_tokens=False)

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        texts: list[str] = []
        images: list[Image.Image] = []

        for rec in batch:
            with Image.open(rec["_image_path"]) as im:
                pil_img = im.convert("RGB")
            messages = format_qwen_messages(rec, pil_img)
            prompt_text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            texts.append(prompt_text)
            images.append(pil_img)

        model_inputs = self.processor(
            text=texts,
            images=images,
            padding=True,
            truncation=True,
            max_length=self.max_seq_len,
            return_tensors="pt",
        )

        input_ids_tensor = model_inputs["input_ids"]
        masked_rows = [
            mask_assistant_labels(
                row.tolist(),
                self.assistant_header_ids,
                pad_token_id=self.pad_token_id,
            )
            for row in input_ids_tensor
        ]
        model_inputs["labels"] = torch.tensor(masked_rows, dtype=torch.long)
        return model_inputs
