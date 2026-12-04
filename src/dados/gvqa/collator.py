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
import random
import warnings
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


def mask_all_assistant_turns(
    input_ids: list[int],
    assistant_header_ids: list[int],
    end_token_id: int,
    pad_token_id: int | None = None,
) -> list[int]:
    """Rotula todos os turnos do assistente (do fim de cada cabeçalho até o ``<|im_end|>`` inclusive).

    Com um único turno, equivale a :func:`mask_assistant_labels` (o trecho final após ``<|im_end|>``,
    tipicamente ``\\n`` e padding, fica mascarado).
    """
    labels = [-100] * len(input_ids)
    h_len = len(assistant_header_ids)
    if h_len == 0:
        return labels
    i = 0
    n = len(input_ids)
    while i <= n - h_len:
        if input_ids[i : i + h_len] != assistant_header_ids:
            i += 1
            continue
        j = i + h_len
        while j < n:
            tok = input_ids[j]
            if pad_token_id is not None and tok == pad_token_id and tok != end_token_id:
                break
            labels[j] = tok
            if tok == end_token_id:
                j += 1
                break
            j += 1
        i = j
    return labels


_KIE_TASKS = frozenset({"document_kie", "items_kie"})


def _estimate_tokens(rec: dict[str, Any], factor: int, chars_per_token: float) -> tuple[int, int]:
    """Retorna ``(tokens_visuais, tokens_texto_estimados)`` de um registro."""
    w = int(rec.get("image_width") or 0)
    h = int(rec.get("image_height") or 0)
    visual = (w * h) // (factor * factor) if w and h else 0
    chars = sum(len(m["content"]) for m in rec["messages"] if m["role"] != "system" and isinstance(m["content"], str))
    return visual, int(chars / chars_per_token) + 16  # +16: cabeçalhos de turno


def _pack_conversations(
    entries: list[tuple[int, dict[str, Any]]],
    *,
    max_seq_len: int,
    factor: int,
    chars_per_token: float,
    margin: int,
) -> list[list[int]]:
    """Separa os registros de uma página em conversas KIE e QA, respeitando o orçamento de tokens."""
    kie = [(off, rec) for off, rec in entries if rec.get("task") in _KIE_TASKS]
    qa = [(off, rec) for off, rec in entries if rec.get("task") not in _KIE_TASKS]
    budget = max_seq_len - margin
    groups: list[list[int]] = []
    for bucket in (kie, qa):
        if not bucket:
            continue
        sys_chars = len(bucket[0][1]["messages"][0]["content"]) if bucket[0][1]["messages"][0]["role"] == "system" else 0
        visual, _ = _estimate_tokens(bucket[0][1], factor, chars_per_token)
        base = visual + int(sys_chars / chars_per_token)
        cur: list[int] = []
        used = base
        for off, rec in bucket:
            _, txt = _estimate_tokens(rec, factor, chars_per_token)
            if cur and used + txt > budget:
                groups.append(cur)
                cur, used = [], base
            cur.append(off)
            used += txt
        if cur:
            groups.append(cur)
    return groups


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
        group_by_image: bool = False,
        max_seq_len: int = 8192,
        factor: int = QWEN25_FACTOR,
        chars_per_token: float = 2.5,
        margin: int = 256,
        seed: int = 42,
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.image_root = Path(image_root) if image_root is not None else self.jsonl_path.parent
        self.group_by_image = group_by_image
        self.seed = seed
        # Cada item do dataset é uma lista de offsets (1 registro, ou vários da mesma página)
        self.groups: list[list[int]] = []
        allowed = set(allowed_tasks) if allowed_tasks else None

        pending_key: tuple[Any, ...] | None = None
        pending: list[tuple[int, dict[str, Any]]] = []

        def flush() -> None:
            if pending:
                self.groups.extend(
                    _pack_conversations(
                        pending,
                        max_seq_len=max_seq_len,
                        factor=factor,
                        chars_per_token=chars_per_token,
                        margin=margin,
                    )
                )
                pending.clear()

        def full() -> bool:
            return max_samples is not None and len(self.groups) >= max_samples

        with open(self.jsonl_path, "rb") as f:
            while not full():
                pos = f.tell()
                raw = f.readline()
                if not raw:
                    break
                if not raw.strip():
                    continue
                if allowed is None and not group_by_image:
                    self.groups.append([pos])
                    continue
                rec = json.loads(raw.decode("utf-8"))
                if allowed is not None and rec.get("task") not in allowed:
                    continue
                if not group_by_image:
                    self.groups.append([pos])
                    continue
                key = (rec.get("doc_id"), rec.get("page"), rec["images"][0])
                if key != pending_key:
                    flush()
                    pending_key = key
                pending.append((pos, rec))
            if not full():
                flush()
        if max_samples is not None:
            del self.groups[max_samples:]

    @property
    def offsets(self) -> list[int]:
        """Primeiro offset de cada item (compatibilidade com o modo sem agrupamento)."""
        return [g[0] for g in self.groups]

    def __len__(self) -> int:
        return len(self.groups)

    def _read(self, f: Any, offset: int) -> dict[str, Any]:
        f.seek(offset)
        return json.loads(f.readline().decode("utf-8"))

    def __getitem__(self, idx: int) -> dict[str, Any]:
        offsets = self.groups[idx]
        with open(self.jsonl_path, "rb") as f:
            recs = [self._read(f, off) for off in offsets]
        rec = recs[0]
        if len(recs) > 1:
            rng = random.Random(f"{self.seed}:{rec.get('doc_id')}:{rec.get('page')}:{offsets[0]}")
            rng.shuffle(recs)
            system = [m for m in recs[0]["messages"] if m["role"] == "system"][:1]
            turns = [m for r in recs for m in r["messages"] if m["role"] != "system"]
            rec = {**recs[0], "messages": system + turns, "task": "+".join(r["task"] for r in recs)}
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
        self.end_token_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self._n_truncated = 0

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
        if input_ids_tensor.shape[1] >= self.max_seq_len:
            self._n_truncated += 1
            if self._n_truncated in (1, 10, 100) or self._n_truncated % 1000 == 0:
                warnings.warn(
                    f"[collator] batch atingiu max_seq_len={self.max_seq_len} ({self._n_truncated}x neste worker); "
                    "turnos finais podem ter sido truncados.",
                    stacklevel=2,
                )
        masked_rows = [
            mask_all_assistant_turns(
                row.tolist(),
                self.assistant_header_ids,
                end_token_id=self.end_token_id,
                pad_token_id=self.pad_token_id,
            )
            for row in input_ids_tensor
        ]
        model_inputs["labels"] = torch.tensor(masked_rows, dtype=torch.long)
        return model_inputs
