#!/usr/bin/env python3
"""Preflight (sem GPU): confere se config/tokenizer/processor do modelo merged batem com o que o vLLM lê.

Usa as versões reais do env (transformers + vLLM) e os mesmos shims do predict_real_ceap.py.
Sai com código != 0 se encontrar algo que quebraria o vLLM ou desligaria o M-RoPE em silêncio.

    python scripts/gvqa/preflight_vllm.py --model /caminho/merged_model --min-pixels 200704 --max-pixels 1605632
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict_real_ceap  # noqa: E402,F401  (aplica os shims do transformers 5 no import)

from dados.gvqa.schema import DEFAULT_MAX_PIXELS, DEFAULT_MIN_PIXELS  # noqa: E402

LM_ATTRS = (
    "hidden_size", "vocab_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
    "intermediate_size", "hidden_act", "rms_norm_eps", "max_position_embeddings", "max_window_layers",
    "tie_word_embeddings",
)
VISION_ATTRS = (
    "depth", "hidden_act", "hidden_size", "in_channels", "intermediate_size", "num_heads", "out_hidden_size",
    "patch_size", "spatial_merge_size", "temporal_patch_size", "window_size", "fullatt_block_indexes",
)
TOKENIZER_ATTRS = (
    "all_special_ids", "all_special_tokens", "all_special_tokens_extended", "vocab_size", "eos_token_id", "is_fast",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--min-pixels", type=int, default=DEFAULT_MIN_PIXELS)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    args = parser.parse_args()

    import transformers
    import vllm
    from vllm.transformers_utils.config import get_config, get_hf_text_config, uses_mrope

    print(f"[preflight] transformers {transformers.__version__} | vllm {vllm.__version__}")
    problems: list[str] = []

    def check(ok: bool, msg: str) -> None:
        print(f"  [{'ok' if ok else 'FALHA'}] {msg}")
        if not ok:
            problems.append(msg)

    # 1) config, carregado exatamente como o vLLM carrega (inclui patch_rope_scaling)
    cfg = get_config(args.model, trust_remote_code=True)
    txt = get_hf_text_config(cfg)
    print(f"[config] {type(cfg).__name__} / text: {type(txt).__name__}")
    for attr in LM_ATTRS:  # o Qwen2ForCausalLM do vLLM lê do config do TOPO
        try:
            top, sub = getattr(cfg, attr), getattr(txt, attr, None)
            check(sub is None or top == sub, f"topo.{attr} = {top!r}" + ("" if sub is None or top == sub else f" (text_config: {sub!r})"))
        except AttributeError as e:
            check(False, f"topo.{attr} ausente: {e}")
    rope = getattr(cfg, "rope_scaling", None)
    check(bool(rope) and rope.get("rope_type") == "default" and "mrope_section" in rope,
          f"topo.rope_scaling (M-RoPE) = {rope}")
    check("type" not in (rope or {}), "rope_scaling sem a chave legada 'type'")
    check(uses_mrope(cfg), "uses_mrope(config) = True")
    rope_theta = getattr(cfg, "rope_theta", None)
    check(rope_theta == (rope or {}).get("rope_theta", rope_theta), f"rope_theta = {rope_theta} (vLLM usa 1e6 se ausente)")
    for attr in VISION_ATTRS:
        try:
            check(True, f"vision_config.{attr} = {getattr(cfg.vision_config, attr)!r}")
        except AttributeError as e:
            check(False, f"vision_config.{attr} ausente: {e}")
    check(cfg.vision_config.out_hidden_size == getattr(cfg, "hidden_size", None), "vision out_hidden_size == hidden_size")
    for attr in ("image_token_id", "video_token_id"):
        check(getattr(cfg, attr, None) is not None, f"topo.{attr} = {getattr(cfg, attr, None)}")

    # 2) tokenizer
    tok = transformers.AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    print(f"[tokenizer] {type(tok).__name__}")
    for attr in TOKENIZER_ATTRS:
        try:
            value = getattr(tok, attr)
            check(True, f"tokenizer.{attr} = {str(value)[:80]}")
        except AttributeError as e:
            check(False, f"tokenizer.{attr} ausente: {e}")
    vocab = tok.get_vocab()
    check(vocab.get("<|image_pad|>") == cfg.image_token_id, f"<|image_pad|> = {vocab.get('<|image_pad|>')} == image_token_id")
    check(len(tok) <= txt.vocab_size, f"len(tokenizer) {len(tok)} <= vocab_size {txt.vocab_size}")

    # 3) processor (mesmos kwargs que o vLLM recebe via mm_processor_kwargs)
    proc = transformers.AutoProcessor.from_pretrained(
        args.model, min_pixels=args.min_pixels, max_pixels=args.max_pixels, trust_remote_code=True
    )
    ip = proc.image_processor
    print(f"[processor] {type(proc).__name__} / {type(ip).__name__}")
    check(getattr(proc, "image_token", None) == "<|image_pad|>", f"processor.image_token = {getattr(proc, 'image_token', None)}")
    check(getattr(proc, "video_token", None) is not None, f"processor.video_token = {getattr(proc, 'video_token', None)}")
    check(ip.min_pixels == args.min_pixels, f"image_processor.min_pixels = {ip.min_pixels} (esperado {args.min_pixels})")
    check(ip.max_pixels == args.max_pixels, f"image_processor.max_pixels = {ip.max_pixels} (esperado {args.max_pixels})")
    check(ip.merge_size == cfg.vision_config.spatial_merge_size, f"image_processor.merge_size = {ip.merge_size}")

    # nº de tokens de imagem: conta do vLLM (smart_resize com min/max do processor) x saída real do HF
    from PIL import Image
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    patch, merge = cfg.vision_config.patch_size, cfg.vision_config.spatial_merge_size
    for w, h in ((1240, 1754), (2480, 3508), (600, 400)):
        out = ip(images=[Image.new("RGB", (w, h), "white")], return_tensors="pt")
        _, gh, gw = (int(x) for x in out["image_grid_thw"][0])
        rh, rw = smart_resize(h, w, factor=patch * merge, min_pixels=ip.min_pixels, max_pixels=ip.max_pixels)
        check((gh, gw) == (rh // patch, rw // patch), f"{w}x{h}: grid HF {gh}x{gw} == vLLM {rh // patch}x{rw // patch}")

    # as duas chamadas que o vLLM 0.10 faz no processor HF:
    #   a) só texto, com placeholder e SEM imagem (_apply_hf_processor_text_only, usado com o cache multimodal)
    #   b) texto + imagem (profiling e requests): o HF expande o placeholder em grid/merge² tokens
    pad_id = cfg.image_token_id
    placeholder = "<|vision_start|><|image_pad|><|vision_end|>"
    try:
        ids = proc(text=[placeholder], return_tensors="pt")["input_ids"][0].tolist()
        check(ids.count(pad_id) == 1, f"processor só-texto: placeholder intacto ({ids.count(pad_id)} <|image_pad|>)")
    except Exception as e:
        check(False, f"processor só-texto (como o vLLM chama) falhou: {type(e).__name__}: {e}")
    try:
        out = proc(text=[placeholder], images=[Image.new("RGB", (1240, 1754), "white")], return_tensors="pt")
        _, gh, gw = (int(x) for x in out["image_grid_thw"][0])
        n = out["input_ids"][0].tolist().count(pad_id)
        check(n == gh * gw // merge**2, f"processor texto+imagem: {n} <|image_pad|> == grid {gh}x{gw}/{merge}²")
    except Exception as e:
        check(False, f"processor texto+imagem falhou: {type(e).__name__}: {e}")

    # 4) nomes dos pesos (formato que o hf_to_vllm_mapper do vLLM conhece)
    index = Path(args.model) / "model.safetensors.index.json"
    if index.exists():
        keys = json.loads(index.read_text())["weight_map"].keys()
        prefixes = sorted({".".join(k.split(".")[:2]) for k in keys})
        known = ("model.language_model", "model.visual", "lm_head.weight", "model.layers", "model.embed_tokens",
                 "model.norm", "visual.")
        unknown = [p for p in prefixes if not p.startswith(known)]
        check(not unknown, f"prefixos dos pesos: {prefixes}" + (f" | desconhecidos: {unknown}" if unknown else ""))

    print(f"[preflight] {'OK' if not problems else f'{len(problems)} problema(s)'}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
