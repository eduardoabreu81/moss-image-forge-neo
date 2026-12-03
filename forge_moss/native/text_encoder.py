# MOSS-Image support for Forge Neo
# Builds the Qwen3.5 text encoder through Forge Neo's own Qwen3 loader branch, which does the dtype choice,
# quantized weights (INT8 ConvRot, FP8, GGUF), weightless construction and state-dict loading. The embedded
# configuration names the encoder "Qwen3Model" with hidden size 4096, so the branch imports
# backend.nn.llm.llama.Qwen3_8B inside the call; it is swapped for Qwen35TextModel for that call only (the FLUX 3
# extension routes its DiT through the Krea 2 branch the same way).
#
# A smaller Qwen3.5 (4B, 2B, 0.8B) is built with its own sizes and its MOSS encoder adapter, which turns its output
# into the 9B's 4096 features (encoder_adapter.py).

from . import encoder_adapter
from .checkpoints import TE_HIDDEN, TE_NORM, prepare_text_encoder, shape_of
from .qwen35 import Qwen35TextModel

LOADER_CLASS = "Qwen3Model"


def encoder_class(state_dict: dict, adapter: dict | None):
    """What the loader builds for this (prepared) text encoder: the 9B port as it is, or a smaller one with its
    sizes and its adapter."""
    width = shape_of(state_dict[f"model.{TE_NORM}"])[0]
    encoder_adapter.check_pair(width, adapter)
    if width == TE_HIDDEN:
        return Qwen35TextModel
    sizes = {"hidden_size": width, **encoder_adapter.SIZES[width]}
    projection = encoder_adapter.validate(adapter)
    print(f"[MOSS-Image] text encoder: Qwen3.5 {sizes['name']} with its MOSS encoder adapter")

    def build(config_dict: dict) -> Qwen35TextModel:
        return Qwen35TextModel({**config_dict, **sizes}, projection=projection)

    return build


def load(original_loader, guess, component_name, lib_name, repo_path, state_dict):
    from backend.nn.llm import llama

    adapter = encoder_adapter.take_adapter(state_dict) if isinstance(state_dict, dict) else None
    state_dict = prepare_text_encoder(state_dict)
    original_class = llama.Qwen3_8B
    llama.Qwen3_8B = encoder_class(state_dict, adapter)
    try:
        return original_loader(guess, component_name, lib_name, LOADER_CLASS, repo_path, state_dict)
    finally:
        llama.Qwen3_8B = original_class
