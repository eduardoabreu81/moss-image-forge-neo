# MOSS-Image support for Forge Neo
# What the loader hook checks and cleans in the selected files before Forge builds the components. No Forge
# imports: the CPU tests run it on the real checkpoints' headers.

# the Qwen3.5-9B language tower: 32 layers, hidden 4096, a Gated DeltaNet in layer 0 and full attention in layer 3.
# Comfy-Org's qwen3.5_9b_* files store it as model.language_model.* (with the vision tower, the multi-token
# prediction head and lm_head beside it), transformers' Qwen3_5Model as language_model.*, a text-only export as model.*
TE_PREFIXES = ("model.language_model.", "language_model.", "model.")
TE_KEYS = ("layers.0.linear_attn.A_log", "layers.3.self_attn.q_norm.weight", "norm.weight")
TE_NORM = "norm.weight"
TE_HIDDEN = 4096
# the smaller Qwen3.5 sizes a MOSS encoder adapter makes stand in for the 9B (encoder_adapter.py): 4B, 2B, 0.8B
SMALLER_TE_HIDDEN = (2560, 2048, 1024)
MISSING_TE = ("MOSS-Image needs its Qwen3.5 9B text encoder: select qwen3.5_9b_int8_convrot.safetensors under "
              "VAE / Text Encoder")
WRONG_TE = ("MOSS-Image needs the Qwen3.5 9B text encoder (or a 4B, 2B or 0.8B with its MOSS encoder adapter), and "
            "the Qwen3.5 selected under VAE / Text Encoder is another size: select qwen3.5_9b_int8_convrot.safetensors")
MISSING_VAE = "MOSS-Image needs the FLUX.2 autoencoder: select flux2-vae.safetensors under VAE / Text Encoder"
WRONG_VAE = ("MOSS-Image needs the FLUX.2 autoencoder, and the VAE selected under VAE / Text Encoder is another one "
             "(FLUX.1, Qwen-Image or Wan, for example): select flux2-vae.safetensors instead")
# the FLUX.2 autoencoder's first decoder conv takes its 32 latent channels; Forge's FLUX.2 loader branch reads this key
# to tell the small decoder apart. FLUX.1's autoencoder has the key with 16 channels, the Qwen-Image / Wan ones
# (Anima's) name it decoder.conv1
VAE_KEY = "decoder.conv_in.weight"
VAE_LATENT_CHANNELS = 32

# per-block attention settings ComfyUI stores next to the INT8 weights ({"attention": "comfy_kitchen_int8"}): a
# ComfyUI kernel choice, not a weight. rope.bands is upstream's RoPE frequency buffer, a constant the DiT derives
DROPPED_SUFFIXES = (".comfy_attention.config",)
DROPPED_KEYS = ("rope.bands",)


def shape_of(value):
    # a torch tensor, or a safetensors header entry {"dtype", "shape", "data_offsets"}
    if isinstance(value, dict):
        return tuple(value["shape"])
    return tuple(value.shape)


def text_encoder_prefix(state_dict) -> str:
    """The prefix of the Qwen3.5 language tower's keys, or the user-facing error when the file is not one."""
    if not isinstance(state_dict, dict) or len(state_dict) <= 16:
        raise ValueError(MISSING_TE)
    prefix = next((p for p in TE_PREFIXES if all(f"{p}{k}" in state_dict for k in TE_KEYS)), None)
    if prefix is None:
        raise ValueError(MISSING_TE)
    if text_encoder_width(state_dict, prefix) not in (TE_HIDDEN, *SMALLER_TE_HIDDEN):
        raise ValueError(WRONG_TE)
    return prefix


def text_encoder_width(state_dict, prefix: str) -> int:
    return shape_of(state_dict[f"{prefix}{TE_NORM}"])[0]


def prepare_text_encoder(state_dict: dict) -> dict:
    """The language tower under model.* (Qwen35TextModel's names), every other part of the file left out. Keys move
    out of the given dict, so the vision tower and the heads are not kept alive by it."""
    prefix = text_encoder_prefix(state_dict)
    keys = [k for k in state_dict if k.startswith(prefix) and not k.startswith(f"{prefix}visual.")]
    return {f"model.{k[len(prefix):]}": state_dict.pop(k) for k in keys}


def check_vae(state_dict) -> None:
    """The user-facing error when the file selected under VAE / Text Encoder is not the FLUX.2 autoencoder."""
    if not isinstance(state_dict, dict) or len(state_dict) <= 16:
        raise ValueError(MISSING_VAE)
    if VAE_KEY not in state_dict:
        raise ValueError(WRONG_VAE)
    shape = shape_of(state_dict[VAE_KEY])
    if len(shape) != 4 or shape[1] != VAE_LATENT_CHANNELS:
        raise ValueError(WRONG_VAE)


def clean_transformer_state_dict(state_dict) -> None:
    for key in [k for k in state_dict if k.endswith(DROPPED_SUFFIXES) or k in DROPPED_KEYS]:
        del state_dict[key]
