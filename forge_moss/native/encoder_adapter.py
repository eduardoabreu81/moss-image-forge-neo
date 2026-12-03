# MOSS-Image support for Forge Neo
# A smaller Qwen3.5 (4B, 2B or 0.8B) in place of the 9B text encoder, through bakapotatolord's projection adapter
# (github.com/bakapotatolord/moss-image-smaller-encoder, format potatoforge_moss_encoder_projection_v1): a ridge
# regression fitted from the smaller model's last normed hidden state to the 9B's, per token. The prompt template,
# the tokenizer and the DiT stay the same; only the 2560, 2048 or 1024 features of each token become 4096.
#
# Both files are picked under VAE / Text Encoder; the adapter rides along with the text encoder's state dict under
# ADAPTER_PREFIX and is taken out before the model is built. No Forge imports: the CPU tests run it on real headers.

import torch

from .checkpoints import shape_of

FORMAT = "potatoforge_moss_encoder_projection_v1"
ADAPTER_PREFIX = "moss_adapter."
TEXT_DIM = 4096
ADAPTER_KEYS = ("weight", "mean_in", "std_in", "mean_out", "std_out")

# the Qwen3.5 text configurations the adapters are made for (the text_config of Qwen/Qwen3.5-{4B,2B,0.8B}), by hidden
# size; everything else (vocabulary, heads of 256, partial RoPE, Gated DeltaNet key/value widths of 128, a full
# attention layer every 4) is the 9B's
SIZES = {
    2560: {"name": "4B", "intermediate_size": 9216, "num_hidden_layers": 32, "num_attention_heads": 16,
           "num_key_value_heads": 4, "linear_num_key_heads": 16, "linear_num_value_heads": 32},
    2048: {"name": "2B", "intermediate_size": 6144, "num_hidden_layers": 24, "num_attention_heads": 8,
           "num_key_value_heads": 2, "linear_num_key_heads": 16, "linear_num_value_heads": 16},
    1024: {"name": "0.8B", "intermediate_size": 3584, "num_hidden_layers": 24, "num_attention_heads": 8,
           "num_key_value_heads": 2, "linear_num_key_heads": 16, "linear_num_value_heads": 16},
}

NEEDS_ADAPTER = ("The Qwen3.5 {name} text encoder needs its MOSS encoder adapter: select "
                 "moss_qwen35_{file}_to_9b_1600_train.safetensors under VAE / Text Encoder too")
WRONG_ADAPTER = ("The MOSS encoder adapter selected under VAE / Text Encoder is made for Qwen3.5 {adapter}, and the "
                 "text encoder is Qwen3.5 {encoder}: select the adapter made for {encoder}")
NOT_FOR_9B = ("The MOSS encoder adapter is for a smaller Qwen3.5 (it is made for {adapter}); the 9B text encoder "
              "needs none: take the adapter out of VAE / Text Encoder")


def size_name(width: int) -> str:
    return "9B" if width == TEXT_DIM else SIZES[width]["name"]


def is_adapter(state_dict) -> bool:
    """A MOSS encoder projection adapter: its five tensors, nothing else, a known width to 4096."""
    if not isinstance(state_dict, dict) or set(state_dict) != set(ADAPTER_KEYS):
        return False
    try:
        width, out = shape_of(state_dict["weight"])
    except (TypeError, ValueError):
        return False
    expected = {"mean_in": (width,), "std_in": (width,), "mean_out": (TEXT_DIM,), "std_out": (TEXT_DIM,)}
    return (out == TEXT_DIM and width in SIZES
            and all(tuple(shape_of(state_dict[k])) == shape for k, shape in expected.items()))


def adapter_width(adapter: dict) -> int:
    return shape_of(adapter["weight"])[0]


def take_adapter(state_dict: dict) -> dict | None:
    """The adapter's tensors, moved out of the text encoder's state dict, or None when none was selected."""
    keys = [k for k in state_dict if k.startswith(ADAPTER_PREFIX)]
    if not keys:
        return None
    return {k[len(ADAPTER_PREFIX):]: state_dict.pop(k) for k in keys}


def check_pair(width: int, adapter: dict | None) -> None:
    """The user-facing error when the text encoder and the adapter do not go together."""
    if adapter is None:
        if width != TEXT_DIM:
            name = SIZES[width]["name"]
            raise ValueError(NEEDS_ADAPTER.format(name=name, file=name.lower().replace(".", "")))
        return
    made_for = size_name(adapter_width(adapter))
    if width == TEXT_DIM:
        raise ValueError(NOT_FOR_9B.format(adapter=made_for))
    if adapter_width(adapter) != width:
        raise ValueError(WRONG_ADAPTER.format(adapter=made_for, encoder=size_name(width)))


def validate(adapter: dict) -> dict:
    """The adapter's tensors in float32, refused when they are not finite or a deviation is not positive."""
    tensors = {k: adapter[k].float() for k in ADAPTER_KEYS}
    if not all(bool(torch.isfinite(t).all()) for t in tensors.values()):
        raise ValueError("The MOSS encoder adapter has values that are not finite: download it again")
    if not all(bool((tensors[k] > 0).all()) for k in ("std_in", "std_out")):
        raise ValueError("The MOSS encoder adapter has standard deviations that are not positive: download it again")
    return tensors


def project(features: torch.Tensor, adapter: dict) -> torch.Tensor:
    """(..., width) last normed hidden states of the smaller Qwen3.5 -> (..., 4096) as the 9B gives them, in float32
    with the fp16 rounding of the adapter's reference node (nodes.project)."""
    weight = adapter["weight"]
    tensors = {k: v.to(device=features.device, dtype=torch.float32) for k, v in adapter.items()}
    if features.shape[-1] != weight.shape[0]:
        raise ValueError(f"the MOSS encoder adapter takes {weight.shape[0]} features per token, not "
                         f"{features.shape[-1]}")
    x = (features.float() - tensors["mean_in"]) / tensors["std_in"]
    return ((x @ tensors["weight"]) * tensors["std_out"] + tensors["mean_out"]).half().float()
