# MOSS-Image support for Forge Neo
# Runtime hooks into Forge Neo's loader and sampler. Every hook hands anything that is not MOSS-Image to the original
# function untouched; Forge Neo itself stays unchanged. Follows the FLUX 3 extension's patches.py.

import functools
import logging

import torch
from backend import loader
from backend.nn import krea
from huggingface_guess import detection, model_list

from . import edit, encoder_adapter, model, settings, text_encoder
from .checkpoints import TE_HIDDEN, check_vae, clean_transformer_state_dict, text_encoder_prefix, text_encoder_width
from .engine import MossImageEngine
from .transformer import MossImageDiT

logger = logging.getLogger("forge_moss")

_applied = False


def _hook_detection() -> None:
    original = detection.detect_unet_config

    def detect_unet_config(state_dict, key_prefix, *args, **kwargs):
        # with "[MOSS-Image] Backend" on Forge built-in, the checkpoint is left to Forge Neo's own MOSS-Image guess
        dit_config = model.detect(state_dict, key_prefix) if settings.use_extension() else None
        if dit_config is not None:
            return dit_config
        return original(state_dict, key_prefix, *args, **kwargs)

    detection.detect_unet_config = detect_unet_config


def _hook_components() -> None:
    original = loader.load_huggingface_component

    # wraps leaves __wrapped__ behind, which inspect.getsource follows: the compat checks of the other extensions that
    # read Forge's loader source still reach it through this hook
    @functools.wraps(original)
    def load_huggingface_component(guess, component_name, lib_name, cls_name, repo_path, state_dict):
        if not isinstance(guess, model.MossImage):
            return original(guess, component_name, lib_name, cls_name, repo_path, state_dict)

        if cls_name == "MOSSImageTransformer2DModel":
            if isinstance(state_dict, dict):
                clean_transformer_state_dict(state_dict)
            # the Krea 2 branch is Forge's generic DiT load: dtype, quantization (INT8 ConvRot) and device handling;
            # it imports backend.nn.krea.SingleStreamDiT inside the function, so the swap routes the build to us
            original_krea = krea.SingleStreamDiT
            krea.SingleStreamDiT = MossImageDiT
            try:
                return original(guess, component_name, lib_name, "Krea2Transformer2DModel", repo_path, state_dict)
            finally:
                krea.SingleStreamDiT = original_krea
        if cls_name == text_encoder.LOADER_CLASS:
            return text_encoder.load(original, guess, component_name, lib_name, repo_path, state_dict)
        if cls_name == "AutoencoderKLFlux2":
            check_vae(state_dict)

        return original(guess, component_name, lib_name, cls_name, repo_path, state_dict)

    loader.load_huggingface_component = load_huggingface_component


def _hook_text_encoder_file() -> None:
    # Forge sorts the files selected under VAE / Text Encoder by their keys and knows no Qwen3.5: a Qwen3.5 file goes
    # where the MOSS-Image guess looks for its text encoder (model.clip_target), and a smaller Qwen3.5's MOSS encoder
    # adapter rides along with it under encoder_adapter.ADAPTER_PREFIX
    original = loader.replace_state_dict

    def replace_state_dict(sd, asd, *rest):
        # Forge Neo calls (sd, asd, guess, path), and (sd, asd, metadata, guess, path) once its GGUF update lands
        guess = rest[-2]
        if isinstance(guess, model.MossImage):
            prefix = f"{guess.text_encoder_key_prefix[0]}{model.TEXT_ENCODER}.transformer."
            adapter = f"{prefix}{encoder_adapter.ADAPTER_PREFIX}"
            if encoder_adapter.is_adapter(asd):
                for key in [k for k in sd if k.startswith(adapter)]:
                    del sd[key]
                sd.update({f"{adapter}{k}": v for k, v in asd.items()})
                return sd
            try:
                text_encoder_prefix(asd)
            except ValueError:
                pass
            else:
                for key in [k for k in sd if k.startswith(prefix) and not k.startswith(adapter)]:
                    del sd[key]
                sd.update({f"{prefix}{k}": v for k, v in asd.items()})
                return sd
        elif type(guess).__name__ == "MOSSImage" and _smaller_encoder_file(asd):
            # Forge Neo's own MOSS-Image takes only the 9B (its loader asserts the width)
            raise ValueError("[MOSS-Image] a smaller Qwen3.5 text encoder and its MOSS encoder adapter work with this "
                             "extension's backend: set Settings > MOSS-Image > [MOSS-Image] Backend to Extension")
        return original(sd, asd, *rest)

    loader.replace_state_dict = replace_state_dict


def _smaller_encoder_file(asd) -> bool:
    if encoder_adapter.is_adapter(asd):
        return True
    try:
        prefix = text_encoder_prefix(asd)
    except ValueError:
        return False
    return text_encoder_width(asd, prefix) != TE_HIDDEN


def _is_moss_image() -> bool:
    from modules import shared

    return bool(getattr(shared.sd_model, "is_moss_image", False))


def _hook_cond_concat() -> None:
    # Forge batches the positive and negative prompts together by repeating the shorter text up to a common length;
    # the MOSS-Image DiT attends to every text token, so a repeated prompt is a different prompt. Conditionings of
    # different lengths run separately instead (upstream encodes each sample at its own length)
    from backend.sampling.condition import ConditionCrossAttn

    original = ConditionCrossAttn.can_concat

    def can_concat(self, other):
        if self.cond.shape != other.cond.shape and _is_moss_image():
            return False
        return original(self, other)

    ConditionCrossAttn.can_concat = can_concat


def _hook_can_reference() -> None:
    # ImageStitch (Forge's built-in multi-image input) only encodes references for the models dynamic_args.can_reference
    # names; with the edit setting on, this one too
    from backend.args import dynamic_args

    original = getattr(dynamic_args, "can_reference", None)
    if original is None or getattr(original, "_moss_image", False):
        return

    def can_reference():
        return edit.enabled() or original()

    can_reference._moss_image = True
    dynamic_args.can_reference = can_reference


def _hook_prompt_comments() -> None:
    # a layout cut at its "#" comments (a palette's hex colors) by Forge's prompt comments or sd-dynamic-prompts: the
    # prompt as written instead (layout.recover_from_comments). Before Forge encodes the prompts, whichever backend
    # (this extension's or Forge Neo's own MOSS-Image) reads them
    from modules import processing

    from .layout import recover_from_comments

    def wrap(cls, name, attribute, source):
        original = getattr(cls, name, None)
        if original is None or getattr(original, "_moss_comments", False):
            return

        @functools.wraps(original)
        def method(self, *args, **kwargs):
            prompts = getattr(self, attribute, None)
            written = getattr(self, source, None)
            if isinstance(prompts, list) and prompts:
                sources = written if isinstance(written, list) else [written] * len(prompts)
                fixed = [recover_from_comments(sources[min(i, len(sources) - 1)], text) for i, text in enumerate(prompts)]
                if fixed != prompts:
                    setattr(self, attribute, fixed)
                    print("[MOSS-Image] layout taken as written: its # colors had been cut as prompt comments")
            return original(self, *args, **kwargs)

        method._moss_comments = True
        setattr(cls, name, method)

    wrap(processing.StableDiffusionProcessing, "setup_conds", "prompts", "prompt")
    wrap(processing.StableDiffusionProcessingTxt2Img, "calculate_hr_conds", "hr_prompts", "hr_prompt")


def register_callbacks() -> None:
    """Per script load: a UI reload clears script_callbacks and runs scripts/moss_image.py again."""
    from modules import script_callbacks

    script_callbacks.on_cfg_denoiser(edit.on_cfg_denoiser, name="moss_image_edit")
    try:
        from . import presets

        presets.hook()  # Forge Neo's preset registry
    except Exception as e:
        logger.warning(f"[MOSS-Image] could not add the moss UI preset: {e}")


def _register_scheduler() -> None:
    from modules import sd_schedulers, shared

    from . import scheduler as moss_scheduler

    if moss_scheduler.LABEL in sd_schedulers.schedulers_map:
        return
    entry = sd_schedulers.Scheduler(moss_scheduler.NAME, moss_scheduler.LABEL, moss_scheduler.sigmas,
                                    aliases=list(moss_scheduler.ALIASES))
    sd_schedulers.all_schedulers.append(entry)
    if entry.label not in shared.opts.hide_schedulers:
        sd_schedulers.schedulers.append(entry)
    sd_schedulers.schedulers_map.update({entry.name: entry, entry.label: entry,
                                         **{alias: entry for alias in (entry.aliases or [])}})


def apply() -> None:
    global _applied
    if _applied:
        return

    _hook_detection()
    if model.MossImage not in model_list.models:
        model_list.models.append(model.MossImage)
    if MossImageEngine not in loader.possible_models:
        loader.possible_models = (*loader.possible_models, MossImageEngine)
    _hook_components()
    _hook_text_encoder_file()
    _hook_cond_concat()
    _hook_can_reference()
    _hook_prompt_comments()
    try:
        _register_scheduler()
    except Exception as e:
        # the model still works: Simple gives the same shifted curve, without the training-grid snapping
        logger.warning(f"[MOSS-Image] could not add the MOSS scheduler: {e}")
    try:
        from . import settings

        settings.register()
    except Exception as e:
        # the DiT falls back to upstream's default, block 22
        logger.warning(f"[MOSS-Image] could not add its setting: {e}")
    try:
        edit.register_settings()
    except Exception as e:
        # txt2img and img2img still work; editing stays off
        logger.warning(f"[MOSS-Image] could not add the MOSS Image Edit settings: {e}")
    # Forge's built-in LoRA extension loads before this one; when it does not, the engine retries at model load
    from . import lora

    lora.install()
    try:
        from . import presets

        presets.register()
    except Exception as e:
        # the model still works: Euler, MOSS, 50 steps, CFG 3 by hand
        logger.warning(f"[MOSS-Image] could not add the moss UI preset: {e}")

    _applied = True
    print(f"[MOSS-Image] native backend enabled (torch {torch.__version__})")
