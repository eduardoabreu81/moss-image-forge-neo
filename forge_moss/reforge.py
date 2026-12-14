# MOSS-Image support — reForge (Panchovix)
# reForge loads and samples MOSS-Image itself, on ComfyUI's code (comfy/ldm/moss_image, its Qwen3.5 text encoder),
# with LoRAs, Skip Layer Guidance and MOSS Image Edit references. What it lacks, and this module adds:
#   - the layout prompt kept whole: sd-dynamic-prompts strips its braces and Forge's prompt comments cut a palette's
#     "#" colors (forge_moss/native/layout.py), which Forge Neo repairs before encoding and reForge has no place for;
#   - the "MOSS" schedule type, upstream's exact sigma grid (forge_moss/native/scheduler.py), which the 4-step LoRA
#     was trained on: reForge's schedule types are ComfyUI's, and none of them snaps to the training sigmas.
#   - LoRAs kept in their layout boxes: a <lora:...> tag inside one item of a layout acts only inside its box and on
#     its words (forge_moss/native/regional_lora.py, whose reForge backend wraps ComfyUI's MOSS-Image DiT).
# All in memory, before any model loads; no reForge file is edited.

TAG = "[MOSS-Image]"
FAMILY = "MOSSImage"
SCRIPT_TITLE = "MOSS-Image"  # the title of the extension's script on reForge, as reForge lists it
SCRIPT_TITLES = (SCRIPT_TITLE, "MOSS-Image Regional LoRA")


def available() -> bool:
    """True on reForge: its family hints and ComfyUI's MOSS-Image model import."""
    try:
        import comfy.ldm.moss_image.model  # noqa: F401
        import modules_forge.family_hints  # noqa: F401
    except Exception:
        return False
    return True


def check() -> list[str]:
    problems = []
    try:
        from modules_forge import family_hints

        if FAMILY not in (getattr(family_hints, "HINTS", None) or {}):
            problems.append(f"reForge has no {FAMILY} family")
        import comfy.samplers

        if not isinstance(getattr(comfy.samplers, "SCHEDULER_HANDLERS", None), dict) or not hasattr(comfy.samplers, "SchedulerHandler"):
            problems.append("comfy.samplers has no SCHEDULER_HANDLERS / SchedulerHandler")
        from modules import sd_schedulers

        if not hasattr(sd_schedulers, "Scheduler") or not isinstance(getattr(sd_schedulers, "schedulers_map", None), dict):
            problems.append("modules.sd_schedulers has no Scheduler / schedulers_map")
    except Exception as e:
        problems.append(f"{type(e).__name__}: {e}")
    return problems


def report(problems: list[str]) -> None:
    print(f"{TAG} reForge is missing what the extension needs, so it stays disabled (reForge is unchanged):")
    for problem in problems:
        print(f"    - {problem}")


# --- the MOSS schedule type ------------------------------------------------------------------------------------------

def _moss_sigmas(model_sampling, steps):
    """ComfyUI's scheduler call (model_sampling, steps): upstream's grid does not depend on the model's sampling."""
    from .native import scheduler

    return scheduler.schedule(int(steps))


def register_scheduler() -> None:
    """MOSS in the Schedule type list (reForge's own list) and in ComfyUI's table, which reForge's native sampling reads
    (native_pipeline.schedulers keeps only the types ComfyUI has)."""
    import comfy.samplers
    from modules import sd_schedulers, shared

    from .native import scheduler

    comfy.samplers.SCHEDULER_HANDLERS.setdefault(scheduler.NAME, comfy.samplers.SchedulerHandler(_moss_sigmas))
    if scheduler.NAME not in comfy.samplers.SCHEDULER_NAMES:
        comfy.samplers.SCHEDULER_NAMES.append(scheduler.NAME)
    if scheduler.LABEL in sd_schedulers.schedulers_map:
        return  # a UI reload imports the script again
    entry = sd_schedulers.Scheduler(scheduler.NAME, scheduler.LABEL, scheduler.sigmas, aliases=list(scheduler.ALIASES))
    sd_schedulers.schedulers.append(entry)
    every = getattr(sd_schedulers, "all_schedulers", None)
    if isinstance(every, list) and entry not in every:
        every.append(entry)
    hidden = getattr(getattr(shared, "opts", None), "hide_schedulers", None) or []
    if entry.label in hidden and entry in sd_schedulers.schedulers:
        sd_schedulers.schedulers.remove(entry)
    sd_schedulers.schedulers_map.update({entry.name: entry, entry.label: entry, **{alias: entry for alias in entry.aliases}})


# --- the layout prompt ---------------------------------------------------------------------------------------------

def repair(written, processed):
    """The prompt the model gets: the layout as written when only its "#" comments (and braces) were taken out of it,
    else processed with its braces put back; anything that is no layout stays as it came."""
    from .native.layout import recover_from_comments, restore_layout_json

    if not isinstance(processed, str):
        return processed
    return restore_layout_json(recover_from_comments(written, processed))


def repair_prompts(p) -> None:
    """Every prompt of this batch, first pass and hires fix, made whole again in place (the lists reForge encodes)."""
    for attribute, source in (("prompts", "prompt"), ("hr_prompts", "hr_prompt")):
        prompts = getattr(p, attribute, None)
        if not isinstance(prompts, list) or not prompts:
            continue
        written = getattr(p, source, None)
        sources = written if isinstance(written, list) else [written] * len(prompts)
        fixed = [repair(sources[min(i, len(sources) - 1)] if sources else None, text) for i, text in enumerate(prompts)]
        if fixed != prompts:
            prompts[:] = fixed


def is_moss(p) -> bool:
    return getattr(getattr(getattr(p, "sd_model", None), "family", None), "name", None) == FAMILY


def mark_verified() -> None:
    """The extension's scripts in reForge's list of verified third-party scripts, for every family: they act on
    MOSS-Image only, so reForge's "not verified with third-party scripts" notice need not name them."""
    try:
        from modules_forge import feature_gate
    except Exception:
        return
    entries = tuple(getattr(feature_gate, "VERIFIED_THIRD_PARTY", None) or ())
    for title in SCRIPT_TITLES:
        pattern = title.lower()
        if all(entry[0] != pattern for entry in entries):
            entries += ((pattern, "*"),)
    feature_gate.VERIFIED_THIRD_PARTY = entries


def register_settings() -> None:
    """Settings > Stable Diffusion > MOSS-Image: the LoRAs kept in their layout boxes (regional_lora.py)."""
    from modules import script_callbacks

    from .native import settings

    script_callbacks.on_ui_settings(lambda: settings.register(regional_only=True))


def apply() -> None:
    mark_verified()
    register_scheduler()
    register_settings()
    print(f"{TAG} reForge: the MOSS schedule type, layout prompts kept whole with sd-dynamic-prompts and # colors, "
          "and LoRAs kept in their layout boxes")
