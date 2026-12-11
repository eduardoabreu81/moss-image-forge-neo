# MOSS-Image support for Forge Neo
# A "moss" UI preset, in whichever preset system the installed Forge Neo has:
#   - the preset registry (Forge Neo's presets rewrite): Forge ships its own "Moss-Image" preset, which the extension
#     leaves as it is (the user changes it in the Presets Editor); a registry without one gets the extension's, added
#     with register_arch from on_ui_settings, since Forge clears them before every UI build;
#   - before it: PresetArch gains a member and the preset's options are registered through Forge Neo's own
#     presets.register, so they match every other preset. Same mechanism as the FLUX 3 extension. Forge Neo 2.31+
#     already has the member (its built-in MOSS-Image support): the extension then reuses it.

from enum import Enum

from modules_forge import presets

PRESET = "moss"
NAME = "Moss-Image"  # the preset's name in the registry, as Forge names its own

# upstream's sampling settings, for the SFT and Base checkpoints alike: flow-matching Euler, 50 steps, CFG 3
SAMPLER = "Euler"
SCHEDULER = "MOSS"
FALLBACK_SCHEDULER = "Simple"
STEPS = 50
CFG = 3.0


def _add_enum_member(enum_cls: type[Enum], name: str) -> Enum:
    if name in enum_cls.__members__:
        return enum_cls[name]

    value = max(m.value for m in enum_cls) + 1
    member = object.__new__(enum_cls)
    member._name_ = name
    member._value_ = value
    member.__objclass__ = enum_cls
    member._sort_order_ = len(enum_cls._member_names_)

    # EnumType.__setattr__ refuses new members, so go through type
    type.__setattr__(enum_cls, name, member)
    enum_cls._member_map_[name] = member
    enum_cls._member_names_.append(name)
    enum_cls._value2member_map_[value] = member
    if hasattr(enum_cls, "_hashable_values_"):
        enum_cls._hashable_values_.append(value)
    return member


def _is_preset_option(key: str) -> bool:
    return key.startswith(f"{PRESET}_") or key.endswith(f"_{PRESET}")


def uses_registry() -> bool:
    """Whether this Forge Neo has the preset registry (register_arch) rather than the per-architecture tables."""
    return hasattr(presets, "register_arch")


def _scheduler() -> str:
    from modules import sd_schedulers

    # without the MOSS scheduler (it failed to register), Simple: the same shifted curve, not snapped
    return SCHEDULER if SCHEDULER in sd_schedulers.schedulers_map else FALLBACK_SCHEDULER


def preset() -> dict:
    """The preset for register_arch: the same values in txt2img, Hires. fix and img2img; a size of 0 keeps the one on
    screen, as in Forge's own presets."""
    first = {"sampler": SAMPLER, "scheduler": _scheduler(), "step": STEPS, "cfg": CFG, "width": 0, "height": 0,
             "batch_size": 1}
    hires = {"sampler": "Use same sampler", "scheduler": "Use same scheduler", "step": STEPS, "cfg": CFG,
             "width": 0, "height": 0}
    return {"name": NAME, "arch": PRESET, "t2i": first, "hr": hires, "i2i": dict(first)}


def _register_arch() -> None:
    try:
        if PRESET not in presets.PresetArch.choices():  # Forge's own Moss-Image, or registered this UI build
            presets.register_arch(PRESET, preset())
    except Exception as e:
        # the model still works: Euler, MOSS, 50 steps, CFG 3 by hand
        print(f"[MOSS-Image] could not add the {NAME} UI preset: {e}")


def hook() -> None:
    """With the preset registry, register the preset at every UI build. patches.register_callbacks calls this on every
    load of the extension's scripts, a UI reload included, since Forge clears the callbacks then."""
    if not uses_registry():
        return
    from modules import script_callbacks

    script_callbacks.on_ui_settings(_register_arch)


def register() -> None:
    """The per-architecture tables of a Forge Neo without the preset registry (with it, hook() does the work)."""
    if uses_registry():
        return
    arch = _add_enum_member(presets.PresetArch, PRESET)

    presets.SAMPLERS[arch] = SAMPLER
    presets.SCHEDULERS[arch] = _scheduler()
    presets.STEPS[arch] = STEPS
    presets.CFG[arch] = CFG

    from modules import shared

    templates: dict = {}
    presets.register(templates)
    for key, info in templates.items():
        if not _is_preset_option(key):
            continue
        if key not in shared.opts.data_labels:
            shared.opts.add_option(key, info)
        elif key.endswith("_scheduler"):
            # Forge Neo 2.31+ has a "moss" preset of its own, made for its built-in backend (Simple); the extension's
            # model takes the MOSS scheduler. Only the default changes: a value saved in Settings still wins
            shared.opts.data_labels[key].default = info.default
