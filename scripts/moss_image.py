# MOSS-Image support for Forge Neo (and reForge)
# Entry point: Forge Neo imports every scripts/*.py at startup, before the UI and before any model loads, which is
# when the model gets registered in the checkpoint list. Everything runs in the module scope; any failure leaves
# Forge Neo unchanged and says so in the console.
# On reForge (Panchovix), which loads MOSS-Image itself on ComfyUI's code, the extension adds the MOSS schedule type
# and the layout prompt repair only (forge_moss/reforge.py).

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ENABLED = False
REFORGE = False
HOST = "Forge Neo"

try:
    from forge_moss import reforge

    if reforge.available():
        HOST = "reForge"
        _problems = reforge.check()
        if _problems:
            reforge.report(_problems)
        else:
            reforge.apply()
            ENABLED = REFORGE = True
    else:
        from forge_moss.native import compat

        _problems = compat.check()
        if _problems:
            compat.report(_problems)
        else:
            from forge_moss.native import patches

            patches.apply()
            patches.register_callbacks()
            ENABLED = True
except Exception:
    print(f"[MOSS-Image] failed to enable, {HOST} is unchanged:")
    traceback.print_exc()

if REFORGE:
    from modules import scripts

    class MossLayout(scripts.Script):
        """reForge: the layout prompt made whole after sd-dynamic-prompts and Forge's prompt comments have run, and
        before the prompts are encoded."""

        def title(self):
            return reforge.SCRIPT_TITLE

        def show(self, is_img2img):
            return scripts.AlwaysVisible

        def ui(self, is_img2img):
            return []

        def process_batch(self, p, *args, **kwargs):
            if reforge.is_moss(p):
                reforge.repair_prompts(p)
