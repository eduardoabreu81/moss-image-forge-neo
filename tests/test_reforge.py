# MOSS-Image support — reForge
# The layout prompt made whole on reForge (braces stripped by sd-dynamic-prompts, # colors cut as prompt comments),
# the MOSS schedule type in reForge's list and in ComfyUI's table, and the scripts kept out of the "not verified"
# notice. reForge's modules are stand-ins: the CPU tests run without it.

import dataclasses
import sys
import types
import unittest
from typing import Callable, NamedTuple

import torch

from forge_moss import reforge
from forge_moss.native import scheduler
from tests.test_layout import COMPACT, strip

# a layout with a palette's hex colors, as MOSS Layout writes them: Forge's prompt comments cut each line at the "#"
COLORS = '{"summary":{"meta":["poster"],"canvas":"single","caption":"A poster in red #D23A2F and blue #1F4E8C"},"items":[],"bbox_coord_space":"abs_centralized","bbox_format":"yxyx"}'


class TestRepair(unittest.TestCase):
    def test_braces_put_back(self):
        self.assertEqual(reforge.repair(COMPACT, strip(COMPACT)), COMPACT)

    def test_colors_cut_as_comments_taken_as_written(self):
        cut = COLORS.split("#", 1)[0]
        self.assertEqual(reforge.repair(COLORS, cut), COLORS)
        self.assertEqual(reforge.repair(COLORS, strip(cut)), COLORS)  # sd-dynamic-prompts too

    def test_colors_with_a_lora_in_the_prompt(self):
        # the 8-step LoRA on the line before the layout: Forge takes the tag out before the repair sees the prompt
        written = "<lora:moss_8step:1>\n" + COLORS
        processed = "\n" + COLORS.split("#", 1)[0]
        self.assertEqual(reforge.repair(written, processed).strip(), COLORS)

    def test_anything_else_left_alone(self):
        for written, processed in (("a red fox", "a red fox"), ("a {red|blue} fox", "a blue fox"), (None, "a fox"), (COMPACT, None)):
            self.assertEqual(reforge.repair(written, processed), processed)

    def test_prompts_of_the_batch_and_the_hires_fix(self):
        p = types.SimpleNamespace(prompt=COMPACT, prompts=[strip(COMPACT), strip(COMPACT)], hr_prompt=COLORS,
                                  hr_prompts=[COLORS.split("#", 1)[0]])
        same = p.prompts
        reforge.repair_prompts(p)
        self.assertIs(p.prompts, same, "the list reForge encodes is changed in place")
        self.assertEqual(p.prompts, [COMPACT, COMPACT])
        self.assertEqual(p.hr_prompts, [COLORS])

    def test_only_on_moss(self):
        model = lambda name: types.SimpleNamespace(family=types.SimpleNamespace(name=name))  # noqa: E731
        self.assertTrue(reforge.is_moss(types.SimpleNamespace(sd_model=model("MOSSImage"))))
        self.assertFalse(reforge.is_moss(types.SimpleNamespace(sd_model=model("Flux3"))))
        self.assertFalse(reforge.is_moss(types.SimpleNamespace(sd_model=None)))


class FakeReForge:
    """modules.sd_schedulers, modules.shared and comfy.samplers as reForge has them, put in sys.modules."""

    def __init__(self, hidden=()):
        @dataclasses.dataclass
        class Scheduler:
            name: str
            label: str
            function: Callable
            default_rho: float = -1
            need_inner_model: bool = False
            aliases: list = None

        class SchedulerHandler(NamedTuple):
            handler: Callable
            use_ms: bool = True

        simple = Scheduler("simple", "Simple", lambda *a, **k: None)
        self.sd_schedulers = types.SimpleNamespace(Scheduler=Scheduler, schedulers=[simple], schedulers_map={"simple": simple, "Simple": simple})
        self.samplers = types.SimpleNamespace(SchedulerHandler=SchedulerHandler, SCHEDULER_HANDLERS={"simple": None}, SCHEDULER_NAMES=["simple"])
        self.modules = {
            "modules": types.SimpleNamespace(sd_schedulers=self.sd_schedulers, shared=types.SimpleNamespace(opts=types.SimpleNamespace(hide_schedulers=list(hidden)))),
            "modules.sd_schedulers": self.sd_schedulers,
            "comfy": types.SimpleNamespace(samplers=self.samplers),
            "comfy.samplers": self.samplers,
        }
        self.modules["modules.shared"] = self.modules["modules"].shared

    def __enter__(self):
        self.saved = {name: sys.modules.get(name) for name in self.modules}
        sys.modules.update(self.modules)
        return self

    def __exit__(self, *exc):
        for name, module in self.saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class TestScheduler(unittest.TestCase):
    def test_registered_in_both_lists_once(self):
        with FakeReForge() as fake:
            reforge.register_scheduler()
            reforge.register_scheduler()  # a UI reload imports the script again
            self.assertEqual([x.label for x in fake.sd_schedulers.schedulers], ["Simple", "MOSS"])
            for key in ("moss", "MOSS", "MOSS-Image", "moss_image"):
                self.assertEqual(fake.sd_schedulers.schedulers_map[key].name, "moss")
            self.assertEqual(fake.samplers.SCHEDULER_NAMES, ["simple", "moss"])
            handler = fake.samplers.SCHEDULER_HANDLERS["moss"]
            self.assertTrue(handler.use_ms)
            # ComfyUI calls handler(model_sampling, steps): upstream's exact grid
            torch.testing.assert_close(handler.handler(object(), 8), scheduler.schedule(8), rtol=0, atol=0)

    def test_hidden_in_settings(self):
        with FakeReForge(hidden=["MOSS"]) as fake:
            reforge.register_scheduler()
            self.assertEqual([x.label for x in fake.sd_schedulers.schedulers], ["Simple"])
            self.assertIn("moss", fake.samplers.SCHEDULER_HANDLERS)  # still there for an API call that names it


class TestVerified(unittest.TestCase):
    def test_both_scripts_once(self):
        gate = types.SimpleNamespace(VERIFIED_THIRD_PARTY=(("cads*", "*"),))
        package = types.ModuleType("modules_forge")
        package.feature_gate = gate
        saved = {name: sys.modules.get(name) for name in ("modules_forge", "modules_forge.feature_gate")}
        sys.modules.update({"modules_forge": package, "modules_forge.feature_gate": gate})
        try:
            reforge.mark_verified()
            reforge.mark_verified()
        finally:
            for name, module in saved.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module
        self.assertEqual(gate.VERIFIED_THIRD_PARTY, (("cads*", "*"), ("moss-image", "*"), ("moss-image regional lora", "*")))


if __name__ == "__main__":
    unittest.main()
