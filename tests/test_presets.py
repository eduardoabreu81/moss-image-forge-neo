# MOSS-Image support for Forge Neo
# The moss UI preset in both preset systems of Forge Neo: the registry (register_arch, from on_ui_settings) and the
# older per-architecture tables (PresetArch member + presets.register).

import enum
import importlib
import types
import unittest

from tests.forge_stubs import installed, module

SAMPLING = {"sampler", "scheduler", "step", "cfg", "width", "height", "batch_size", "dcfg", "shift"}


def schedulers(*names):
    return module("modules.sd_schedulers", schedulers_map={n: object() for n in names})


def registry(builtin=("sd", "klein")):
    registered = {}

    class PresetArch:
        @staticmethod
        def choices():
            return list(builtin) + list(registered)

    def register_arch(arch, preset):
        assert arch not in PresetArch.choices()
        registered[arch] = preset

    return module("modules_forge.presets", PresetArch=PresetArch, register_arch=register_arch), registered


def callbacks():
    added = []
    return module("modules.script_callbacks", on_ui_settings=added.append), added


class TestRegistry(unittest.TestCase):
    def stubs(self, presets_module, *scheduler_names):
        script_callbacks, added = callbacks()
        stubs = {"modules": module("modules"), "modules_forge": module("modules_forge"),
                 "modules_forge.presets": presets_module, "modules.sd_schedulers": schedulers(*scheduler_names),
                 "modules.script_callbacks": script_callbacks}
        return stubs, added

    def test_registers_at_ui_settings(self):
        presets_module, registered = registry()
        stubs, added = self.stubs(presets_module, "MOSS")
        with installed(stubs):
            presets = importlib.import_module("forge_moss.native.presets")
            self.assertTrue(presets.uses_registry())
            presets.register()  # the tables' path does nothing here
            self.assertEqual(registered, {})
            presets.hook()
            self.assertEqual(len(added), 1)
            added[0]()
            added[0]()  # a second UI build in the same run: already there, no error
        preset = registered["moss"]
        self.assertEqual((preset["name"], preset["arch"]), ("Moss-Image", "moss"))
        self.assertEqual((preset["t2i"]["sampler"], preset["t2i"]["scheduler"], preset["t2i"]["step"],
                          preset["t2i"]["cfg"]), ("Euler", "MOSS", 50, 3.0))
        self.assertEqual(preset["hr"]["sampler"], "Use same sampler")
        for part in ("t2i", "hr", "i2i"):
            self.assertLessEqual(set(preset[part]), SAMPLING)
            self.assertEqual((preset[part]["width"], preset[part]["height"]), (0, 0))

    def test_falls_back_to_simple(self):
        presets_module, registered = registry()
        stubs, added = self.stubs(presets_module)
        with installed(stubs):
            presets = importlib.import_module("forge_moss.native.presets")
            presets.hook()
            added[0]()
        self.assertEqual(registered["moss"]["t2i"]["scheduler"], "Simple")

    def test_leaves_forge_moss_image_alone(self):
        presets_module, registered = registry(builtin=("sd", "moss"))
        stubs, added = self.stubs(presets_module, "MOSS")
        with installed(stubs):
            presets = importlib.import_module("forge_moss.native.presets")
            presets.hook()
            added[0]()
        self.assertEqual(registered, {})


class TestTables(unittest.TestCase):
    def test_adds_member_and_options(self):
        PresetArch = enum.Enum("PresetArch", {"sd": 1, "klein": 2})
        tables = {name: {} for name in ("SAMPLERS", "SCHEDULERS", "STEPS", "CFG")}

        def register(templates):
            for arch in PresetArch:
                templates[f"{arch.name}_t2i_step"] = types.SimpleNamespace(default=tables["STEPS"].get(arch, 20))
                templates[f"forge_checkpoint_{arch.name}"] = types.SimpleNamespace(default=None)

        added = {}
        opts = types.SimpleNamespace(data_labels={}, add_option=added.__setitem__)
        stubs = {"modules": module("modules"), "modules_forge": module("modules_forge"),
                 "modules_forge.presets": module("modules_forge.presets", PresetArch=PresetArch, register=register,
                                                 **tables),
                 "modules.sd_schedulers": schedulers("MOSS"), "modules.shared": module("modules.shared", opts=opts)}
        with installed(stubs):
            presets = importlib.import_module("forge_moss.native.presets")
            self.assertFalse(presets.uses_registry())
            presets.hook()  # nothing to hook without the registry
            presets.register()
        self.assertIn("moss", PresetArch.__members__)
        self.assertEqual(tables["SCHEDULERS"][PresetArch["moss"]], "MOSS")
        self.assertEqual(sorted(added), ["forge_checkpoint_moss", "moss_t2i_step"])
        self.assertEqual(added["moss_t2i_step"].default, 50)


if __name__ == "__main__":
    unittest.main()
