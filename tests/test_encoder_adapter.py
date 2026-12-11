# MOSS-Image support for Forge Neo
# A smaller Qwen3.5 with bakapotatolord's MOSS encoder adapter: the sizes against the real 4B, 2B and 0.8B INT8 files,
# the adapter's checks against its real header, the projection against the reference node's formula, and the pairing
# errors (headers in tests/fixtures/smaller_encoders.shapes.json.gz).

import gzip
import importlib
import json
import unittest
from pathlib import Path

import torch

from forge_moss.native import checkpoints, encoder_adapter, qwen35
from tests import forge_stubs

FIXTURES = Path(__file__).parent / "fixtures"
QUANT_SUFFIXES = (".comfy_quant", ".weight_scale", ".input_scale")
EMBEDDED_CONFIG = json.loads((Path(__file__).resolve().parents[1] / "forge_moss" / "native" / "huggingface" /
                              "moss-image" / "text_encoder" / "config.json").read_text())

with gzip.open(FIXTURES / "smaller_encoders.shapes.json.gz", "rt", encoding="utf-8") as _fh:
    HEADERS = json.load(_fh)
ENCODERS = {2560: "qwen3.5_4b_int8_convrot", 2048: "qwen3.5_2b_int8_convrot", 1024: "qwen3.5_0.8b_int8_convrot"}
ADAPTER_HEADER = HEADERS["moss_qwen35_4b_to_9b_1600_train"]


def adapter_tensors(width, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return {
        "weight": (torch.randn(width, 4096, generator=generator) * 0.02).half(),
        "mean_in": torch.randn(width, generator=generator),
        "std_in": torch.rand(width, generator=generator) + 0.5,
        "mean_out": torch.randn(4096, generator=generator),
        "std_out": torch.rand(4096, generator=generator) + 0.5,
    }


def reference_project(features, adapter):
    # bakapotatolord/moss-image-smaller-encoder nodes.project, without its checks
    features = features.to(device="cpu", dtype=torch.float32)
    result = ((features - adapter["mean_in"]) / adapter["std_in"]) @ adapter["weight"].float()
    return (result * adapter["std_out"] + adapter["mean_out"]).half().float()


class TestSizes(unittest.TestCase):
    def test_built_model_matches_each_file(self):
        for width, name in ENCODERS.items():
            with self.subTest(name):
                prepared = checkpoints.prepare_text_encoder(dict(HEADERS[name]))
                sizes = {"hidden_size": width, **encoder_adapter.SIZES[width]}
                with torch.device("meta"), forge_stubs.forge_operations():
                    model = qwen35.Qwen35TextModel({**EMBEDDED_CONFIG, **sizes})
                expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
                weights = {k: tuple(v["shape"]) for k, v in prepared.items() if not k.endswith(QUANT_SUFFIXES)}
                self.assertEqual(weights, expected)

    def test_files_are_taken_as_text_encoders(self):
        for width, name in ENCODERS.items():
            prefix = checkpoints.text_encoder_prefix(HEADERS[name])
            self.assertEqual(checkpoints.text_encoder_width(HEADERS[name], prefix), width)

    def test_other_widths_are_refused(self):
        header = dict(HEADERS[ENCODERS[2560]])
        header["model.language_model.norm.weight"] = {"dtype": "BF16", "shape": [3072]}
        with self.assertRaisesRegex(ValueError, "another size"):
            checkpoints.prepare_text_encoder(header)


class TestAdapter(unittest.TestCase):
    def test_real_adapter_is_recognized(self):
        self.assertTrue(encoder_adapter.is_adapter(ADAPTER_HEADER))
        self.assertEqual(encoder_adapter.adapter_width(ADAPTER_HEADER), 2560)
        for width in ENCODERS:
            self.assertTrue(encoder_adapter.is_adapter(adapter_tensors(width)))

    def test_other_files_are_not_adapters(self):
        self.assertFalse(encoder_adapter.is_adapter(HEADERS[ENCODERS[2560]]))
        self.assertFalse(encoder_adapter.is_adapter({**ADAPTER_HEADER, "extra": {"shape": [1]}}))
        wrong = dict(ADAPTER_HEADER, weight={"dtype": "F16", "shape": [2560, 3072]})
        self.assertFalse(encoder_adapter.is_adapter(wrong))
        wrong = dict(ADAPTER_HEADER, weight={"dtype": "F16", "shape": [4096, 4096]})
        self.assertFalse(encoder_adapter.is_adapter(wrong))
        self.assertFalse(encoder_adapter.is_adapter(dict(ADAPTER_HEADER, std_in={"shape": [2048]})))

    def test_projection_matches_the_reference_node(self):
        adapter = adapter_tensors(2048, seed=3)
        features = torch.randn(1, 37, 2048, generator=torch.Generator().manual_seed(4))
        got = encoder_adapter.project(features, encoder_adapter.validate(adapter))
        self.assertEqual(got.shape, (1, 37, 4096))
        torch.testing.assert_close(got, reference_project(features, adapter), rtol=0, atol=2e-3)

    def test_bad_values_are_refused(self):
        adapter = adapter_tensors(1024)
        adapter["std_out"][5] = 0
        with self.assertRaisesRegex(ValueError, "not positive"):
            encoder_adapter.validate(adapter)
        adapter = adapter_tensors(1024)
        adapter["mean_in"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "not finite"):
            encoder_adapter.validate(adapter)

    def test_pairing(self):
        encoder_adapter.check_pair(4096, None)
        encoder_adapter.check_pair(2560, ADAPTER_HEADER)
        with self.assertRaisesRegex(ValueError, "moss_qwen35_4b_to_9b_1600_train"):
            encoder_adapter.check_pair(2560, None)
        with self.assertRaisesRegex(ValueError, "moss_qwen35_08b_to_9b_1600_train"):
            encoder_adapter.check_pair(1024, None)
        with self.assertRaisesRegex(ValueError, "made for Qwen3.5 4B, and the text encoder is Qwen3.5 2B"):
            encoder_adapter.check_pair(2048, ADAPTER_HEADER)
        with self.assertRaisesRegex(ValueError, "9B text encoder needs none"):
            encoder_adapter.check_pair(4096, ADAPTER_HEADER)


class TestLoad(unittest.TestCase):
    def setUp(self):
        self.qwen3_8b = object()
        llama = forge_stubs.module("backend.nn.llm.llama", Qwen3_8B=self.qwen3_8b)
        llm = forge_stubs.module("backend.nn.llm", llama=llama)
        nn = forge_stubs.module("backend.nn", llm=llm)
        self.llama = llama
        self.ctx = forge_stubs.installed({"backend": forge_stubs.module("backend", nn=nn), "backend.nn": nn,
                                          "backend.nn.llm": llm, "backend.nn.llm.llama": llama})
        self.ctx.__enter__()
        self.text_encoder = importlib.import_module("forge_moss.native.text_encoder")

    def tearDown(self):
        self.ctx.__exit__(None, None, None)

    def selection(self, width, adapter=True):
        # the state dict Forge hands the loader: the text encoder's file and, under ADAPTER_PREFIX, the adapter's
        state_dict = dict(HEADERS[ENCODERS[width]])
        if adapter:
            state_dict.update({f"{encoder_adapter.ADAPTER_PREFIX}{k}": v for k, v in adapter_tensors(width).items()})
        return state_dict

    def test_smaller_encoder_is_built_with_its_sizes_and_adapter(self):
        seen = {}

        def loader(guess, component_name, lib_name, cls_name, repo_path, state_dict):
            with torch.device("meta"), forge_stubs.forge_operations():
                seen["model"] = self.llama.Qwen3_8B(EMBEDDED_CONFIG)
            seen["keys"] = set(state_dict)
            return "model"

        for width in ENCODERS:
            with self.subTest(width):
                self.assertEqual(self.text_encoder.load(loader, None, "text_encoder", "transformers", "repo",
                                                        self.selection(width)), "model")
                model = seen["model"]
                self.assertEqual(model.model.norm.weight.shape, (width,))
                self.assertEqual(model.num_layers, encoder_adapter.SIZES[width]["num_hidden_layers"])
                self.assertEqual(model.projection["weight"].dtype, torch.float32)
                self.assertEqual(model.projection["weight"].shape, (width, 4096))
                self.assertFalse(any("adapter" in k or k == "weight" for k in seen["keys"]))
                self.assertFalse(any("projection" in k for k in model.state_dict()))
                self.assertIs(self.llama.Qwen3_8B, self.qwen3_8b)

    def test_smaller_encoder_output_is_projected(self):
        torch.manual_seed(0)
        tiny = {"vocab_size": 50, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 4,
                "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "linear_num_key_heads": 2,
                "linear_num_value_heads": 2, "linear_key_head_dim": 8, "linear_value_head_dim": 8}
        adapter = encoder_adapter.validate(adapter_tensors(32))
        with forge_stubs.forge_operations():
            plain = qwen35.Qwen35TextModel(tiny).eval()
            projected = qwen35.Qwen35TextModel(tiny, projection=adapter).eval()
        # the layers leave their weights uninitialized, as Forge's do (a checkpoint fills them): fill them here, or
        # the memory an earlier test freed can hold NaN and the comparison fails
        with torch.no_grad():
            for parameter in plain.parameters():
                parameter.normal_(0.0, 0.02)
        projected.load_state_dict(plain.state_dict())
        ids = torch.tensor([[1, 5, 9, 2]])
        with torch.no_grad():
            hidden, _ = plain(ids)
            out, _ = projected(ids)
        self.assertEqual(out.shape, (1, 4, 4096))
        torch.testing.assert_close(out, encoder_adapter.project(hidden, adapter))

    def test_missing_or_wrong_adapter_stops_before_loading(self):
        def loader(*args):
            raise AssertionError("must not load")

        with self.assertRaisesRegex(ValueError, "needs its MOSS encoder adapter"):
            self.text_encoder.load(loader, None, "text_encoder", "transformers", "repo",
                                   self.selection(2560, adapter=False))
        state_dict = self.selection(2048, adapter=False)
        state_dict.update({f"{encoder_adapter.ADAPTER_PREFIX}{k}": v for k, v in adapter_tensors(2560).items()})
        with self.assertRaisesRegex(ValueError, "made for Qwen3.5 4B"):
            self.text_encoder.load(loader, None, "text_encoder", "transformers", "repo", state_dict)
        self.assertIs(self.llama.Qwen3_8B, self.qwen3_8b)

    def test_9b_with_an_adapter_says_so(self):
        def loader(*args):
            raise AssertionError("must not load")

        state_dict = json.loads((FIXTURES / "qwen3.5_9b_int8_convrot.shapes.json").read_text())
        state_dict.update({f"{encoder_adapter.ADAPTER_PREFIX}{k}": v for k, v in adapter_tensors(2560).items()})
        with self.assertRaisesRegex(ValueError, "needs none"):
            self.text_encoder.load(loader, None, "text_encoder", "transformers", "repo", state_dict)


if __name__ == "__main__":
    unittest.main()
