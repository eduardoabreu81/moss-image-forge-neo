# MOSS-Image support for Forge Neo
# The loader hook stops a VAE that is not the FLUX.2 autoencoder with a message that names the right file, before
# Forge's FLUX.2 branch fails on it with a KeyError. Headers of real files: FLUX.2 (full and small decoder), FLUX.1's
# ae and a Qwen-Image / Wan VAE as Anima uses it.

import json
import unittest
from pathlib import Path

from forge_moss.native import checkpoints

HEADERS = json.loads((Path(__file__).parent / "fixtures" / "vae_headers.shapes.json").read_text(encoding="utf-8"))


class TestCheckVae(unittest.TestCase):
    def test_the_flux2_autoencoders_pass(self):
        for name in ("flux2-vae", "flux2-vae_small"):
            with self.subTest(name):
                checkpoints.check_vae(HEADERS[name])

    def test_another_autoencoder_is_named_as_the_wrong_one(self):
        for name in ("flux1-ae", "qwen-image-anima"):
            with self.subTest(name), self.assertRaises(ValueError) as caught:
                checkpoints.check_vae(HEADERS[name])
            self.assertEqual(str(caught.exception), checkpoints.WRONG_VAE)

    def test_no_autoencoder_selected(self):
        for state_dict in (None, {}, {"decoder.conv_in.weight": {"shape": [512, 32, 3, 3]}}):
            with self.subTest(state_dict), self.assertRaises(ValueError) as caught:
                checkpoints.check_vae(state_dict)
            self.assertEqual(str(caught.exception), checkpoints.MISSING_VAE)


if __name__ == "__main__":
    unittest.main()
