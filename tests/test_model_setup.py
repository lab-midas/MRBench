"""Offline checks for the model installer and the normal experiment YAML reader."""

from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cmrbench.experiment.config import ExperimentConfig
from scripts import setup_models as setup


class ModelSetupTests(unittest.TestCase):
    def test_asset_is_verified_before_replacement_and_reused(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            target = folder / "weights"
            target.write_bytes(b"verified")
            digest = setup.sha256(target)
            with patch.object(
                setup, "urlopen", side_effect=AssertionError("unexpected network")
            ):
                self.assertEqual(
                    setup.asset("public/model", "rev", "weights", digest, folder),
                    target,
                )
            target.write_bytes(b"old")
            with patch.object(setup, "urlopen", return_value=BytesIO(b"incomplete")):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    setup.asset("public/model", "rev", "weights", digest, folder)
            self.assertEqual(target.read_bytes(), b"old")
            with patch.object(setup, "urlopen", return_value=BytesIO(b"verified")):
                setup.asset("public/model", "rev", "weights", digest, folder)
            self.assertEqual(setup.sha256(target), digest)

    def test_generated_sdum_profiles_use_persistent_absolute_model_references(self):
        with tempfile.TemporaryDirectory(prefix="setup with spaces ") as work:
            root = Path(work)
            for variant in ("small", "base", "large"):
                paths = {"checkpoint": str(root / f"{variant}.pt")}
                setup.write_profile(
                    root,
                    "sdum",
                    variant,
                    root / "sdum/bin/python",
                    root / "core/bin/python",
                    paths,
                )
                profile = root / ("sdum-" + variant)
                user_config = root / "user.yaml"
                user_config.write_bytes((profile / "cine.yaml").read_bytes())
                config = ExperimentConfig.load(user_config)
                self.assertEqual(config.model.parameters["variant"], variant)
                self.assertEqual(
                    config.model.parameters["checkpoint"], paths["checkpoint"]
                )
                self.assertEqual(config.output.root, "outputs/cine_sdum-" + variant)
                self.assertIn(
                    "CMRBENCH_SDUM_PYTHON", (profile / "activate.sh").read_text()
                )

    def test_cardiomm_public_setup_and_authorized_path(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            python = root / "model/bin/python"
            evaluator = root / "core/bin/python"
            setup.write_profile(root, "cardiomm", "base", python, evaluator, {})
            profile = root / "cardiomm"
            self.assertFalse((profile / "cine.yaml").exists())
            local = str(root / "private" / "epochbest.ckpt")
            setup.write_profile(
                root, "cardiomm", "base", python, evaluator, {"checkpoint": local}
            )
            self.assertEqual(
                ExperimentConfig.load(profile / "cine.yaml").model.parameters[
                    "checkpoint"
                ],
                local,
            )
            self.assertNotIn(local, (profile / "activate.sh").read_text())
            self.assertFalse((profile / "epochbest.ckpt").exists())
