"""Verify the app uses the bundled Stage 2 weights and falls back to models/ if absent."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src import app


class AppCheckpointSelectionTest(unittest.TestCase):
    def test_bundled_weights_file_is_preferred(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            bundled = root / "ecosort_stage2_best.pt"
            bundled.touch()
            model_dir = root / "models"
            stage2_checkpoint = (
                model_dir / "resnet18_cbam_stage2" / "resnet18_cbam_best_model.pt"
            )
            stage2_checkpoint.parent.mkdir(parents=True)
            stage2_checkpoint.touch()

            with (
                patch.object(app, "BUNDLED_WEIGHTS_PATH", bundled),
                patch.object(app, "MODEL_DIR", model_dir),
            ):
                self.assertEqual(app.find_checkpoint(), bundled)

    def test_fallback_prefers_stage_2_over_stage_1_when_bundled_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            missing_bundled = root / "missing.pt"
            model_dir = root / "models"
            stage1_checkpoint = (
                model_dir / "resnet18_cbam_stage1" / "resnet18_cbam_best_model.pt"
            )
            stage2_checkpoint = (
                model_dir / "resnet18_cbam_stage2" / "resnet18_cbam_best_model.pth"
            )
            stage1_checkpoint.parent.mkdir(parents=True)
            stage2_checkpoint.parent.mkdir(parents=True)
            stage1_checkpoint.touch()
            stage2_checkpoint.touch()

            with (
                patch.object(app, "BUNDLED_WEIGHTS_PATH", missing_bundled),
                patch.object(app, "MODEL_DIR", model_dir),
            ):
                self.assertEqual(app.find_checkpoint(), stage2_checkpoint)

    def test_bundled_weights_exist_in_repo(self) -> None:
        self.assertTrue(
            app.BUNDLED_WEIGHTS_PATH.is_file(),
            f"Missing bundled weights: {app.BUNDLED_WEIGHTS_PATH}",
        )


if __name__ == "__main__":
    unittest.main()
