"""Verify the app selects stage 2 checkpoints before stage 1 checkpoints."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src import app


class AppCheckpointSelectionTest(unittest.TestCase):
    def test_stage_2_checkpoint_is_preferred_across_formats(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_dir = Path(temporary_directory)
            stage1_checkpoint = (
                model_dir / "resnet18_cbam_stage1" / "resnet18_cbam_best_model.pt"
            )
            stage2_checkpoint = (
                model_dir / "resnet18_cbam_stage2" / "resnet18_cbam_best_model.pth"
            )
            stage1_checkpoint.parent.mkdir()
            stage2_checkpoint.parent.mkdir()
            stage1_checkpoint.touch()
            stage2_checkpoint.touch()

            with patch.object(app, "MODEL_DIR", model_dir):
                self.assertEqual(app.find_checkpoint("resnet18_cbam"), stage2_checkpoint)

    def test_stage_1_checkpoint_is_used_when_stage_2_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_dir = Path(temporary_directory)
            stage1_checkpoint = (
                model_dir / "resnet18_smm_stage1" / "resnet18_smm_best_model.pt"
            )
            stage1_checkpoint.parent.mkdir()
            stage1_checkpoint.touch()

            with patch.object(app, "MODEL_DIR", model_dir):
                self.assertEqual(app.find_checkpoint("resnet18_smm"), stage1_checkpoint)


if __name__ == "__main__":
    unittest.main()
