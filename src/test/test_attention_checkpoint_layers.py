"""Verify attention checkpoints load when attention is placed in layer 3 or 4."""

import json
from pathlib import Path
import tempfile
import unittest

import torch

from src.evaluation.evaluate import load_model
from src.evaluation.run_analysis import checkpoint_stage
from src.models.resnet18 import (
    create_resnet18,
    infer_attention_layer,
    load_resnet18_state_dict,
)


class AttentionCheckpointLayerTest(unittest.TestCase):
    def test_analysis_stage_uses_normalized_run_config(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            results_dir = Path(temporary_directory) / "results"
            run_dir = results_dir / "resnet18_finetune_smm_layer4_stage2"
            run_dir.mkdir(parents=True)
            (run_dir / "config.json").write_text(
                json.dumps({"dataset": {"stage": 2}}),
                encoding="utf-8",
            )
            checkpoint_path = (
                Path(temporary_directory)
                / "models"
                / run_dir.name
                / "resnet18_smm_best_model.pt"
            )

            self.assertEqual(
                checkpoint_stage(checkpoint_path, {}, results_dir),
                2,
            )

    def test_attention_variants_load_at_both_layers(self) -> None:
        for model_name in ("resnet18_smm", "resnet18_eca", "resnet18_cbam"):
            for layer in (3, 4):
                with self.subTest(model=model_name, layer=layer):
                    source = create_resnet18(
                        model_name,
                        pretrained=False,
                        attention_layer=layer,
                    )
                    state_dict = source.state_dict()
                    inferred_layer = infer_attention_layer(model_name, state_dict)
                    self.assertEqual(inferred_layer, layer)

                    target = create_resnet18(
                        model_name,
                        pretrained=False,
                        attention_layer=inferred_layer,
                    )
                    load_resnet18_state_dict(target, state_dict)

    def test_evaluation_loader_infers_non_default_attention_layers(self) -> None:
        classes = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
        cases = (("resnet18_smm", 4), ("resnet18_cbam", 3))

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = Path(temporary_directory) / "checkpoint.pt"
            for model_name, layer in cases:
                with self.subTest(model=model_name, layer=layer):
                    source = create_resnet18(
                        model_name,
                        num_classes=len(classes),
                        pretrained=False,
                        attention_layer=layer,
                    )
                    torch.save(
                        {
                            "model_state_dict": source.state_dict(),
                            "metadata": {"model": model_name, "classes": classes},
                        },
                        checkpoint_path,
                    )

                    model = load_model(
                        checkpoint_path,
                        classes,
                        torch.device("cpu"),
                        model_name,
                    )
                    state_keys = model.state_dict()
                    attention_name = "smm" if model_name == "resnet18_smm" else "attention"
                    state_key_text = "\n".join(state_keys)
                    self.assertIn(f"layer{layer}.0.{attention_name}.", state_key_text)
                    self.assertNotIn(
                        f"layer{7 - layer}.0.{attention_name}.",
                        state_key_text,
                    )


if __name__ == "__main__":
    unittest.main()
