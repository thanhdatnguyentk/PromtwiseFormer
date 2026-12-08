from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import soundfile as sf
import torch

from promptformer.engine import PromptFormerSystem

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class EngineSmokeTest(unittest.TestCase):
    def _config(self, output_dir: Path) -> dict:
        return {
            "_config_path": str(REPOSITORY_ROOT / "configs" / "base.yaml"),
            "seed": 7,
            "experiment": {"name": "engine-smoke"},
            "output_dir": str(output_dir),
            "dataset": {"sample_rate": 8000, "max_length": 128},
            "dataloader": {"batch_size": 2, "num_workers": 0},
            "model": {
                "num_stages": 1,
                "num_speakers": 2,
                "audio_encoder": {
                    "in_channels": 1,
                    "out_channels": 16,
                    "kernel_size": 8,
                    "stride": 4,
                    "groups": 1,
                    "bias": False,
                },
                "feature_projector": {
                    "num_channels": 16,
                    "in_channels": 16,
                    "out_channels": 8,
                    "kernel_size": 1,
                    "bias": False,
                },
                "separator": {
                    "num_heads": 2,
                    "max_position": 32,
                    "dropout": 0.0,
                    "local_kernel_size": 5,
                    "down_kernel_size": 3,
                    "prompt": {
                        "num_tokens": 4,
                        "hidden_scale": 2,
                        "init_std": 0.02,
                        "refine_kernel_size": 3,
                    },
                    "dysample": {
                        "groups": 2,
                        "scope_factor": 0.25,
                        "align_corners": False,
                        "padding_mode": "border",
                    },
                },
                "output_layer": {
                    "in_channels": 16,
                    "out_channels": 8,
                    "masking": False,
                },
                "audio_decoder": {
                    "in_channels": 16,
                    "out_channels": 1,
                    "kernel_size": 8,
                    "stride": 4,
                    "bias": False,
                },
            },
            "loss": {
                "multi_resolution_stft": [
                    {"frame_length": 16, "frame_shift": 4, "weight": 0.5},
                    {"frame_length": 32, "frame_shift": 8, "weight": 0.5},
                ]
            },
            "optimization": {
                "learning_rate": 1.0e-3,
                "weight_decay": 1.0e-2,
                "warmup_steps": 2,
                "plateau": {
                    "factor": 0.8,
                    "patience": 2,
                    "min_lr": 1.0e-8,
                },
            },
            "training": {
                "epochs": 1,
                "checkpoint_start_epoch": 1,
                "clip_grad_norm": 5.0,
                "gradient_accumulation_steps": 1,
                "auxiliary_loss": {
                    "initial_weight": 0.4,
                    "decay_start_epoch": 101,
                    "decay_every": 5,
                    "decay_factor": 0.8,
                },
                "evaluate_test_epochs": [],
            },
            "runtime": {"device": "cpu", "devices": []},
            "logging": {
                "tensorboard": {"enabled": False},
                "wandb": {"enabled": False},
            },
        }

    @staticmethod
    def _batch() -> tuple:
        source_1 = torch.randn(2, 128)
        source_2 = torch.randn(2, 128)
        return (
            torch.tensor([128, 128]),
            source_1 + source_2,
            [source_1, source_2],
            ["sample-a", "sample-b"],
        )

    def test_train_checkpoint_and_short_audio_inference(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            config = self._config(output_dir)
            system = PromptFormerSystem(config)
            system._dataloaders = {
                "train": [self._batch(), self._batch()],
                "valid": [self._batch()],
                "test": [],
            }
            system.train()

            checkpoint = output_dir / "checkpoints" / "best.pth"
            self.assertTrue(checkpoint.is_file())
            self.assertEqual(system.warmup.step_count, 2)
            self.assertAlmostEqual(system.optimizer.param_groups[0]["lr"], 1.0e-3)
            checkpoint_state = torch.load(
                checkpoint,
                map_location="cpu",
                weights_only=False,
            )
            self.assertEqual(
                checkpoint_state["best_valid_loss"],
                checkpoint_state["valid_loss"],
            )

            sample_path = output_dir / "short.wav"
            sf.write(sample_path, torch.randn(4).numpy(), 8000)
            inference_system = PromptFormerSystem(config)
            outputs = inference_system.infer_sample(
                sample_path=sample_path,
                checkpoint=checkpoint,
                output_dir=output_dir / "inference",
            )
            self.assertEqual(len(outputs), 3)
            self.assertTrue(all(path.is_file() for path in outputs))


if __name__ == "__main__":
    unittest.main()
