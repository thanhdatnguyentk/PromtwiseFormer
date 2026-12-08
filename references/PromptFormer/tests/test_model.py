from __future__ import annotations

import unittest
from pathlib import Path

import torch

from promptformer.config import load_config
from promptformer.model import build_model
from promptformer.utils import resolve_path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class PromptFormerModelTest(unittest.TestCase):
    def test_all_dataset_recipes_build_the_final_architecture(self) -> None:
        for name in ("wsj0_2mix", "libri2mix", "wham", "whamr"):
            with self.subTest(config=name):
                config = load_config(REPOSITORY_ROOT / "configs" / "datasets" / f"{name}.yaml")
                model = build_model(config)
                parameter_count = sum(parameter.numel() for parameter in model.parameters())
                self.assertEqual(parameter_count, 14_710_360)
                self.assertEqual(config["model"]["separator"]["prompt"]["num_tokens"], 16)
                self.assertEqual(config["model"]["separator"]["dysample"]["groups"], 4)
                config_dir = Path(config["_config_path"]).parent
                self.assertEqual(
                    resolve_path(config_dir, config["output_dir"]).resolve().parent,
                    REPOSITORY_ROOT / "outputs",
                )
                self.assertEqual(
                    resolve_path(config_dir, config["dataset"]["scp_dir"]).resolve().parent,
                    REPOSITORY_ROOT / "data",
                )

    def test_forward_returns_two_sources_and_four_auxiliary_stages(self) -> None:
        config = load_config(REPOSITORY_ROOT / "configs" / "datasets" / "wsj0_2mix.yaml")
        model = build_model(config).eval()
        mixture = torch.randn(1, 2048)
        with torch.inference_mode():
            estimates, auxiliary_estimates = model(mixture)

        self.assertEqual([tuple(estimate.shape) for estimate in estimates], [(1, 2048)] * 2)
        self.assertEqual(len(auxiliary_estimates), 4)
        self.assertTrue(
            all(
                [tuple(estimate.shape) for estimate in stage] == [(1, 2048)] * 2
                for stage in auxiliary_estimates
            )
        )


if __name__ == "__main__":
    unittest.main()
