from __future__ import annotations

import unittest

import torch

from promptformer.modules import PromptSpeakerSplit, Separator


class PromptSpeakerSplitTest(unittest.TestCase):
    @staticmethod
    def _build_separator() -> Separator:
        return Separator(
            num_stages=2,
            channels=16,
            num_speakers=2,
            heads=4,
            max_position=64,
            dropout=0.0,
            local_kernel_size=5,
            down_kernel_size=5,
            prompt_config={
                "num_tokens": 4,
                "hidden_scale": 2,
                "init_std": 0.02,
                "refine_kernel_size": 3,
            },
            dysample_config={
                "groups": 4,
                "scope_factor": 0.25,
                "align_corners": False,
                "padding_mode": "border",
            },
        ).eval()

    def test_one_prompt_module_is_shared_across_all_scales(self) -> None:
        separator = self._build_separator()
        self.assertIsInstance(separator.speaker_split, PromptSpeakerSplit)

        calls: list[int] = []
        handle = separator.speaker_split.register_forward_hook(
            lambda _module, inputs, _output: calls.append(inputs[0].shape[-1])
        )
        with torch.no_grad():
            output, auxiliary = separator(torch.randn(1, 16, 32))
        handle.remove()

        self.assertEqual(calls, [32, 16, 8])
        self.assertEqual(output.shape, (2, 16, 32))
        self.assertEqual([stage.shape[-1] for stage in auxiliary], [8, 16])

    def test_prompt_parameters_receive_gradients(self) -> None:
        module = PromptSpeakerSplit(
            channels=16,
            num_speakers=2,
            num_tokens=4,
        )
        inputs = torch.randn(2, 16, 24, requires_grad=True)
        outputs = module(inputs)
        self.assertEqual(outputs.shape, (4, 16, 24))
        outputs.square().mean().backward()
        self.assertGreater(module.prompts.grad.abs().sum().item(), 0.0)
        self.assertTrue(torch.isfinite(inputs.grad).all())


if __name__ == "__main__":
    unittest.main()
