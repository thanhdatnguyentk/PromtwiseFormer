from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from promptformer.modules import DySample1DUpsampler, EfficientGlobalAttention


class DySample1DUpsamplerTest(unittest.TestCase):
    def test_shapes_and_gradients(self) -> None:
        module = DySample1DUpsampler(channels=16, groups=4)
        for source_length, target_length in ((7, 13), (8, 16), (31, 100)):
            with self.subTest(lengths=(source_length, target_length)):
                module.zero_grad(set_to_none=True)
                inputs = torch.randn(2, 16, source_length, requires_grad=True)
                outputs = module(inputs, target_length)
                self.assertEqual(outputs.shape, (2, 16, target_length))
                outputs.square().mean().backward()
                self.assertTrue(torch.isfinite(inputs.grad).all())
                self.assertGreater(module.offset_proj.weight.grad.abs().sum().item(), 0.0)

    def test_zero_offset_matches_linear_interpolation(self) -> None:
        inputs = torch.randn(2, 16, 7)
        expected = F.interpolate(inputs, size=13, mode="linear", align_corners=False)
        actual = DySample1DUpsampler(channels=16, groups=4)(inputs, 13)
        self.assertLessEqual((actual - expected).abs().max().item(), 1.0e-5)

    def test_ega_uses_static_dysample_1d(self) -> None:
        module = EfficientGlobalAttention(
            channels=16,
            heads=4,
            dropout=0.0,
            dysample_config={
                "groups": 4,
                "scope_factor": 0.25,
                "align_corners": False,
                "padding_mode": "border",
            },
        )
        self.assertIsInstance(module.upsampler, DySample1DUpsampler)

    def test_invalid_groups_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "divisible"):
            DySample1DUpsampler(channels=15, groups=4)


if __name__ == "__main__":
    unittest.main()
