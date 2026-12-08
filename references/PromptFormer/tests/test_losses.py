from __future__ import annotations

import unittest

import torch

from promptformer.losses import MultiResolutionSTFTLoss, PermutationInvariantSISNRLoss


class SeparationLossTest(unittest.TestCase):
    def test_losses_are_finite_and_differentiable_for_short_audio(self) -> None:
        estimates = [torch.randn(2, 257, requires_grad=True) for _ in range(2)]
        targets = [torch.randn(2, 257) for _ in range(2)]
        spectral_loss = MultiResolutionSTFTLoss(
            device=torch.device("cpu"),
            resolutions=[
                {"frame_length": 256, "frame_shift": 64, "weight": 0.25},
                {"frame_length": 512, "frame_shift": 128, "weight": 0.5},
                {"frame_length": 1024, "frame_shift": 256, "weight": 0.25},
            ],
            num_speakers=2,
        )
        loss = spectral_loss(estimates, targets)
        loss = loss + PermutationInvariantSISNRLoss(num_speakers=2)(
            estimates,
            targets,
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for estimate in estimates:
            self.assertIsNotNone(estimate.grad)
            self.assertTrue(torch.isfinite(estimate.grad).all())

    def test_sisnr_loss_is_permutation_invariant(self) -> None:
        estimates = [torch.randn(2, 512) for _ in range(2)]
        targets = [torch.randn(2, 512) for _ in range(2)]
        loss = PermutationInvariantSISNRLoss(num_speakers=2)
        original = loss(estimates, targets)
        swapped = loss(estimates[::-1], targets)
        self.assertAlmostEqual(original.item(), swapped.item(), places=5)

    def test_padded_samples_do_not_change_sisnr_loss(self) -> None:
        lengths = torch.tensor([128, 256])
        estimates = [torch.randn(2, 256) for _ in range(2)]
        targets = [torch.randn(2, 256) for _ in range(2)]
        changed_padding = [estimate.clone() for estimate in estimates]
        for estimate in changed_padding:
            estimate[0, 128:] = 1000.0

        loss = PermutationInvariantSISNRLoss(num_speakers=2)
        original = loss(estimates, targets, lengths=lengths)
        changed = loss(changed_padding, targets, lengths=lengths)
        self.assertAlmostEqual(original.item(), changed.item(), places=5)


if __name__ == "__main__":
    unittest.main()
