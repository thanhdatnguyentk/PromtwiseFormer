from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from math import ceil

import numpy as np
import torch
import torch.nn.functional as F

EPSILON = 1.0e-12


def _validate_batch_lengths(
    lengths: torch.Tensor | None,
    batch_size: int,
    max_length: int,
) -> list[int] | None:
    if lengths is None:
        return None
    values = [int(length) for length in lengths.detach().cpu().tolist()]
    if len(values) != batch_size:
        raise ValueError("Number of lengths must match the batch size")
    if any(length < 1 or length > max_length for length in values):
        raise ValueError("Batch lengths must be within the waveform bounds")
    return values


def _validate_speaker_lists(
    estimates: list[torch.Tensor],
    targets: list[torch.Tensor],
    num_speakers: int,
) -> None:
    if len(estimates) != num_speakers or len(targets) != num_speakers:
        raise ValueError(
            f"Expected {num_speakers} estimates and targets, "
            f"got {len(estimates)} and {len(targets)}"
        )


def _l2_norm(
    tensor: torch.Tensor,
    dim: int | tuple[int, ...] = -1,
    keepdim: bool = False,
) -> torch.Tensor:
    return torch.linalg.vector_norm(tensor, dim=dim, keepdim=keepdim)


class STFT:
    """Convolutional Hann-window STFT used by the auxiliary loss."""

    def __init__(self, device: torch.device, frame_length: int, frame_shift: int):
        if frame_length < 2:
            raise ValueError("frame_length must be at least 2")
        if frame_shift < 1 or frame_shift > frame_length:
            raise ValueError("frame_shift must be in [1, frame_length]")

        self.device = device
        self.frame_length = frame_length
        self.frame_shift = frame_shift
        self.kernel = self._build_kernel().to(device)

    def _build_kernel(self) -> torch.Tensor:
        window = torch.hann_window(self.frame_length)
        if self.frame_length // 4 == self.frame_shift:
            window = (2.0 / 3.0) ** 0.5 * window
        elif self.frame_length // 2 == self.frame_shift:
            window = window**0.5

        scale = 0.5 * (self.frame_length**2 / self.frame_shift) ** 0.5
        basis = torch.fft.rfft(torch.eye(self.frame_length) / scale, dim=1)
        basis = torch.stack((basis.real, basis.imag), dim=2)
        basis = basis.transpose(0, 2) * window
        return basis.reshape(self.frame_length + 2, 1, self.frame_length)

    def magnitude(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim != 2:
            raise ValueError(f"STFT expects [B, T], got {tuple(waveform.shape)}")

        frame_count = ceil(waveform.shape[-1] / self.frame_shift)
        padded_length = max(self.frame_length, frame_count * self.frame_shift)
        waveform = F.pad(waveform, (0, padded_length - waveform.shape[-1])).unsqueeze(1)
        coefficients = torch.nn.functional.conv1d(
            waveform,
            self.kernel.to(dtype=waveform.dtype),
            stride=self.frame_shift,
        )
        real, imaginary = coefficients.chunk(2, dim=1)
        return (real.square() + imaginary.square() + 1.0e-10).sqrt()


@dataclass(frozen=True)
class STFTResolution:
    transform: STFT
    weight: float


class MultiResolutionSTFTLoss:
    """Permutation-invariant, scale-invariant spectral SNR over several resolutions."""

    def __init__(
        self,
        device: torch.device,
        resolutions: list[dict],
        num_speakers: int,
    ):
        if not resolutions:
            raise ValueError("At least one STFT resolution is required")

        weights = [float(config.get("weight", 1.0)) for config in resolutions]
        if any(weight <= 0.0 for weight in weights):
            raise ValueError("STFT resolution weights must be positive")
        total_weight = sum(weights)

        self.num_speakers = num_speakers
        self.resolutions = [
            STFTResolution(
                transform=STFT(
                    device=device,
                    frame_length=int(config["frame_length"]),
                    frame_shift=int(config["frame_shift"]),
                ),
                weight=weight / total_weight,
            )
            for config, weight in zip(resolutions, weights)
        ]

    @staticmethod
    def _scale_invariant_magnitude_loss(
        estimate: torch.Tensor,
        target: torch.Tensor,
        transform: STFT,
    ) -> torch.Tensor:
        estimate = estimate - estimate.mean(dim=-1, keepdim=True)
        target = target - target.mean(dim=-1, keepdim=True)
        scale = torch.sum(estimate * target, dim=-1, keepdim=True)
        scale = scale / (_l2_norm(target, keepdim=True).square() + EPSILON)
        target = scale * target

        estimate_magnitude = transform.magnitude(estimate)
        target_magnitude = transform.magnitude(target)
        target_norm = _l2_norm(target_magnitude, dim=(-2, -1))
        error_norm = _l2_norm(estimate_magnitude - target_magnitude, dim=(-2, -1))
        return -20.0 * torch.log10(EPSILON + target_norm / (error_norm + EPSILON))

    def _resolution_loss(
        self,
        estimates: list[torch.Tensor],
        targets: list[torch.Tensor],
        transform: STFT,
    ) -> torch.Tensor:
        permutation_losses = []
        for permutation in permutations(range(self.num_speakers)):
            speaker_losses = [
                self._scale_invariant_magnitude_loss(
                    estimates[estimate_index],
                    targets[target_index],
                    transform,
                )
                for estimate_index, target_index in enumerate(permutation)
            ]
            permutation_losses.append(sum(speaker_losses))

        losses = torch.stack(permutation_losses)
        return losses.min(dim=0).values.mean()

    def __call__(
        self,
        estimates: list[torch.Tensor],
        targets: list[torch.Tensor],
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _validate_speaker_lists(estimates, targets, self.num_speakers)
        valid_lengths = _validate_batch_lengths(
            lengths,
            batch_size=estimates[0].shape[0],
            max_length=estimates[0].shape[-1],
        )
        if valid_lengths is not None and any(
            length != estimates[0].shape[-1] for length in valid_lengths
        ):
            per_sample_losses = [
                self(
                    [estimate[index : index + 1, :length] for estimate in estimates],
                    [target[index : index + 1, :length] for target in targets],
                )
                for index, length in enumerate(valid_lengths)
            ]
            return torch.stack(per_sample_losses).mean()

        return sum(
            resolution.weight * self._resolution_loss(estimates, targets, resolution.transform)
            for resolution in self.resolutions
        )


class PermutationInvariantSISNRLoss:
    def __init__(self, num_speakers: int):
        self.num_speakers = num_speakers

    @staticmethod
    def _loss(estimate: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        estimate = estimate - estimate.mean(dim=-1, keepdim=True)
        target = target - target.mean(dim=-1, keepdim=True)
        projection = torch.sum(estimate * target, dim=-1, keepdim=True)
        projection = projection * target / (_l2_norm(target, keepdim=True).square() + EPSILON)
        loss = -20.0 * torch.log10(
            EPSILON + _l2_norm(projection) / (_l2_norm(estimate - projection) + EPSILON)
        )
        return loss.clamp_min(-30.0)

    def __call__(
        self,
        estimates: list[torch.Tensor],
        targets: list[torch.Tensor],
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _validate_speaker_lists(estimates, targets, self.num_speakers)
        valid_lengths = _validate_batch_lengths(
            lengths,
            batch_size=estimates[0].shape[0],
            max_length=estimates[0].shape[-1],
        )
        if valid_lengths is not None and any(
            length != estimates[0].shape[-1] for length in valid_lengths
        ):
            per_sample_losses = [
                self(
                    [estimate[index : index + 1, :length] for estimate in estimates],
                    [target[index : index + 1, :length] for target in targets],
                )
                for index, length in enumerate(valid_lengths)
            ]
            return torch.stack(per_sample_losses).mean()

        permutation_losses = []
        for permutation in permutations(range(self.num_speakers)):
            speaker_losses = [
                self._loss(estimates[estimate_index], targets[target_index])
                for estimate_index, target_index in enumerate(permutation)
            ]
            permutation_losses.append(sum(speaker_losses))
        return torch.stack(permutation_losses).min(dim=0).values.mean()


class SISNRImprovement:
    def __init__(self, num_speakers: int):
        self.num_speakers = num_speakers

    @staticmethod
    def _sisnr(signal: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        signal = signal - signal.mean(dim=-1, keepdim=True)
        target = target - target.mean(dim=-1, keepdim=True)
        projection = torch.sum(signal * target, dim=-1, keepdim=True)
        projection = projection * target / (_l2_norm(target, keepdim=True).square() + EPSILON)
        return 20.0 * torch.log10(
            EPSILON + _l2_norm(projection) / (_l2_norm(signal - projection) + EPSILON)
        )

    def __call__(
        self,
        estimates: list[torch.Tensor],
        mixture: torch.Tensor,
        targets: list[torch.Tensor],
        lengths: torch.Tensor | None = None,
    ) -> tuple[float, np.ndarray]:
        _validate_speaker_lists(estimates, targets, self.num_speakers)
        valid_lengths = _validate_batch_lengths(
            lengths,
            batch_size=estimates[0].shape[0],
            max_length=estimates[0].shape[-1],
        )
        if valid_lengths is not None and any(
            length != estimates[0].shape[-1] for length in valid_lengths
        ):
            sample_scores = [
                self(
                    [estimate[index : index + 1, :length] for estimate in estimates],
                    mixture[index : index + 1, :length],
                    [target[index : index + 1, :length] for target in targets],
                )
                for index, length in enumerate(valid_lengths)
            ]
            mean_score = float(np.mean([score for score, _ in sample_scores]))
            per_speaker = np.mean(
                [speaker_scores for _, speaker_scores in sample_scores],
                axis=0,
            )
            return mean_score, per_speaker

        mixture = mixture.to(estimates[0].device)
        permutation_scores = []
        for permutation in permutations(range(self.num_speakers)):
            per_speaker = [
                self._sisnr(estimates[estimate_index], targets[target_index])
                - self._sisnr(mixture, targets[target_index])
                for estimate_index, target_index in enumerate(permutation)
            ]
            permutation_scores.append(torch.stack(per_speaker, dim=1))

        scores = torch.stack(permutation_scores, dim=0)
        best_indices = scores.sum(dim=-1).argmax(dim=0)
        batch_indices = torch.arange(scores.shape[1], device=scores.device)
        best = scores[best_indices, batch_indices]
        per_speaker = best.mean(dim=0).detach().cpu().numpy()
        return float(best.mean().item()), per_speaker


class SDRImprovement:
    """BSS Eval SDR improvement. Evaluation uses a batch size of one."""

    def __call__(
        self,
        estimates: list[torch.Tensor],
        mixture: torch.Tensor,
        targets: list[torch.Tensor],
    ) -> tuple[float, np.ndarray]:
        if mixture.shape[0] != 1:
            raise ValueError("SDR evaluation requires batch_size=1")

        from mir_eval.separation import bss_eval_sources

        estimate_np = torch.stack(estimates, dim=0).squeeze(1).detach().cpu().numpy()
        target_np = torch.stack(targets, dim=0).squeeze(1).detach().cpu().numpy()
        mixture_np = mixture.expand(len(targets), -1).detach().cpu().numpy()
        output_sdr, _, _, _ = bss_eval_sources(target_np, estimate_np)
        input_sdr, _, _, _ = bss_eval_sources(target_np, mixture_np)
        improvement = output_sdr - input_sdr
        return float(np.mean(improvement)), improvement
