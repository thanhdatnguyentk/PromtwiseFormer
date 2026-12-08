"""PIT SI-SNR time-domain loss, STFT-magnitude auxiliary loss, and SI-SNRi / SDRi metrics."""

from __future__ import annotations

from itertools import permutations
from math import ceil
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mir_eval.separation import bss_eval_sources


def _l2norm(tensor: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
    return torch.norm(tensor, dim=-1, keepdim=keepdim)


class STFTConv1d(nn.Module):
    """Exact Conv1d-based STFT matching official SepReformer `utils/implements/criterions.py`."""

    def __init__(self, frame_length: int = 512, frame_shift: int = 128, window: str = "hann"):
        super().__init__()
        self.frame_length = frame_length
        self.frame_shift = frame_shift
        self.window = window
        kernel = self._init_kernel(frame_length, frame_shift, window)
        self.register_buffer("kernel", kernel, persistent=False)

    @staticmethod
    def _init_kernel(frame_len: int, frame_hop: int, window: str) -> torch.Tensor:
        if window != "hann":
            raise ValueError(f"Unsupported STFT window: {window!r}")
        win = torch.hann_window(frame_len)
        if frame_len // 4 == frame_hop:
            win = ((2.0 / 3.0) ** 0.5) * win
        elif frame_len // 2 == frame_hop:
            win = win ** 0.5
        scale = 0.5 * (frame_len * frame_len / frame_hop) ** 0.5

        dft = torch.fft.rfft(torch.eye(frame_len) / scale, dim=1)[:frame_len]
        dft = torch.stack((torch.real(dft), torch.imag(dft)), dim=2)
        dft = torch.transpose(dft, 0, 2) * win
        return torch.reshape(dft, (frame_len + 2, 1, frame_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute STFT magnitude `[B, F, T_frames]` from 2D waveform `[B, T]`."""
        if x.dim() != 2:
            raise ValueError(f"STFTConv1d expects 2D tensor [B, T], got {x.dim()}D")
        n_frames = ceil(x.shape[-1] / self.frame_shift)
        len_padded = n_frames * self.frame_shift
        if len_padded > x.shape[-1]:
            x = F.pad(x, (0, len_padded - x.shape[-1]))
        spec = F.conv1d(x.unsqueeze(1), self.kernel, stride=self.frame_shift, padding=0)
        real, imag = torch.chunk(spec, 2, dim=1)
        return (real ** 2 + imag ** 2 + 1.0e-10) ** 0.5


class PITTimeSISNRLoss(nn.Module):
    """Clipped (tau=30 dB) utterance-level PIT time-domain SI-SNR loss."""

    def __init__(self, num_spks: int = 2, scale_inv: bool = True, clip_sisnr_db: float = 30.0):
        super().__init__()
        self.num_spks = num_spks
        self.scale_inv = scale_inv
        self.clip_sisnr_db = float(clip_sisnr_db)

    def forward(
        self,
        estims: list[torch.Tensor],
        targets: list[torch.Tensor],
        eps: float = 1.0e-8,
    ) -> torch.Tensor:
        def _perm_loss(perm: tuple[int, ...]) -> torch.Tensor:
            losses = []
            for est_idx, tgt_idx in enumerate(perm):
                est = estims[est_idx]
                src = targets[tgt_idx]
                est_zm = est - torch.mean(est, dim=-1, keepdim=True)
                src_zm = src - torch.mean(src, dim=-1, keepdim=True)
                if self.scale_inv:
                    scale = torch.sum(est_zm * src_zm, dim=-1, keepdim=True) / (
                        _l2norm(src_zm, keepdim=True) ** 2 + eps
                    )
                    src_scaled = scale * src_zm
                else:
                    src_scaled = src_zm
                utt_loss = -20.0 * torch.log10(
                    eps + _l2norm(src_scaled) / (_l2norm(est_zm - src_scaled) + eps)
                )
                utt_loss = torch.clamp(utt_loss, min=-self.clip_sisnr_db)
                losses.append(utt_loss)
            return sum(losses)

        pscore = torch.stack([_perm_loss(p) for p in permutations(range(self.num_spks))], dim=0)
        min_per_utt, _ = torch.min(pscore, dim=0)
        return torch.mean(min_per_utt)


class PITMagSISNRLoss(nn.Module):
    """Single-resolution (512/128 Hann) STFT-magnitude PIT SI-SNR loss for auxiliary decoder stages."""

    def __init__(
        self,
        num_spks: int = 2,
        frame_length: int = 512,
        frame_shift: int = 128,
        window: str = "hann",
        scale_inv: bool = True,
    ):
        super().__init__()
        self.num_spks = num_spks
        self.scale_inv = scale_inv
        self.stft = STFTConv1d(frame_length=frame_length, frame_shift=frame_shift, window=window)

    def forward(
        self,
        estims: list[torch.Tensor],
        targets: list[torch.Tensor],
        eps: float = 1.0e-12,
    ) -> torch.Tensor:
        def _perm_loss(perm: tuple[int, ...]) -> torch.Tensor:
            losses = []
            for est_idx, tgt_idx in enumerate(perm):
                est = estims[est_idx]
                src = targets[tgt_idx]
                est_zm = est - torch.mean(est, dim=-1, keepdim=True)
                src_zm = src - torch.mean(src, dim=-1, keepdim=True)
                if self.scale_inv:
                    scale = torch.sum(est_zm * src_zm, dim=-1, keepdim=True) / (
                        _l2norm(src_zm, keepdim=True) ** 2 + eps
                    )
                    src_zm = torch.clamp(scale, min=1.0e-2) * src_zm
                est_mag = self.stft(est_zm)
                src_mag = self.stft(src_zm)
                utt_loss = -20.0 * torch.log10(
                    eps + _l2norm(_l2norm(src_mag)) / (_l2norm(_l2norm(est_mag - src_mag)) + eps)
                )
                losses.append(utt_loss)
            return sum(losses)

        pscore = torch.stack([_perm_loss(p) for p in permutations(range(self.num_spks))], dim=0)
        min_per_utt, _ = torch.min(pscore, dim=0)
        return torch.mean(min_per_utt)


class MultiStageSeparationLoss(nn.Module):
    """Combined main time-domain SI-SNR + 4-stage STFT-magnitude auxiliary loss."""

    def __init__(
        self,
        num_spks: int = 2,
        num_stages: int = 4,
        scale_inv: bool = True,
        clip_sisnr_db: float = 30.0,
        frame_length: int = 512,
        frame_shift: int = 128,
        window: str = "hann",
        alpha_init: float = 0.4,
        alpha_decay_start_epoch: int = 100,
        alpha_decay_factor: float = 0.8,
        alpha_decay_every: int = 5,
    ):
        super().__init__()
        self.num_spks = num_spks
        self.num_stages = num_stages
        self.alpha_init = float(alpha_init)
        self.alpha_decay_start_epoch = int(alpha_decay_start_epoch)
        self.alpha_decay_factor = float(alpha_decay_factor)
        self.alpha_decay_every = int(alpha_decay_every)

        self.time_loss = PITTimeSISNRLoss(
            num_spks=num_spks,
            scale_inv=scale_inv,
            clip_sisnr_db=clip_sisnr_db,
        )
        self.mag_loss = PITMagSISNRLoss(
            num_spks=num_spks,
            frame_length=frame_length,
            frame_shift=frame_shift,
            window=window,
            scale_inv=scale_inv,
        )

    def get_alpha(self, epoch: int) -> float:
        if epoch > self.alpha_decay_start_epoch:
            exponent = 1 + (epoch - self.alpha_decay_start_epoch - 1) // self.alpha_decay_every
            return self.alpha_init * (self.alpha_decay_factor ** exponent)
        return self.alpha_init

    def forward(
        self,
        estim_main: list[torch.Tensor],
        estim_aux: list[list[torch.Tensor]],
        targets: list[torch.Tensor],
        epoch: int,
    ) -> tuple[torch.Tensor, float, float, list[float]]:
        """
        Compute total loss matching official `SepReformer_Base_WSJ0/engine.py`:
        returns `(total_loss, time_loss_per_spk, mean_aux_loss_per_spk, per_stage_aux_losses)`.
        """
        loss_time = self.time_loss(estim_main, targets)
        aux_stage_losses = [self.mag_loss(stage_est, targets) for stage_est in estim_aux]
        alpha = self.get_alpha(epoch)
        loss_aux_mean = sum(aux_stage_losses) / len(aux_stage_losses)
        total_loss = ((1.0 - alpha) * loss_time + alpha * loss_aux_mean) / self.num_spks

        time_per_spk = float(loss_time.detach().item()) / self.num_spks
        per_stage_per_spk = [float(l.detach().item()) / self.num_spks for l in aux_stage_losses]
        aux_per_spk = sum(per_stage_per_spk) / len(per_stage_per_spk)
        return total_loss, time_per_spk, aux_per_spk, per_stage_per_spk


def build_criterion(cfg: dict) -> MultiStageSeparationLoss:
    """Factory for separation criteria (extensible to ScaleAwareLoss in A2)."""
    crit_cfg = cfg["criterion"]
    crit_type = crit_cfg.get("type", "sepreformer_multistage").lower()
    if crit_type == "sepreformer_multistage":
        stft_cfg = crit_cfg["aux_stft"]
        return MultiStageSeparationLoss(
            num_spks=int(crit_cfg["num_spks"]),
            num_stages=int(crit_cfg["num_stages"]),
            scale_inv=bool(crit_cfg.get("scale_inv", True)),
            clip_sisnr_db=float(crit_cfg.get("clip_sisnr_db", 30.0)),
            frame_length=int(stft_cfg["frame_length"]),
            frame_shift=int(stft_cfg["frame_shift"]),
            window=str(stft_cfg["window"]),
            alpha_init=float(crit_cfg.get("alpha_init", 0.4)),
            alpha_decay_start_epoch=int(crit_cfg.get("alpha_decay_start_epoch", 100)),
            alpha_decay_factor=float(crit_cfg.get("alpha_decay_factor", 0.8)),
            alpha_decay_every=int(crit_cfg.get("alpha_decay_every", 5)),
        )
    raise ValueError(f"Unsupported criterion type: {crit_type!r}")


def compute_pit_sisnri(
    estims: list[torch.Tensor],
    targets: list[torch.Tensor],
    mixture: torch.Tensor,
    eps: float = 1.0e-15,
) -> tuple[float, list[float]]:
    """Compute utterance-level PIT SI-SNRi (dB) matching official `PIT_SISNRi`."""
    num_spks = len(estims)
    mix_zm = mixture - torch.mean(mixture, dim=-1, keepdim=True)

    perm_scores = []
    for perm in permutations(range(num_spks)):
        spk_scores = []
        for est_idx, tgt_idx in enumerate(perm):
            est = estims[est_idx]
            src = targets[tgt_idx]
            est_zm = est - torch.mean(est, dim=-1, keepdim=True)
            src_zm = src - torch.mean(src, dim=-1, keepdim=True)

            s_est = (
                torch.sum(est_zm * src_zm, dim=-1, keepdim=True)
                / (_l2norm(src_zm, keepdim=True) ** 2 + eps)
            ) * src_zm
            sisnr_est = 20.0 * torch.log10(eps + _l2norm(s_est) / (_l2norm(est_zm - s_est) + eps))

            s_mix = (
                torch.sum(mix_zm * src_zm, dim=-1, keepdim=True)
                / (_l2norm(src_zm, keepdim=True) ** 2 + eps)
            ) * src_zm
            sisnr_mix = 20.0 * torch.log10(eps + _l2norm(s_mix) / (_l2norm(mix_zm - s_mix) + eps))
            spk_scores.append((sisnr_est - sisnr_mix).squeeze(0))
        perm_scores.append(torch.stack(spk_scores))

    pscore = torch.stack(perm_scores, dim=0)
    best_sum, best_idx = torch.max(pscore.sum(dim=-1), dim=0)
    mean_sisnri = float(best_sum.item()) / num_spks
    per_spk = [float(v) for v in pscore[best_idx].tolist()]
    return mean_sisnri, per_spk


def compute_pit_sdri(
    estims: list[torch.Tensor],
    targets: list[torch.Tensor],
    mixture: torch.Tensor,
) -> tuple[float, list[float]]:
    """Compute PIT SDRi (dB) via `mir_eval.separation.bss_eval_sources`."""
    est_np = torch.stack(estims, dim=0).squeeze(1).detach().cpu().numpy()
    tgt_np = torch.stack(targets, dim=0).squeeze(1).detach().cpu().numpy()
    mix_np = torch.cat([mixture, mixture], dim=0).detach().cpu().numpy()

    sdr_out, _, _, _ = bss_eval_sources(tgt_np, est_np)
    sdr_in, _, _, _ = bss_eval_sources(tgt_np, mix_np)
    sdri = sdr_out - sdr_in
    return float(np.mean(sdri)), [float(v) for v in sdri.tolist()]
