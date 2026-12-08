"""Pluggable speaker-split modules (A0 FixedConvSplit & future Prompt-FiLM hooks)."""

from abc import ABC, abstractmethod
import torch
import torch.nn as nn


class BaseSpeakerSplitter(nn.Module, ABC):
    """Abstract interface for splitting shared mixture features into per-speaker streams."""

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map [B, F, T] -> [B * num_spks, F, T]."""


class FixedConvSplit(BaseSpeakerSplitter):
    """Baseline SepReformer-B pointwise Conv1d + GLU + GroupNorm speaker split."""

    def __init__(self, in_channels: int, num_spks: int):
        super().__init__()
        self.in_channels = in_channels
        self.num_spks = num_spks
        self.proj = nn.Sequential(
            nn.Conv1d(in_channels, 4 * in_channels * num_spks, kernel_size=1),
            nn.GLU(dim=-2),
            nn.Conv1d(2 * in_channels * num_spks, in_channels * num_spks, kernel_size=1),
        )
        self.norm = nn.GroupNorm(num_groups=1, num_channels=in_channels, eps=1e-8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        batch_size, _, seq_len = x.shape
        x = x.view(batch_size * self.num_spks, self.in_channels, seq_len).contiguous()
        return self.norm(x)


def build_splitter(cfg: dict) -> BaseSpeakerSplitter:
    """Factory for speaker-split modules (extensible to PromptFiLM v1/v2)."""
    splitter_type = cfg.get("type", "fixed_conv").lower()
    if splitter_type == "fixed_conv":
        return FixedConvSplit(
            in_channels=int(cfg["in_channels"]),
            num_spks=int(cfg["num_spks"]),
        )
    raise ValueError(f"Unsupported splitter type: {splitter_type!r}")
