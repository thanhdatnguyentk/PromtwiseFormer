"""Pluggable temporal upsamplers for EGA and decoder stages."""

from abc import ABC, abstractmethod
import torch
import torch.nn as nn
import torch.nn.functional as F


class BaseUpsampler(nn.Module, ABC):
    """Abstract interface for temporal upsampling modules."""

    @abstractmethod
    def forward(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        """Upsample tensor `x` of shape [B, C, T_in] to [B, C, target_len]."""


class NearestUpsampler(BaseUpsampler):
    """Nearest-neighbor temporal upsampling (Baseline A0)."""

    def forward(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        return F.interpolate(x, size=target_len, mode="nearest")


def build_upsampler(cfg: dict) -> BaseUpsampler:
    """Factory for upsampler modules (extensible to CATU in Phase 3)."""
    upsampler_type = cfg.get("type", "nearest").lower()
    if upsampler_type == "nearest":
        return NearestUpsampler()
    raise ValueError(f"Unsupported upsampler type: {upsampler_type!r}")
