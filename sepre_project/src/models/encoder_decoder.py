"""Audio encoder, feature projector, output heads, and audio decoder."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AudioEncoder(nn.Module):
    """1D convolutional waveform encoder with GELU activation."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 256,
        kernel_size: int = 16,
        stride: int = 4,
        groups: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        self.conv1d = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=groups,
            bias=bias,
        )
        self.gelu = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        elif x.dim() == 2:
            x = x.unsqueeze(1)
        elif x.dim() != 3:
            raise ValueError(f"AudioEncoder expects 1D/2D/3D tensor, got {x.dim()}D")
        return self.gelu(self.conv1d(x))


class FeatureProjector(nn.Module):
    """Global GroupNorm followed by 1x1 convolution projecting encoder channels to F."""

    def __init__(
        self,
        in_channels: int = 256,
        out_channels: int = 128,
        kernel_size: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=1, num_channels=in_channels, eps=1e-8)
        self.conv1d = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv1d(self.norm(x))


class OutputHead(nn.Module):
    """Projects separated speaker features back to encoder dimension (optionally ReLU-masked)."""

    def __init__(
        self,
        in_channels: int = 256,
        out_channels: int = 128,
        num_spks: int = 2,
        masking: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_spks = num_spks
        self.masking = masking
        self.end_proj = nn.Sequential(
            nn.Linear(out_channels, 4 * out_channels),
            nn.GLU(),
            nn.Linear(2 * out_channels, in_channels),
        )

    def forward(self, x: torch.Tensor, enc_out: torch.Tensor) -> torch.Tensor:
        x = x[..., : enc_out.shape[-1]]
        x = self.end_proj(x.permute(0, 2, 1)).permute(0, 2, 1)
        total_b, channels, seq_len = x.shape
        batch_size = total_b // self.num_spks

        if self.masking:
            enc_exp = (
                enc_out.expand(self.num_spks, batch_size, channels, seq_len)
                .transpose(0, 1)
                .contiguous()
                .view(batch_size * self.num_spks, channels, seq_len)
            )
            x = F.relu(x) * enc_exp

        return x.view(batch_size, self.num_spks, channels, seq_len).transpose(0, 1)


class AudioDecoder(nn.ConvTranspose1d):
    """Transposed-1D convolution waveform reconstructor."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() not in (2, 3):
            raise ValueError(f"AudioDecoder expects 2D or 3D tensor, got {x.dim()}D")
        inp = x if x.dim() == 3 else x.unsqueeze(1)
        out = super().forward(inp)
        return out.squeeze(1) if out.squeeze().dim() == 1 else out.squeeze()
