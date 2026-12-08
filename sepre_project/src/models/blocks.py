"""Core building blocks for SepReformer: LayerScale, RelativePE, EGA, CLA, GCFN, CS-Attention, and stages."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from .upsamplers import BaseUpsampler, NearestUpsampler


def _bn1d_forward(bn: nn.BatchNorm1d, x: torch.Tensor, recomputing: bool) -> torch.Tensor:
    """Prevent BatchNorm1d running_mean/running_var double-updates during checkpoint recomputation."""
    if recomputing and bn.training:
        # Pass cloned stats to the same F.batch_norm kernel so saved-tensor count matches forward exactly,
        # while bn.running_mean, bn.running_var, and bn.num_batches_tracked remain untouched.
        return F.batch_norm(
            x,
            bn.running_mean.detach().clone() if bn.running_mean is not None else None,
            bn.running_var.detach().clone() if bn.running_var is not None else None,
            bn.weight,
            bn.bias,
            training=True,
            momentum=0.0,
            eps=bn.eps,
        )
    return bn(x)


class LayerScale(nn.Module):
    """Per-channel learnable residual scaling."""

    def __init__(self, dims: int, input_size: int, init_value: float = 1.0e-5):
        super().__init__()
        if dims == 1:
            shape = (input_size,)
        elif dims == 2:
            shape = (1, input_size)
        elif dims == 3:
            shape = (1, 1, input_size)
        else:
            raise ValueError(f"Unsupported LayerScale dims: {dims}")
        self.layer_scale = nn.Parameter(torch.ones(*shape) * init_value, requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.layer_scale


class RelativePositionalEncoding(nn.Module):
    """Relative positional key (and optional value) embeddings for EGA self-attention."""

    def __init__(self, in_channels: int, num_heads: int, maxlen: int = 2000, embed_v: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.num_heads = num_heads
        self.embedding_dim = in_channels // num_heads
        self.maxlen = maxlen
        self.pe_k = nn.Embedding(num_embeddings=2 * maxlen, embedding_dim=self.embedding_dim)
        self.pe_v = nn.Embedding(num_embeddings=2 * maxlen, embedding_dim=self.embedding_dim) if embed_v else None

    def forward(self, pos_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        pos_idx = pos_seq.clamp(-self.maxlen, self.maxlen - 1) + self.maxlen
        pe_k_out = self.pe_k(pos_idx)
        pe_v_out = self.pe_v(pos_idx) if self.pe_v is not None else None
        return pe_k_out, pe_v_out


class GCFN(nn.Module):
    """Gated Convolutional Feed-Forward Network."""

    def __init__(self, in_channels: int, dropout_rate: float, layer_scale_init: float = 1.0e-5):
        super().__init__()
        self.net1 = nn.Sequential(
            nn.LayerNorm(in_channels),
            nn.Linear(in_channels, in_channels * 6),
        )
        self.depthwise = nn.Conv1d(
            in_channels * 6,
            in_channels * 6,
            kernel_size=3,
            padding=1,
            groups=in_channels * 6,
        )
        self.net2 = nn.Sequential(
            nn.GLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(in_channels * 3, in_channels),
            nn.Dropout(dropout_rate),
        )
        self.layer_scale = LayerScale(dims=3, input_size=in_channels, init_value=layer_scale_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net1(x)
        y = self.depthwise(y.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
        y = self.net2(y)
        return x + self.layer_scale(y)


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention with optional relative positional key bias and LayerScale."""

    def __init__(
        self,
        num_heads: int,
        in_channels: int,
        dropout_rate: float,
        layer_scale_init: float = 1.0e-5,
    ):
        super().__init__()
        if in_channels % num_heads != 0:
            raise ValueError(f"in_channels ({in_channels}) must be divisible by num_heads ({num_heads})")
        self.d_k = in_channels // num_heads
        self.h = num_heads
        self.layer_norm = nn.LayerNorm(in_channels)
        self.linear_q = nn.Linear(in_channels, in_channels)
        self.linear_k = nn.Linear(in_channels, in_channels)
        self.linear_v = nn.Linear(in_channels, in_channels)
        self.linear_out = nn.Linear(in_channels, in_channels)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.layer_scale = LayerScale(dims=3, input_size=in_channels, init_value=layer_scale_init)

    def forward(
        self,
        x: torch.Tensor,
        pos_k: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n_batch = x.size(0)
        x_norm = self.layer_norm(x)
        q = self.linear_q(x_norm).view(n_batch, -1, self.h, self.d_k).transpose(1, 2)
        k = self.linear_k(x_norm).view(n_batch, -1, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(x_norm).view(n_batch, -1, self.h, self.d_k).transpose(1, 2)

        attn_content = torch.matmul(q, k.transpose(-2, -1))
        if pos_k is not None:
            reshape_q = q.contiguous().view(n_batch * self.h, -1, self.d_k).transpose(0, 1)
            attn_pos = torch.matmul(reshape_q, pos_k.transpose(-2, -1))
            attn_pos = attn_pos.transpose(0, 1).view(n_batch, self.h, pos_k.size(0), pos_k.size(1))
            scores = (attn_content + attn_pos) / math.sqrt(self.d_k)
        else:
            scores = attn_content / math.sqrt(self.d_k)

        if mask is not None:
            mask_exp = mask.unsqueeze(1).eq(0)
            min_value = torch.finfo(scores.dtype).min
            scores = scores.masked_fill(mask_exp, min_value)
            attn = torch.softmax(scores, dim=-1).masked_fill(mask_exp, 0.0)
        else:
            attn = torch.softmax(scores, dim=-1)

        p_attn = self.dropout(attn)
        context = torch.matmul(p_attn, v)
        context = context.transpose(1, 2).contiguous().view(n_batch, -1, self.h * self.d_k)
        return self.layer_scale(self.dropout(self.linear_out(context)))


class EGA(nn.Module):
    """Efficient Global Attention: adaptive pooling -> MHSA -> upsample -> gated residual."""

    def __init__(
        self,
        in_channels: int,
        num_mha_heads: int,
        dropout_rate: float,
        upsampler: BaseUpsampler | None = None,
    ):
        super().__init__()
        self.self_attn = MultiHeadAttention(
            num_heads=num_mha_heads,
            in_channels=in_channels,
            dropout_rate=dropout_rate,
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(normalized_shape=in_channels),
            nn.Linear(in_features=in_channels, out_features=in_channels),
            nn.Sigmoid(),
        )
        self.upsampler = upsampler if upsampler is not None else NearestUpsampler()

    def forward(self, x: torch.Tensor, pos_k: torch.Tensor) -> torch.Tensor:
        down_len = pos_k.shape[0]
        x_down = nn.functional.adaptive_avg_pool1d(x, output_size=down_len)
        x_btf = x.permute(0, 2, 1)
        x_down_btf = x_down.permute(0, 2, 1)
        x_down_attn = self.self_attn(x_down_btf, pos_k, None).permute(0, 2, 1)
        x_up = self.upsampler(x_down_attn, x_btf.shape[1]).permute(0, 2, 1)
        return x_btf + self.gate(x_btf) * x_up


class CLA(nn.Module):
    """Convolutional Local Attention with large-kernel depthwise conv and BatchNorm1d."""

    def __init__(
        self,
        in_channels: int,
        kernel_size: int,
        dropout_rate: float,
        layer_scale_init: float = 1.0e-5,
    ):
        super().__init__()
        self.recomputing = False
        self.layer_norm = nn.LayerNorm(in_channels)
        self.linear1 = nn.Linear(in_channels, in_channels * 2)
        self.glu = nn.GLU()
        self.dw_conv_1d = nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            padding="same",
            groups=in_channels,
        )
        self.linear2 = nn.Linear(in_channels, 2 * in_channels)
        self.bn = nn.BatchNorm1d(2 * in_channels)
        self.linear3 = nn.Sequential(
            nn.GELU(),
            nn.Linear(2 * in_channels, in_channels),
            nn.Dropout(dropout_rate),
        )
        self.layer_scale = LayerScale(dims=3, input_size=in_channels, init_value=layer_scale_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.glu(self.linear1(self.layer_norm(x)))
        y = self.dw_conv_1d(y.permute(0, 2, 1)).permute(0, 2, 1)
        y = self.linear2(y).permute(0, 2, 1)
        y = _bn1d_forward(self.bn, y, self.recomputing).permute(0, 2, 1)
        y = self.linear3(y)
        return x + self.layer_scale(y)


class GlobalBlock(nn.Module):
    """Global processing block: EGA ([B, F, T] -> [B, T, F]) + GCFN -> [B, F, T]."""

    def __init__(
        self,
        in_channels: int,
        num_mha_heads: int,
        dropout_rate: float,
        upsampler: BaseUpsampler | None = None,
    ):
        super().__init__()
        self.ega = EGA(
            in_channels=in_channels,
            num_mha_heads=num_mha_heads,
            dropout_rate=dropout_rate,
            upsampler=upsampler,
        )
        self.gcfn = GCFN(in_channels=in_channels, dropout_rate=dropout_rate)

    def forward(self, x: torch.Tensor, pos_k: torch.Tensor) -> torch.Tensor:
        x = self.ega(x, pos_k)
        x = self.gcfn(x)
        return x.permute(0, 2, 1)


class LocalBlock(nn.Module):
    """Local processing block: CLA + GCFN operating on [B, T, F]."""

    def __init__(
        self,
        in_channels: int,
        kernel_size: int,
        dropout_rate: float,
    ):
        super().__init__()
        self.cla = CLA(
            in_channels=in_channels,
            kernel_size=kernel_size,
            dropout_rate=dropout_rate,
        )
        self.gcfn = GCFN(in_channels=in_channels, dropout_rate=dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gcfn(self.cla(x))


class CrossSpeakerAttention(nn.Module):
    """Cross-speaker transformer block across the speaker axis J at each time frame."""

    def __init__(self, in_channels: int, num_mha_heads: int, dropout_rate: float):
        super().__init__()
        self.self_attn = MultiHeadAttention(
            num_heads=num_mha_heads,
            in_channels=in_channels,
            dropout_rate=dropout_rate,
        )
        self.feed_forward = GCFN(in_channels=in_channels, dropout_rate=dropout_rate)

    def forward(self, x: torch.Tensor, num_spks: int) -> torch.Tensor:
        total_b, channels, seq_len = x.shape
        batch_size = total_b // num_spks
        y = x.view(batch_size, num_spks, channels, seq_len).contiguous()
        y = y.permute(0, 3, 1, 2).contiguous().view(-1, num_spks, channels).contiguous()
        y = y + self.self_attn(y, None, None)
        y = y.view(batch_size, seq_len, num_spks, channels).contiguous()
        y = y.permute(0, 2, 3, 1).contiguous().view(total_b, channels, seq_len).contiguous()
        y = self.feed_forward(y.permute(0, 2, 1)).permute(0, 2, 1)
        return y


class DownConvLayer(nn.Module):
    """Strided depthwise conv downsampling by 2x with BatchNorm1d + GELU."""

    def __init__(self, in_channels: int, kernel_size: int):
        super().__init__()
        self.recomputing = False
        self.down_conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            stride=2,
            padding=(kernel_size - 1) // 2,
            groups=in_channels,
        )
        self.bn = nn.BatchNorm1d(num_features=in_channels)
        self.gelu = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.down_conv(x.permute(0, 2, 1))
        y = self.gelu(_bn1d_forward(self.bn, y, self.recomputing))
        return y.permute(0, 2, 1)


class SepEncStage(nn.Module):
    """Separation encoder stage: 2x (GlobalBlock + LocalBlock) + optional 2x DownConvLayer."""

    def __init__(
        self,
        in_channels: int,
        num_heads: int,
        local_kernel_size: int,
        dropout_rate: float,
        down_kernel_size: int,
        down_conv: bool = True,
        upsampler: BaseUpsampler | None = None,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.gradient_checkpointing = gradient_checkpointing
        self.g_block_1 = GlobalBlock(in_channels, num_heads, dropout_rate, upsampler=upsampler)
        self.l_block_1 = LocalBlock(in_channels, local_kernel_size, dropout_rate)
        self.g_block_2 = GlobalBlock(in_channels, num_heads, dropout_rate, upsampler=upsampler)
        self.l_block_2 = LocalBlock(in_channels, local_kernel_size, dropout_rate)
        self.downconv = DownConvLayer(in_channels, down_kernel_size) if down_conv else None

    def _set_recomputing(self, flag: bool) -> None:
        self.l_block_1.cla.recomputing = flag
        self.l_block_2.cla.recomputing = flag
        if self.downconv is not None:
            self.downconv.recomputing = flag

    def _forward_impl(self, x: torch.Tensor, pos_k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.g_block_1(x, pos_k)
        x = self.l_block_1(x.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
        x = self.g_block_2(x, pos_k)
        x = self.l_block_2(x.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
        skip = x
        if self.downconv is not None:
            x = self.downconv(x.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
        return x, skip

    def forward(self, x: torch.Tensor, pos_k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.training and self.gradient_checkpointing:
            self._set_recomputing(False)
            try:
                return torch_checkpoint(self._forward_impl, x, pos_k, use_reentrant=False)
            finally:
                self._set_recomputing(True)
        self._set_recomputing(False)
        return self._forward_impl(x, pos_k)


class SepDecStage(nn.Module):
    """Separation decoder stage: 3x (GlobalBlock + LocalBlock + CrossSpeakerAttention)."""

    def __init__(
        self,
        num_spks: int,
        in_channels: int,
        num_heads: int,
        local_kernel_size: int,
        dropout_rate: float,
        upsampler: BaseUpsampler | None = None,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.num_spks = num_spks
        self.gradient_checkpointing = gradient_checkpointing

        self.g_block_1 = GlobalBlock(in_channels, num_heads, dropout_rate, upsampler=upsampler)
        self.l_block_1 = LocalBlock(in_channels, local_kernel_size, dropout_rate)
        self.spk_attn_1 = CrossSpeakerAttention(in_channels, num_heads, dropout_rate)

        self.g_block_2 = GlobalBlock(in_channels, num_heads, dropout_rate, upsampler=upsampler)
        self.l_block_2 = LocalBlock(in_channels, local_kernel_size, dropout_rate)
        self.spk_attn_2 = CrossSpeakerAttention(in_channels, num_heads, dropout_rate)

        self.g_block_3 = GlobalBlock(in_channels, num_heads, dropout_rate, upsampler=upsampler)
        self.l_block_3 = LocalBlock(in_channels, local_kernel_size, dropout_rate)
        self.spk_attn_3 = CrossSpeakerAttention(in_channels, num_heads, dropout_rate)

    def _set_recomputing(self, flag: bool) -> None:
        self.l_block_1.cla.recomputing = flag
        self.l_block_2.cla.recomputing = flag
        self.l_block_3.cla.recomputing = flag

    def _forward_impl(self, x: torch.Tensor, pos_k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.g_block_1(x, pos_k)
        x = self.l_block_1(x.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
        x = self.spk_attn_1(x, self.num_spks)

        x = self.g_block_2(x, pos_k)
        x = self.l_block_2(x.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
        x = self.spk_attn_2(x, self.num_spks)

        x = self.g_block_3(x, pos_k)
        x = self.l_block_3(x.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
        x = self.spk_attn_3(x, self.num_spks)

        return x, x

    def forward(self, x: torch.Tensor, pos_k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.training and self.gradient_checkpointing:
            self._set_recomputing(False)
            try:
                return torch_checkpoint(self._forward_impl, x, pos_k, use_reentrant=False)
            finally:
                self._set_recomputing(True)
        self._set_recomputing(False)
        return self._forward_impl(x, pos_k)
