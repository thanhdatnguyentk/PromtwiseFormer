from __future__ import annotations

import math

import torch
import torch.nn.functional as F


class LayerScale(torch.nn.Module):
    """Learnable residual scaling."""

    def __init__(self, dims: int, channels: int, init_value: float = 1.0e-5):
        super().__init__()
        shapes = {1: (channels,), 2: (1, channels), 3: (1, 1, channels)}
        if dims not in shapes:
            raise ValueError(f"Unsupported LayerScale rank: {dims}")
        self.scale = torch.nn.Parameter(torch.full(shapes[dims], init_value))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs * self.scale


class GatedConvolutionalFeedForward(torch.nn.Module):
    """Gated convolutional feed-forward block used throughout the separator."""

    def __init__(self, channels: int, dropout: float):
        super().__init__()
        self.pre = torch.nn.Sequential(
            torch.nn.LayerNorm(channels),
            torch.nn.Linear(channels, channels * 6),
        )
        self.depthwise = torch.nn.Conv1d(
            channels * 6,
            channels * 6,
            kernel_size=3,
            padding=1,
            groups=channels * 6,
        )
        self.post = torch.nn.Sequential(
            torch.nn.GLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(channels * 3, channels),
            torch.nn.Dropout(dropout),
        )
        self.scale = LayerScale(dims=3, channels=channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = self.pre(inputs)
        hidden = self.depthwise(hidden.transpose(1, 2)).transpose(1, 2)
        return inputs + self.scale(self.post(hidden))


class DySample1DUpsampler(torch.nn.Module):
    """Static-scope, group-wise DySample adaptation for temporal features."""

    def __init__(
        self,
        channels: int,
        groups: int = 4,
        scope_factor: float = 0.25,
        align_corners: bool = False,
        padding_mode: str = "border",
    ):
        super().__init__()
        if channels % groups != 0:
            raise ValueError(
                f"Feature channels ({channels}) must be divisible by DySample groups ({groups})"
            )
        if padding_mode not in {"zeros", "border", "reflection"}:
            raise ValueError(f"Unsupported grid_sample padding mode: {padding_mode}")

        self.groups = groups
        self.scope_factor = float(scope_factor)
        self.align_corners = bool(align_corners)
        self.padding_mode = padding_mode
        self.offset_proj = torch.nn.Conv1d(channels, groups, kernel_size=1, bias=True)
        torch.nn.init.zeros_(self.offset_proj.weight)
        torch.nn.init.zeros_(self.offset_proj.bias)

    def forward(self, inputs: torch.Tensor, target_length: int) -> torch.Tensor:
        if inputs.ndim != 3:
            raise ValueError(f"DySample-1D expects [B, C, T], got {tuple(inputs.shape)}")
        if target_length < 1:
            raise ValueError("target_length must be positive")

        batch, channels, source_length = inputs.shape
        offsets = self.scope_factor * self.offset_proj(inputs)
        offsets = F.interpolate(offsets, size=target_length, mode="linear", align_corners=False)

        output_index = torch.arange(target_length, dtype=inputs.dtype, device=inputs.device)
        base_position = (output_index + 0.5) * source_length / target_length - 0.5
        sample_position = base_position.view(1, 1, target_length) + offsets

        if self.align_corners:
            denominator = max(source_length - 1, 1)
            grid_x = 2.0 * sample_position / denominator - 1.0
        else:
            grid_x = 2.0 * (sample_position + 0.5) / source_length - 1.0

        channels_per_group = channels // self.groups
        grouped = inputs.reshape(batch * self.groups, channels_per_group, 1, source_length)
        grid_x = grid_x.reshape(batch * self.groups, 1, target_length)
        grid = torch.stack((grid_x, torch.zeros_like(grid_x)), dim=-1)

        sampled = F.grid_sample(
            grouped,
            grid,
            mode="bilinear",
            padding_mode=self.padding_mode,
            align_corners=self.align_corners,
        )
        return sampled.squeeze(2).reshape(batch, channels, target_length)


class MultiHeadAttention(torch.nn.Module):
    def __init__(self, heads: int, channels: int, dropout: float):
        super().__init__()
        if channels % heads != 0:
            raise ValueError("channels must be divisible by heads")

        self.heads = heads
        self.head_dim = channels // heads
        self.norm = torch.nn.LayerNorm(channels)
        self.q_proj = torch.nn.Linear(channels, channels)
        self.k_proj = torch.nn.Linear(channels, channels)
        self.v_proj = torch.nn.Linear(channels, channels)
        self.out_proj = torch.nn.Linear(channels, channels)
        self.dropout = torch.nn.Dropout(dropout)
        self.scale = LayerScale(dims=3, channels=channels)

    def forward(
        self,
        inputs: torch.Tensor,
        relative_keys: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch = inputs.size(0)
        normalized = self.norm(inputs)
        query = self.q_proj(normalized).view(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        key = self.k_proj(normalized).view(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        value = self.v_proj(normalized).view(batch, -1, self.heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(query, key.transpose(-2, -1))
        if relative_keys is not None:
            reshaped_query = query.contiguous().view(batch * self.heads, -1, self.head_dim)
            reshaped_query = reshaped_query.transpose(0, 1)
            relative_scores = torch.matmul(reshaped_query, relative_keys.transpose(-2, -1))
            relative_scores = relative_scores.transpose(0, 1).view(
                batch,
                self.heads,
                relative_keys.size(0),
                relative_keys.size(1),
            )
            scores = scores + relative_scores
        scores = scores / math.sqrt(self.head_dim)

        blocked = None
        if mask is not None:
            blocked = mask.unsqueeze(1).eq(0)
            scores = scores.masked_fill(blocked, torch.finfo(scores.dtype).min)

        attention = torch.softmax(scores, dim=-1)
        if blocked is not None:
            attention = attention.masked_fill(blocked, 0.0)
        attention = self.dropout(attention)

        outputs = torch.matmul(attention, value)
        outputs = outputs.transpose(1, 2).contiguous().view(batch, -1, self.heads * self.head_dim)
        return self.scale(self.dropout(self.out_proj(outputs)))


class EfficientGlobalAttention(torch.nn.Module):
    """Pooled global attention followed by learned static DySample upsampling."""

    def __init__(
        self,
        channels: int,
        heads: int,
        dropout: float,
        dysample_config: dict,
    ):
        super().__init__()
        self.attn = MultiHeadAttention(heads=heads, channels=channels, dropout=dropout)
        self.upsampler = DySample1DUpsampler(channels=channels, **dysample_config)
        self.gate = torch.nn.Sequential(
            torch.nn.LayerNorm(channels),
            torch.nn.Linear(channels, channels),
            torch.nn.Sigmoid(),
        )

    def forward(self, inputs: torch.Tensor, relative_keys: torch.Tensor) -> torch.Tensor:
        pooled_length = relative_keys.shape[0]
        pooled = F.adaptive_avg_pool1d(inputs, output_size=pooled_length)
        pooled = self.attn(pooled.transpose(1, 2), relative_keys)
        pooled = self.upsampler(pooled.transpose(1, 2), target_length=inputs.shape[-1])

        time_major = inputs.transpose(1, 2)
        return time_major + self.gate(time_major) * pooled.transpose(1, 2)


class ConvolutionalLocalAttention(torch.nn.Module):
    def __init__(self, channels: int, kernel_size: int, dropout: float):
        super().__init__()
        self.norm = torch.nn.LayerNorm(channels)
        self.linear1 = torch.nn.Linear(channels, channels * 2)
        self.glu = torch.nn.GLU()
        self.depthwise = torch.nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding="same",
            groups=channels,
        )
        self.linear2 = torch.nn.Linear(channels, channels * 2)
        self.batch_norm = torch.nn.BatchNorm1d(channels * 2)
        self.linear3 = torch.nn.Sequential(
            torch.nn.GELU(),
            torch.nn.Linear(channels * 2, channels),
            torch.nn.Dropout(dropout),
        )
        self.scale = LayerScale(dims=3, channels=channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = self.glu(self.linear1(self.norm(inputs)))
        hidden = self.depthwise(hidden.transpose(1, 2)).transpose(1, 2)
        hidden = self.linear2(hidden).transpose(1, 2)
        hidden = self.batch_norm(hidden).transpose(1, 2)
        return inputs + self.scale(self.linear3(hidden))


class GlobalBlock(torch.nn.Module):
    def __init__(
        self,
        channels: int,
        heads: int,
        dropout: float,
        dysample_config: dict,
    ):
        super().__init__()
        self.global_module = EfficientGlobalAttention(
            channels=channels,
            heads=heads,
            dropout=dropout,
            dysample_config=dysample_config,
        )
        self.gcfn = GatedConvolutionalFeedForward(channels=channels, dropout=dropout)

    def forward(self, inputs: torch.Tensor, relative_keys: torch.Tensor) -> torch.Tensor:
        outputs = self.global_module(inputs, relative_keys)
        return self.gcfn(outputs).transpose(1, 2)


class LocalBlock(torch.nn.Module):
    def __init__(self, channels: int, kernel_size: int, dropout: float):
        super().__init__()
        self.cla = ConvolutionalLocalAttention(
            channels=channels,
            kernel_size=kernel_size,
            dropout=dropout,
        )
        self.gcfn = GatedConvolutionalFeedForward(channels=channels, dropout=dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.gcfn(self.cla(inputs))


class SpeakerAttention(torch.nn.Module):
    def __init__(self, channels: int, heads: int, dropout: float):
        super().__init__()
        self.attn = MultiHeadAttention(heads=heads, channels=channels, dropout=dropout)
        self.ffn = GatedConvolutionalFeedForward(channels=channels, dropout=dropout)

    def forward(self, inputs: torch.Tensor, num_speakers: int) -> torch.Tensor:
        batch_speakers, channels, frames = inputs.shape
        batch = batch_speakers // num_speakers
        outputs = inputs.view(batch, num_speakers, channels, frames)
        outputs = outputs.permute(0, 3, 1, 2).contiguous().view(-1, num_speakers, channels)
        outputs = outputs + self.attn(outputs)
        outputs = outputs.view(batch, frames, num_speakers, channels)
        outputs = outputs.permute(0, 2, 3, 1).contiguous()
        outputs = outputs.view(batch_speakers, channels, frames)
        return self.ffn(outputs.transpose(1, 2)).transpose(1, 2)


class AudioEncoder(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        groups: int,
        bias: bool,
    ):
        super().__init__()
        self.conv = torch.nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=groups,
            bias=bias,
        )
        self.act = torch.nn.GELU()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim == 1:
            inputs = inputs.unsqueeze(0)
        if inputs.ndim == 2:
            inputs = inputs.unsqueeze(1)
        return self.act(self.conv(inputs))


class FeatureProjector(torch.nn.Module):
    def __init__(
        self,
        num_channels: int,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        bias: bool,
    ):
        super().__init__()
        self.norm = torch.nn.GroupNorm(num_groups=1, num_channels=num_channels, eps=1.0e-8)
        self.conv = torch.nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            bias=bias,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.conv(self.norm(inputs))


class RelativePositionalEncoding(torch.nn.Module):
    def __init__(self, channels: int, heads: int, max_length: int):
        super().__init__()
        self.max_length = max_length
        self.embedding_dim = channels // heads
        self.pe_k = torch.nn.Embedding(2 * max_length, self.embedding_dim)

    def forward(self, relative_positions: torch.Tensor) -> torch.Tensor:
        positions = relative_positions.clone().clamp_(-self.max_length, self.max_length - 1)
        return self.pe_k(positions + self.max_length)


class Downsample(torch.nn.Module):
    def __init__(self, channels: int, kernel_size: int):
        super().__init__()
        self.down = torch.nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            stride=2,
            padding=(kernel_size - 1) // 2,
            groups=channels,
        )
        self.bn = torch.nn.BatchNorm1d(channels)
        self.act = torch.nn.GELU()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.down(inputs.transpose(1, 2)))).transpose(1, 2)


class EncoderStage(torch.nn.Module):
    def __init__(
        self,
        channels: int,
        heads: int,
        dropout: float,
        local_kernel_size: int,
        down_kernel_size: int,
        downsample: bool,
        dysample_config: dict,
    ):
        super().__init__()
        global_kwargs = {
            "channels": channels,
            "heads": heads,
            "dropout": dropout,
            "dysample_config": dysample_config,
        }
        local_kwargs = {
            "channels": channels,
            "kernel_size": local_kernel_size,
            "dropout": dropout,
        }
        self.g1 = GlobalBlock(**global_kwargs)
        self.l1 = LocalBlock(**local_kwargs)
        self.g2 = GlobalBlock(**global_kwargs)
        self.l2 = LocalBlock(**local_kwargs)
        self.down = Downsample(channels, down_kernel_size) if downsample else None

    def forward(
        self,
        inputs: torch.Tensor,
        relative_keys: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.g1(inputs, relative_keys)
        outputs = self.l1(outputs.transpose(1, 2)).transpose(1, 2)
        outputs = self.g2(outputs, relative_keys)
        outputs = self.l2(outputs.transpose(1, 2)).transpose(1, 2)
        skip = outputs
        if self.down is not None:
            outputs = self.down(outputs.transpose(1, 2)).transpose(1, 2)
        return outputs, skip


class PromptSpeakerSplit(torch.nn.Module):
    """Create speaker-specific features with learned prompt-to-audio attention."""

    def __init__(
        self,
        channels: int,
        num_speakers: int,
        num_tokens: int,
        hidden_scale: int = 4,
        init_std: float = 2.0e-2,
        refine_kernel_size: int = 3,
    ):
        super().__init__()
        if num_tokens < 1:
            raise ValueError("num_tokens must be positive")
        if refine_kernel_size % 2 == 0:
            raise ValueError("refine_kernel_size must be odd")

        self.num_speakers = num_speakers
        self.channels = channels
        self.num_tokens = num_tokens
        self.lat_norm = torch.nn.LayerNorm(channels)
        self.prompt_norm = torch.nn.LayerNorm(channels)
        self.prompts = torch.nn.Parameter(
            torch.randn(num_speakers, num_tokens, channels) * init_std
        )
        self.prompt_positions = torch.nn.Parameter(torch.randn(1, num_tokens, channels) * init_std)

        self.q_proj = torch.nn.Linear(channels, channels)
        self.k_proj = torch.nn.Linear(channels, channels)
        self.v_proj = torch.nn.Linear(channels, channels)
        self.condition = torch.nn.Sequential(
            torch.nn.Linear(channels, hidden_scale * channels),
            torch.nn.GELU(),
            torch.nn.Linear(hidden_scale * channels, 2 * channels),
        )
        self.refine = torch.nn.Sequential(
            torch.nn.GroupNorm(1, channels, eps=1.0e-8),
            torch.nn.Conv1d(
                channels,
                channels,
                kernel_size=refine_kernel_size,
                padding=refine_kernel_size // 2,
                groups=channels,
            ),
            torch.nn.GELU(),
            torch.nn.Conv1d(channels, channels, kernel_size=1),
        )
        self.output_norm = torch.nn.GroupNorm(1, channels, eps=1.0e-8)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch, channels, frames = inputs.shape
        time_features = self.lat_norm(inputs.transpose(1, 2))

        prompts = self.prompt_norm(self.prompts) + self.prompt_positions
        prompts = prompts.unsqueeze(0).expand(batch, -1, -1, -1)
        query = self.q_proj(prompts)
        key = self.k_proj(time_features)
        value = self.v_proj(time_features)

        scores = torch.matmul(query, key.unsqueeze(1).transpose(-2, -1))
        attention = torch.softmax(scores / math.sqrt(self.channels), dim=-1)
        speaker_summary = torch.matmul(attention, value.unsqueeze(1)).mean(dim=2)
        prompt_anchor = prompts.mean(dim=2)
        gamma, beta = self.condition(speaker_summary + prompt_anchor).chunk(2, dim=-1)

        speaker_features = inputs.unsqueeze(1).expand(-1, self.num_speakers, -1, -1)
        time_gate = 1.0 + attention.mean(dim=2).unsqueeze(2)
        outputs = speaker_features * (1.0 + gamma.unsqueeze(-1)) * time_gate
        outputs = outputs + beta.unsqueeze(-1)
        outputs = outputs.contiguous().view(batch * self.num_speakers, channels, frames)
        return self.output_norm(outputs + self.refine(outputs))


class DecoderStage(torch.nn.Module):
    def __init__(
        self,
        channels: int,
        heads: int,
        dropout: float,
        local_kernel_size: int,
        num_speakers: int,
        dysample_config: dict,
    ):
        super().__init__()
        global_kwargs = {
            "channels": channels,
            "heads": heads,
            "dropout": dropout,
            "dysample_config": dysample_config,
        }
        local_kwargs = {
            "channels": channels,
            "kernel_size": local_kernel_size,
            "dropout": dropout,
        }
        speaker_kwargs = {
            "channels": channels,
            "heads": heads,
            "dropout": dropout,
        }

        self.g1 = GlobalBlock(**global_kwargs)
        self.l1 = LocalBlock(**local_kwargs)
        self.s1 = SpeakerAttention(**speaker_kwargs)
        self.g2 = GlobalBlock(**global_kwargs)
        self.l2 = LocalBlock(**local_kwargs)
        self.s2 = SpeakerAttention(**speaker_kwargs)
        self.g3 = GlobalBlock(**global_kwargs)
        self.l3 = LocalBlock(**local_kwargs)
        self.s3 = SpeakerAttention(**speaker_kwargs)
        self.num_speakers = num_speakers

    def forward(self, inputs: torch.Tensor, relative_keys: torch.Tensor) -> torch.Tensor:
        outputs = self.g1(inputs, relative_keys)
        outputs = self.l1(outputs.transpose(1, 2)).transpose(1, 2)
        outputs = self.s1(outputs, self.num_speakers)
        outputs = self.g2(outputs, relative_keys)
        outputs = self.l2(outputs.transpose(1, 2)).transpose(1, 2)
        outputs = self.s2(outputs, self.num_speakers)
        outputs = self.g3(outputs, relative_keys)
        outputs = self.l3(outputs.transpose(1, 2)).transpose(1, 2)
        return self.s3(outputs, self.num_speakers)


class ConcatSkipFusion(torch.nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.fusion = torch.nn.Conv1d(channels * 2, channels, kernel_size=1)

    def forward(self, inputs: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.fusion(torch.cat([inputs, skip], dim=1))


class Separator(torch.nn.Module):
    """PromptFormer separator with shared prompts and static DySample-1D."""

    def __init__(
        self,
        num_stages: int,
        channels: int,
        num_speakers: int,
        heads: int,
        max_position: int,
        dropout: float,
        local_kernel_size: int,
        down_kernel_size: int,
        prompt_config: dict,
        dysample_config: dict,
    ):
        super().__init__()
        self.num_stages = num_stages
        self.num_speakers = num_speakers
        self.positional_encoding = RelativePositionalEncoding(
            channels=channels,
            heads=heads,
            max_length=max_position,
        )

        encoder_kwargs = {
            "channels": channels,
            "heads": heads,
            "dropout": dropout,
            "local_kernel_size": local_kernel_size,
            "down_kernel_size": down_kernel_size,
            "dysample_config": dysample_config,
        }
        self.encoder_stages = torch.nn.ModuleList(
            [
                EncoderStage(
                    **encoder_kwargs,
                    downsample=True,
                )
                for _ in range(num_stages)
            ]
        )
        self.bottleneck = EncoderStage(
            **encoder_kwargs,
            downsample=False,
        )
        self.speaker_split = PromptSpeakerSplit(
            channels=channels,
            num_speakers=num_speakers,
            **prompt_config,
        )
        self.fusions = torch.nn.ModuleList([ConcatSkipFusion(channels) for _ in range(num_stages)])
        self.decoder_stages = torch.nn.ModuleList(
            [
                DecoderStage(
                    channels=channels,
                    heads=heads,
                    dropout=dropout,
                    local_kernel_size=local_kernel_size,
                    num_speakers=num_speakers,
                    dysample_config=dysample_config,
                )
                for _ in range(num_stages)
            ]
        )

    def _pad_to_pyramid(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim == 1:
            inputs = inputs.unsqueeze(0)
        if inputs.ndim == 2:
            inputs = inputs.unsqueeze(1)

        block_size = 2**self.num_stages
        remainder = inputs.shape[-1] % block_size
        if remainder:
            inputs = F.pad(inputs, (0, block_size - remainder))
        return inputs

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        outputs = self._pad_to_pyramid(inputs)
        bottleneck_length = outputs.shape[-1] // (2**self.num_stages)
        positions = torch.arange(bottleneck_length, device=outputs.device)
        relative_positions = positions[:, None] - positions[None, :]
        relative_keys = self.positional_encoding(relative_positions)

        skips: list[torch.Tensor] = []
        for stage in self.encoder_stages:
            outputs, skip = stage(outputs, relative_keys)
            skips.append(self.speaker_split(skip))

        outputs, _ = self.bottleneck(outputs, relative_keys)
        outputs = self.speaker_split(outputs)

        auxiliary_outputs: list[torch.Tensor] = []
        for index, decoder in enumerate(self.decoder_stages):
            auxiliary_outputs.append(outputs)
            skip = skips[-index - 1]
            outputs = F.interpolate(outputs, size=skip.shape[-1], mode="nearest")
            outputs = self.fusions[index](outputs, skip)
            outputs = decoder(outputs, relative_keys)

        return outputs, auxiliary_outputs


class Masking(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = torch.nn.ReLU()

    def forward(self, inputs: torch.Tensor, encoder_features: torch.Tensor) -> torch.Tensor:
        return self.gate(inputs) * encoder_features


class OutputLayer(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_speakers: int,
        masking: bool = False,
    ):
        super().__init__()
        self.masking = masking
        self.num_speakers = num_speakers
        self.mask = Masking()
        self.end = torch.nn.Sequential(
            torch.nn.Linear(out_channels, 4 * out_channels),
            torch.nn.GLU(),
            torch.nn.Linear(2 * out_channels, in_channels),
        )

    def forward(self, inputs: torch.Tensor, encoder_features: torch.Tensor) -> torch.Tensor:
        outputs = inputs[..., : encoder_features.shape[-1]]
        outputs = self.end(outputs.transpose(1, 2)).transpose(1, 2)
        batch_speakers, channels, frames = outputs.shape
        batch = batch_speakers // self.num_speakers

        if self.masking:
            expanded = encoder_features.unsqueeze(1).expand(
                batch,
                self.num_speakers,
                channels,
                frames,
            )
            expanded = expanded.contiguous().view(batch_speakers, channels, frames)
            outputs = self.mask(outputs, expanded)

        outputs = outputs.view(batch, self.num_speakers, channels, frames)
        return outputs.transpose(0, 1)


class AudioDecoder(torch.nn.ConvTranspose1d):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim == 2:
            inputs = inputs.unsqueeze(1)
        return super().forward(inputs).squeeze(1)
