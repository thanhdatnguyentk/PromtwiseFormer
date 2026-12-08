"""Clean-room SepReformer-B (ESSD) model assembly."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import RelativePositionalEncoding, SepDecStage, SepEncStage
from .encoder_decoder import AudioDecoder, AudioEncoder, FeatureProjector, OutputHead
from .splitters import BaseSpeakerSplitter, build_splitter
from .upsamplers import BaseUpsampler, build_upsampler


class Separator(nn.Module):
    """Multi-scale Early-Split with Shared Decoder (ESSD) separation backbone."""

    def __init__(
        self,
        num_stages: int,
        relative_pe_cfg: dict,
        enc_stage_cfg: dict,
        dec_stage_cfg: dict,
        splitter: BaseSpeakerSplitter,
        upsampler: BaseUpsampler | None = None,
        num_spks: int = 2,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.num_stages = num_stages
        self.num_spks = num_spks
        self.pos_emb = RelativePositionalEncoding(
            in_channels=int(relative_pe_cfg["in_channels"]),
            num_heads=int(relative_pe_cfg["num_heads"]),
            maxlen=int(relative_pe_cfg["maxlen"]),
            embed_v=bool(relative_pe_cfg.get("embed_v", False)),
        )
        self.upsampler = upsampler if upsampler is not None else build_upsampler({"type": "nearest"})

        enc_channels = int(relative_pe_cfg["in_channels"])
        self.enc_stages = nn.ModuleList(
            [
                SepEncStage(
                    in_channels=enc_channels,
                    num_heads=int(enc_stage_cfg["num_heads"]),
                    local_kernel_size=int(enc_stage_cfg["local_kernel_size"]),
                    dropout_rate=float(enc_stage_cfg["dropout"]),
                    down_kernel_size=int(enc_stage_cfg["down_kernel_size"]),
                    down_conv=True,
                    upsampler=self.upsampler,
                    gradient_checkpointing=gradient_checkpointing,
                )
                for _ in range(num_stages)
            ]
        )

        self.bottleneck = SepEncStage(
            in_channels=enc_channels,
            num_heads=int(enc_stage_cfg["num_heads"]),
            local_kernel_size=int(enc_stage_cfg["local_kernel_size"]),
            dropout_rate=float(enc_stage_cfg["dropout"]),
            down_kernel_size=int(enc_stage_cfg["down_kernel_size"]),
            down_conv=False,
            upsampler=self.upsampler,
            gradient_checkpointing=gradient_checkpointing,
        )

        # Single shared splitter across all skip connections and bottleneck (prevents +263,680 extra params).
        self.splitter = splitter

        self.simple_fusion = nn.ModuleList(
            [nn.Conv1d(enc_channels * 2, enc_channels, kernel_size=1) for _ in range(num_stages)]
        )
        self.dec_stages = nn.ModuleList(
            [
                SepDecStage(
                    num_spks=num_spks,
                    in_channels=enc_channels,
                    num_heads=int(dec_stage_cfg["num_heads"]),
                    local_kernel_size=int(dec_stage_cfg["local_kernel_size"]),
                    dropout_rate=float(dec_stage_cfg["dropout"]),
                    upsampler=self.upsampler,
                    gradient_checkpointing=gradient_checkpointing,
                )
                for _ in range(num_stages)
            ]
        )

    def pad_signal(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        elif x.dim() == 2:
            x = x.unsqueeze(1)
        elif x.dim() != 3:
            raise RuntimeError(f"Separator expects 1D/2D/3D tensor, got {x.dim()}D")

        factor = 2 ** self.num_stages
        batch_size, channels, nframe = x.shape
        padded_len = (nframe // factor + 1) * factor
        rest = 0 if nframe % factor == 0 else padded_len - nframe
        if rest > 0:
            pad = x.new_zeros(batch_size, channels, rest)
            x = torch.cat([x, pad], dim=-1)
        return x, rest

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x, _ = self.pad_signal(features)
        len_x = x.shape[-1]
        pos_seq = torch.arange(0, len_x // (2 ** self.num_stages), dtype=torch.long, device=x.device)
        pos_seq = pos_seq[:, None] - pos_seq[None, :]
        pos_k, _ = self.pos_emb(pos_seq)

        skips: list[torch.Tensor] = []
        for idx in range(self.num_stages):
            x, skip_i = self.enc_stages[idx](x, pos_k)
            skips.append(self.splitter(skip_i))

        x, _ = self.bottleneck(x, pos_k)
        x = self.splitter(x)

        each_stage_outputs: list[torch.Tensor] = []
        for idx in range(self.num_stages):
            each_stage_outputs.append(x)
            idx_en = self.num_stages - (idx + 1)
            x = self.upsampler(x, skips[idx_en].shape[-1])
            x = torch.cat([x, skips[idx_en]], dim=1)
            x = self.simple_fusion[idx](x)
            x, _ = self.dec_stages[idx](x, pos_k)

        return x, each_stage_outputs


class SepReformer(nn.Module):
    """Complete clean-room SepReformer-B architecture with optional auxiliary training heads."""

    def __init__(self, model_cfg: dict, gradient_checkpointing: bool = False):
        super().__init__()
        self.num_stages = int(model_cfg["num_stages"])
        self.num_spks = int(model_cfg["num_spks"])

        enc_cfg = model_cfg["audio_encoder"]
        self.audio_encoder = AudioEncoder(
            in_channels=int(enc_cfg["in_channels"]),
            out_channels=int(enc_cfg["out_channels"]),
            kernel_size=int(enc_cfg["kernel_size"]),
            stride=int(enc_cfg["stride"]),
            groups=int(enc_cfg["groups"]),
            bias=bool(enc_cfg["bias"]),
        )

        proj_cfg = model_cfg["feature_projector"]
        self.feature_projector = FeatureProjector(
            in_channels=int(proj_cfg["in_channels"]),
            out_channels=int(proj_cfg["out_channels"]),
            kernel_size=int(proj_cfg["kernel_size"]),
            bias=bool(proj_cfg["bias"]),
        )

        sep_cfg = model_cfg["separator"]
        splitter = build_splitter(sep_cfg["splitter"])
        upsampler = build_upsampler(sep_cfg["upsampler"])
        self.separator = Separator(
            num_stages=int(sep_cfg["num_stages"]),
            relative_pe_cfg=sep_cfg["relative_pe"],
            enc_stage_cfg=sep_cfg["enc_stage"],
            dec_stage_cfg=sep_cfg["dec_stage"],
            splitter=splitter,
            upsampler=upsampler,
            num_spks=self.num_spks,
            gradient_checkpointing=gradient_checkpointing,
        )

        out_cfg = model_cfg["output_layer"]
        self.out_layer = OutputHead(
            in_channels=int(out_cfg["in_channels"]),
            out_channels=int(out_cfg["out_channels"]),
            num_spks=int(out_cfg["num_spks"]),
            masking=False,
        )

        dec_cfg = model_cfg["audio_decoder"]
        self.audio_decoder = AudioDecoder(
            in_channels=int(dec_cfg["in_channels"]),
            out_channels=int(dec_cfg["out_channels"]),
            kernel_size=int(dec_cfg["kernel_size"]),
            stride=int(dec_cfg["stride"]),
            bias=bool(dec_cfg["bias"]),
        )

        self.aux_out_layers = nn.ModuleList(
            [
                OutputHead(
                    in_channels=int(out_cfg["in_channels"]),
                    out_channels=int(out_cfg["out_channels"]),
                    num_spks=int(out_cfg["num_spks"]),
                    masking=True,
                )
                for _ in range(self.num_stages)
            ]
        )
        self.aux_decoders = nn.ModuleList(
            [
                AudioDecoder(
                    in_channels=int(dec_cfg["in_channels"]),
                    out_channels=int(dec_cfg["out_channels"]),
                    kernel_size=int(dec_cfg["kernel_size"]),
                    stride=int(dec_cfg["stride"]),
                    bias=bool(dec_cfg["bias"]),
                )
                for _ in range(self.num_stages)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool | None = None,
    ) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        if return_aux is None:
            return_aux = self.training

        encoder_output = self.audio_encoder(x)
        projected_feature = self.feature_projector(encoder_output)
        last_stage_output, each_stage_outputs = self.separator(projected_feature)

        out_layer_output = self.out_layer(last_stage_output, encoder_output)
        audio = [self.audio_decoder(out_layer_output[spk]) for spk in range(self.num_spks)]

        if not return_aux:
            return audio, []

        audio_aux: list[list[torch.Tensor]] = []
        target_seq_len = x.shape[-1]
        enc_frames = encoder_output.shape[-1]
        for idx, stage_feat in enumerate(each_stage_outputs):
            upsampled = F.interpolate(stage_feat, size=enc_frames, mode="nearest")
            stage_out = self.aux_out_layers[idx](upsampled, encoder_output)
            audio_aux.append(
                [self.aux_decoders[idx](stage_out[spk])[..., :target_seq_len] for spk in range(self.num_spks)]
            )

        return audio, audio_aux

    def count_parameters(self, include_aux: bool = False) -> int:
        if include_aux:
            return sum(p.numel() for p in self.parameters())
        aux_ids = {id(p) for p in self.aux_out_layers.parameters()} | {id(p) for p in self.aux_decoders.parameters()}
        return sum(p.numel() for p in self.parameters() if id(p) not in aux_ids)


def build_model(cfg: dict) -> SepReformer:
    """Construct SepReformer from full experiment config dictionary."""
    grad_ckpt = bool(cfg.get("runtime", {}).get("gradient_checkpointing", False))
    return SepReformer(cfg["model"], gradient_checkpointing=grad_ckpt)
