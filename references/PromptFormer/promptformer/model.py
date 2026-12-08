from __future__ import annotations

import torch
import torch.nn.functional as F

from .modules import AudioDecoder, AudioEncoder, FeatureProjector, OutputLayer, Separator


class PromptFormer(torch.nn.Module):
    """Prompt-conditioned, time-domain model for two-speaker separation."""

    def __init__(self, config: dict):
        super().__init__()
        model_config = config["model"]
        separator_config = model_config["separator"]
        self.num_stages = int(model_config["num_stages"])
        self.num_speakers = int(model_config["num_speakers"])
        if self.num_stages < 1:
            raise ValueError("model.num_stages must be positive")
        if self.num_speakers < 2:
            raise ValueError("model.num_speakers must be at least 2")

        self.audio_encoder = AudioEncoder(**model_config["audio_encoder"])
        self.feature_projector = FeatureProjector(**model_config["feature_projector"])
        self.separator = Separator(
            num_stages=self.num_stages,
            channels=int(model_config["feature_projector"]["out_channels"]),
            num_speakers=self.num_speakers,
            heads=int(separator_config["num_heads"]),
            max_position=int(separator_config["max_position"]),
            dropout=float(separator_config["dropout"]),
            local_kernel_size=int(separator_config["local_kernel_size"]),
            down_kernel_size=int(separator_config["down_kernel_size"]),
            prompt_config=separator_config["prompt"],
            dysample_config=separator_config["dysample"],
        )

        output_config = model_config["output_layer"]
        self.output_layer = OutputLayer(
            in_channels=int(output_config["in_channels"]),
            out_channels=int(output_config["out_channels"]),
            num_speakers=self.num_speakers,
            masking=bool(output_config.get("masking", False)),
        )
        self.audio_decoder = AudioDecoder(**model_config["audio_decoder"])

        self.aux_output_layers = torch.nn.ModuleList(
            [
                OutputLayer(
                    in_channels=int(output_config["in_channels"]),
                    out_channels=int(output_config["out_channels"]),
                    num_speakers=self.num_speakers,
                    masking=True,
                )
                for _ in range(self.num_stages)
            ]
        )
        self.aux_audio_decoders = torch.nn.ModuleList(
            [AudioDecoder(**model_config["audio_decoder"]) for _ in range(self.num_stages)]
        )

    def forward(
        self,
        mixture: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        encoded = self.audio_encoder(mixture)
        projected = self.feature_projector(encoded)
        separated, intermediate = self.separator(projected)

        main_latents = self.output_layer(separated, encoded)
        main_sources = [
            self.audio_decoder(main_latents[index])[..., : mixture.shape[-1]]
            for index in range(self.num_speakers)
        ]

        auxiliary_sources: list[list[torch.Tensor]] = []
        for stage_index, stage_features in enumerate(intermediate):
            stage_features = F.interpolate(
                stage_features,
                size=encoded.shape[-1],
                mode="nearest",
            )
            stage_latents = self.aux_output_layers[stage_index](stage_features, encoded)
            stage_sources = [
                self.aux_audio_decoders[stage_index](stage_latents[speaker_index])[
                    ..., : mixture.shape[-1]
                ]
                for speaker_index in range(self.num_speakers)
            ]
            auxiliary_sources.append(stage_sources)

        return main_sources, auxiliary_sources


def build_model(config: dict) -> PromptFormer:
    return PromptFormer(config)
