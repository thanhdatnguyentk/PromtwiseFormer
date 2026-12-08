"""Explicit 1-to-1 state_dict mapper from official SepReformer checkpoints to clean SepReformer."""

from __future__ import annotations

from pathlib import Path
import torch


def map_official_key(key: str) -> str:
    """Translate a single official SepReformer state_dict key to our clean-room key."""
    if key.startswith("module."):
        key = key[len("module.") :]

    replacements = [
        ("separator.bottleneck_G.", "separator.bottleneck."),
        ("separator.spk_split_block.linear.", "separator.splitter.proj."),
        ("separator.spk_split_block.norm.", "separator.splitter.norm."),
        ("out_layer.end_conv1x1.", "out_layer.end_proj."),
        ("out_layer_bn.", "aux_out_layers."),
        (".end_conv1x1.", ".end_proj."),
        ("decoder_bn.", "aux_decoders."),
        (".block.ega.block.self_attn.", ".ega.self_attn."),
        (".block.ega.block.linear.", ".ega.gate."),
        (".block.gcfn.", ".gcfn."),
        (".block.cla.", ".cla."),
        (".Layer_scale.", ".layer_scale."),
        (".cla.BN.", ".cla.bn."),
        (".downconv.BN.", ".downconv.bn."),
    ]
    mapped = key
    for old, new in replacements:
        mapped = mapped.replace(old, new)
    return mapped


def map_official_state_dict(
    official_state_dict: dict[str, torch.Tensor],
    clean_model: torch.nn.Module,
) -> dict[str, torch.Tensor]:
    """
    Map an official SepReformer `state_dict` to `clean_model`'s exact key space.

    Raises AssertionError / RuntimeError on any missing, unexpected, or shape-mismatched key.
    """
    clean_state = clean_model.state_dict()
    mapped: dict[str, torch.Tensor] = {}

    for off_key, tensor in official_state_dict.items():
        clean_key = map_official_key(off_key)
        if clean_key not in clean_state:
            raise KeyError(f"Mapped key {clean_key!r} (from {off_key!r}) not found in clean_model")
        if clean_state[clean_key].shape != tensor.shape:
            raise ValueError(
                f"Shape mismatch for {clean_key!r}: expected {clean_state[clean_key].shape}, got {tensor.shape}"
            )
        mapped[clean_key] = tensor

    missing = set(clean_state.keys()) - set(mapped.keys())
    if missing:
        raise KeyError(f"Clean model keys missing from official checkpoint: {sorted(missing)[:10]}")

    return mapped


def load_official_checkpoint(
    clean_model: torch.nn.Module,
    ckpt_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> dict:
    """Load official `epoch.XXXX.pth` into `clean_model` with strict 1-to-1 verification."""
    ckpt = torch.load(str(ckpt_path), map_location=map_location, weights_only=False)
    raw_sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    mapped_sd = map_official_state_dict(raw_sd, clean_model)
    clean_model.load_state_dict(mapped_sd, strict=True)
    return ckpt if isinstance(ckpt, dict) else {"model_state_dict": raw_sd}
