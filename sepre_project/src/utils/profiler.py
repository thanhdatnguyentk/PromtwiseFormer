"""Parameter and MACs profiler for SepReformer (1s inference vs 2s train+aux)."""

from __future__ import annotations

import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode
import yaml

from src.models.sepreformer import SepReformer, build_model


class _InferenceOnlyWrapper(nn.Module):
    def __init__(self, model: SepReformer):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        audio, _ = self.model(x, return_aux=False)
        return audio


class _TrainAuxWrapper(nn.Module):
    def __init__(self, model: SepReformer):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        return self.model(x, return_aux=True)


def _measure_macs_flop_counter(module: nn.Module, sample_len: int, device: torch.device) -> float:
    x = torch.randn(1, sample_len, device=device)
    with torch.no_grad():
        with FlopCounterMode(display=False) as fcm:
            module(x)
    # 1 MAC = 2 FLOPs (multiply + accumulate)
    return float(fcm.get_total_flops()) / 2.0 / 1.0e9


def profile_model(model: SepReformer, device: str | torch.device = "cpu") -> dict[str, float | int]:
    """Compute exact inference/total parameters and MACs for 1s inference and 2s train+aux."""
    dev = torch.device(device)
    was_training = model.training
    model = model.to(dev)
    model.eval()

    params_inference = model.count_parameters(include_aux=False)
    params_total = model.count_parameters(include_aux=True)

    macs_1s_inf = _measure_macs_flop_counter(_InferenceOnlyWrapper(model), sample_len=8000, device=dev)
    macs_2s_aux = _measure_macs_flop_counter(_TrainAuxWrapper(model), sample_len=16000, device=dev)

    ptflops_2s_aux = None
    try:
        from ptflops import get_model_complexity_info

        macs_val, _ = get_model_complexity_info(
            _TrainAuxWrapper(model),
            (16000,),
            as_strings=False,
            print_per_layer_stat=False,
            verbose=False,
        )
        if macs_val is not None:
            ptflops_2s_aux = float(macs_val) / 1.0e9
    except Exception:
        ptflops_2s_aux = None

    if was_training:
        model.train()

    return {
        "params_inference": int(params_inference),
        "params_total_with_aux": int(params_total),
        "macs_1s_inference_g": round(macs_1s_inf, 3),
        "macs_2s_with_aux_g": round(macs_2s_aux, 3),
        "ptflops_2s_with_aux_g": round(ptflops_2s_aux, 3) if ptflops_2s_aux is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile clean-room SepReformer parameters and MACs.")
    parser.add_argument("--config", type=Path, default=Path("configs/a0_sepreformer_b.yaml"))
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model = build_model(cfg)
    stats = profile_model(model, device=args.device)
    print(f"Inference params        : {stats['params_inference']:,}")
    print(f"Total params (+ aux)    : {stats['params_total_with_aux']:,}")
    print(f"Inference MACs (1s/8kHz): {stats['macs_1s_inference_g']:.2f} G MACs/s")
    print(f"Train+Aux MACs (2s/8kHz): {stats['macs_2s_with_aux_g']:.2f} G MACs")
    if stats["ptflops_2s_with_aux_g"] is not None:
        print(f"ptflops (+aux, 2s)      : {stats['ptflops_2s_with_aux_g']:.2f} G MACs")


if __name__ == "__main__":
    main()
