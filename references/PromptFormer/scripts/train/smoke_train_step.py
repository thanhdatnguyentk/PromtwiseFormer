#!/usr/bin/env python3
from __future__ import annotations

import argparse

import torch

from promptformer.config import load_config
from promptformer.datasets import build_dataloaders
from promptformer.losses import MultiResolutionSTFTLoss, PermutationInvariantSISNRLoss
from promptformer.model import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one PromptFormer optimizer step on a real training batch."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device, for example cpu or cuda:0 (default: auto).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    config["dataloader"]["batch_size"] = 1
    config["dataloader"]["num_workers"] = 0
    device_name = (
        "cuda:0"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    device = torch.device(device_name)

    model = build_model(config).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-4)
    _, mixture, sources, keys = next(iter(build_dataloaders(config)["train"]))
    mixture = mixture.to(device)
    sources = [source.to(device) for source in sources]

    estimates, auxiliary_estimates = model(mixture)
    sisnr_loss = PermutationInvariantSISNRLoss(num_speakers=int(config["model"]["num_speakers"]))(
        estimates, sources
    )
    stft_loss = MultiResolutionSTFTLoss(
        device=device,
        resolutions=config["loss"]["multi_resolution_stft"],
        num_speakers=int(config["model"]["num_speakers"]),
    )
    auxiliary_loss = sum(
        stft_loss(stage_estimates, sources) for stage_estimates in auxiliary_estimates
    ) / len(auxiliary_estimates)
    loss = (0.6 * sisnr_loss + 0.4 * auxiliary_loss) / int(config["model"]["num_speakers"])

    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite smoke loss: {loss.item()}")
    loss.backward()
    if not all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    ):
        raise RuntimeError("Non-finite gradient in smoke test")
    optimizer.step()
    print(
        "smoke_ok",
        config["experiment"]["name"],
        "sample",
        keys[0],
        "loss",
        float(loss.item()),
        "outputs",
        [tuple(output.shape) for output in estimates],
    )


if __name__ == "__main__":
    main()
