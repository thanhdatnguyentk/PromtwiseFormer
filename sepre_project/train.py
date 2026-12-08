"""CLI entry point for training clean-room SepReformer-B (A0) and extensions on 1x RTX 5050."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import yaml

from src.data.dataset import build_dataloaders
from src.engine.trainer import Trainer, configure_cuda_runtime
from src.losses.pit_sisnr import build_criterion
from src.models.sepreformer import build_model
from src.utils.seed import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Train clean-room SepReformer-B.")
    parser.add_argument("--config", type=Path, default=Path("configs/a0_sepreformer_b.yaml"))
    parser.add_argument("--seed", type=int, default=None, help="Override config experiment.seed")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override config experiment.output_dir")
    parser.add_argument("--resume", type=Path, default=None, help="Path to checkpoint (e.g. last.pth) to resume")
    parser.add_argument("--max-epochs", type=int, default=None, help="Override max_epochs (e.g. 1 for benchmark)")
    parser.add_argument("--max-train-steps", type=int, default=None, help="Optional cap on train batches per epoch")
    parser.add_argument("--max-valid-steps", type=int, default=None, help="Optional cap on valid batches per epoch")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.seed is not None:
        cfg["experiment"]["seed"] = int(args.seed)
    if args.output_dir is not None:
        cfg["experiment"]["output_dir"] = str(args.output_dir)

    alloc_conf = cfg.get("runtime", {}).get("cuda_alloc_conf")
    if alloc_conf and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = str(alloc_conf)

    seed_everything(int(cfg["experiment"]["seed"]))
    device = configure_cuda_runtime(cfg.get("runtime", {}))

    loaders = build_dataloaders(cfg, base_dir=Path.cwd(), partitions=("train", "valid"))
    model = build_model(cfg)
    criterion = build_criterion(cfg)

    trainer = Trainer(
        cfg=cfg,
        model=model,
        criterion=criterion,
        train_loader=loaders["train"],
        valid_loader=loaders["valid"],
        device=device,
        output_dir=Path(cfg["experiment"]["output_dir"]),
        resume_path=args.resume,
    )
    trainer.fit(
        max_epochs=args.max_epochs,
        max_train_steps=args.max_train_steps,
        max_valid_steps=args.max_valid_steps,
    )


if __name__ == "__main__":
    main()
