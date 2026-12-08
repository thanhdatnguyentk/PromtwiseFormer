#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from promptformer.config import load_config
from promptformer.engine import build_system


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a range of checkpoints and log test metrics to W&B."
    )
    parser.add_argument("--config", required=True, help="Path to the original YAML config.")
    parser.add_argument(
        "--checkpoint-dir", required=True, help="Directory containing epoch.XXXX.pth checkpoints."
    )
    parser.add_argument("--start", type=int, default=150, help="First epoch to evaluate.")
    parser.add_argument("--end", type=int, default=200, help="Last epoch to evaluate.")
    parser.add_argument(
        "--output-dir", required=True, help="Separate output directory for evaluation artifacts."
    )
    parser.add_argument(
        "--wandb-name", required=True, help="W&B run name for this evaluation sweep."
    )
    parser.add_argument("--wandb-project", default="PromptFormer", help="W&B project name.")
    parser.add_argument("--wandb-tags", nargs="*", default=[], help="Extra W&B tags.")
    parser.add_argument(
        "--save-wavs", action="store_true", help="Save separated wavs during evaluation."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_dir = Path(args.checkpoint_dir)
    output_dir = Path(args.output_dir)
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Missing checkpoint directory: {checkpoint_dir}")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite output directory: {output_dir}")
    output_dir.mkdir(parents=True)

    config = load_config(args.config)
    config["output_dir"] = str(output_dir)
    config.setdefault("runtime", {})["devices"] = [0]
    config.setdefault("logging", {}).setdefault("wandb", {})
    config["logging"]["wandb"].update(
        {
            "enabled": False,
            "project": args.wandb_project,
            "name": args.wandb_name,
            "tags": args.wandb_tags,
        }
    )

    system = build_system(config)

    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "This script requires the optional logging dependencies: pip install '.[logging]'"
        ) from exc
    run = wandb.init(
        project=args.wandb_project,
        name=args.wandb_name,
        tags=args.wandb_tags,
        config={
            "config": args.config,
            "checkpoint_dir": str(checkpoint_dir),
            "output_dir": str(output_dir),
            "start_epoch": args.start,
            "end_epoch": args.end,
        },
        dir=str(output_dir),
    )

    csv_path = output_dir / "epoch_test_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "checkpoint", "sisnri", "sdri"])
        writer.writeheader()

        for epoch in range(args.start, args.end + 1):
            checkpoint = checkpoint_dir / f"epoch.{epoch:04d}.pth"
            if not checkpoint.exists():
                print(f"[skip] missing checkpoint: {checkpoint}", flush=True)
                continue

            epoch_dir = output_dir / f"epoch_{epoch:04d}"
            epoch_dir.mkdir(parents=True, exist_ok=True)
            sisnri, sdri = system.evaluate(
                checkpoint=checkpoint,
                save_wavs=args.save_wavs,
                output_wav_dir=epoch_dir / "wav_out" if args.save_wavs else None,
            )

            for name in ("test_sisnri.csv", "test_sdri.csv"):
                src = output_dir / name
                if src.exists():
                    src.rename(epoch_dir / name)

            row = {
                "epoch": epoch,
                "checkpoint": str(checkpoint),
                "sisnri": float(sisnri),
                "sdri": float(sdri),
            }
            writer.writerow(row)
            handle.flush()
            print(row, flush=True)

            run.log(
                {"test/sisnri": float(sisnri), "test/sdri": float(sdri), "epoch": epoch},
                step=epoch,
            )

    run.finish()


if __name__ == "__main__":
    main()
