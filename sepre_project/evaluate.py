"""CLI entry point for evaluating a clean-room or official SepReformer checkpoint on WSJ0-2mix tt."""

from __future__ import annotations

import argparse
from pathlib import Path
import torch
import yaml

from src.data.dataset import build_dataloaders
from src.engine.evaluator import evaluate_model
from src.engine.trainer import configure_cuda_runtime
from src.models.sepreformer import build_model
from src.utils.weight_mapper import load_official_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SepReformer-B on WSJ0-2mix test set.")
    parser.add_argument("--config", type=Path, default=Path("configs/a0_sepreformer_b.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to .pth checkpoint")
    parser.add_argument(
        "--official-format",
        action="store_true",
        help="Map keys from official SepReformer epoch.XXXX.pth before loading",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs/eval_tt"))
    parser.add_argument("--skip-sdri", action="store_true", help="Skip mir_eval bss_eval_sources for faster eval")
    parser.add_argument("--max-utts", type=int, default=None, help="Optional cap on test utterances")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = configure_cuda_runtime(cfg.get("runtime", {}))
    model = build_model(cfg)

    if args.official_format:
        load_official_checkpoint(model, args.checkpoint, map_location="cpu")
    else:
        ckpt = torch.load(str(args.checkpoint), map_location="cpu", weights_only=False)
        sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(sd, strict=True)

    loaders = build_dataloaders(cfg, base_dir=Path.cwd(), partitions=("test",))
    summary = evaluate_model(
        model=model,
        test_loader=loaders["test"],
        device=device,
        output_dir=args.output_dir,
        checkpoint_label=str(args.checkpoint),
        compute_sdri=not args.skip_sdri,
        max_utts=args.max_utts,
    )
    print(
        f"Test summary ({summary['num_utts']} utts): "
        f"SI-SNRi = {summary['mean_sisnri']:.4f} +/- {summary['std_sisnri']:.4f} dB"
        + (f" | SDRi = {summary['mean_sdri']:.4f} dB" if summary["mean_sdri"] is not None else "")
    )


if __name__ == "__main__":
    main()
