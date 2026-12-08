from __future__ import annotations

import argparse

from . import __version__
from .config import load_config
from .engine import build_system
from .utils import setup_logger


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="promptformer",
        description="PromptFormer speech separation CLI",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train PromptFormer")
    train_parser.add_argument("--config", required=True, help="Path to a YAML config file")
    train_parser.add_argument("--resume", default=None, help="Checkpoint to resume from")

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate a checkpoint on the test split")
    eval_parser.add_argument("--config", required=True, help="Path to a YAML config file")
    eval_parser.add_argument("--checkpoint", required=True, help="Checkpoint to evaluate")
    eval_parser.add_argument(
        "--save-wavs", action="store_true", help="Write separated waveforms to disk"
    )
    eval_parser.add_argument(
        "--output-wav-dir", default=None, help="Directory for exported waveforms"
    )

    infer_parser = subparsers.add_parser("infer", help="Run inference on a single waveform")
    infer_parser.add_argument("--config", required=True, help="Path to a YAML config file")
    infer_parser.add_argument("--checkpoint", required=True, help="Checkpoint to load")
    infer_parser.add_argument("--sample", required=True, help="Input waveform path")
    infer_parser.add_argument("--output-dir", default=None, help="Directory for output waveforms")
    return parser


def main() -> None:
    setup_logger()
    parser = build_parser()
    args = parser.parse_args()
    config = load_config(args.config)
    system = build_system(config)

    if args.command == "train":
        system.train(resume=args.resume)
    elif args.command == "evaluate":
        system.evaluate(
            checkpoint=args.checkpoint,
            save_wavs=args.save_wavs,
            output_wav_dir=args.output_wav_dir,
        )
    elif args.command == "infer":
        system.infer_sample(
            sample_path=args.sample, checkpoint=args.checkpoint, output_dir=args.output_dir
        )
    else:
        raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
