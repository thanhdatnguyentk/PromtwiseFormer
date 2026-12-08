#!/usr/bin/env python3
"""
Create SCP manifest files for WSJ0-mix 2-speaker dataset.

Generates for tr/cv/tt splits:
  {tr,cv,tt}_mix.scp   ← mixture audio
  {tr,cv,tt}_s1.scp   ← speaker-1 source
  {tr,cv,tt}_s2.scp   ← speaker-2 source

Each SCP line: <key> <absolute_path>
  key = mix filename without .wav extension (same as s1/s2 filenames)

Usage:
  python scripts/data/prepare_wsj0_2mix_manifests.py \
      --data-root /path/to/wsj0_2mix \
      --output-dir /path/to/PromptFormer/data/scp_ss_8k_wsj0mix
"""

from __future__ import annotations

import argparse
from pathlib import Path


def write_scp(directory: Path, output_path: Path) -> int:
    """Write SCP file: key = filename.stem, value = absolute path."""
    if not directory.exists():
        raise FileNotFoundError(f"Missing directory: {directory}")
    wavs = sorted(path for path in directory.rglob("*.wav") if path.is_file())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for wav_path in wavs:
            key = wav_path.stem  # filename without .wav
            handle.write(f"{key} {wav_path}\n")
    return len(wavs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create SCP files for WSJ0-mix 2-speaker dataset.")
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Root directory of the generated dataset (contains tr/, cv/, tt/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where SCP files will be written.",
    )
    parser.add_argument(
        "--subdir",
        default="min",
        help="Audio subdirectory inside each split (default: min — min-length 8kHz).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    split_map = {"tr": "tr", "cv": "cv", "tt": "tt"}

    total = 0
    for prefix, split_name in split_map.items():
        split_dir = args.data_root / split_name / args.subdir

        n = write_scp(split_dir / "mix", args.output_dir / f"{prefix}_mix.scp")
        n += write_scp(split_dir / "s1", args.output_dir / f"{prefix}_s1.scp")
        n += write_scp(split_dir / "s2", args.output_dir / f"{prefix}_s2.scp")
        total += n
        print(f"  [{prefix}] wrote {n // 3} samples from {split_dir}")

    print(f"\n[WSJ0-mix 2-speaker] Wrote {total // 3} samples → {args.output_dir.resolve()}")
    print("\nSCP files created:")
    for prefix in split_map:
        for kind in ("mix", "s1", "s2"):
            p = args.output_dir / f"{prefix}_{kind}.scp"
            n = sum(1 for _ in p.open()) if p.exists() else 0
            print(f"  {p}  ({n} entries)")


if __name__ == "__main__":
    main()
