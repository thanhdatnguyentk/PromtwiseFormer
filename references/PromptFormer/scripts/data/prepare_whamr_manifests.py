#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


def write_scp(directory: Path, output_path: Path) -> int:
    if not directory.exists():
        raise FileNotFoundError(f"Missing directory: {directory}")
    wavs = sorted(path for path in directory.rglob("*.wav") if path.is_file())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for wav_path in wavs:
            handle.write(f"{wav_path.name} {wav_path.resolve()}\n")
    return len(wavs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create SCP files for WHAMR.")
    parser.add_argument("--data-root", type=Path, required=True, help="Root directory of WHAMR.")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Directory for generated SCP files."
    )
    parser.add_argument(
        "--mix-subdir", default="mix_both_reverb", help="Mixture folder name inside each split."
    )
    parser.add_argument(
        "--s1-dir", default="s1_anechoic", help="Clean source directory for speaker 1."
    )
    parser.add_argument(
        "--s2-dir", default="s2_anechoic", help="Clean source directory for speaker 2."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split_map = {"tr": "tr", "cv": "cv", "tt": "tt"}
    for prefix, split_name in split_map.items():
        split_dir = args.data_root / split_name
        write_scp(split_dir / args.mix_subdir, args.output_dir / f"{prefix}_mix.scp")
        write_scp(split_dir / args.s1_dir, args.output_dir / f"{prefix}_s1.scp")
        write_scp(split_dir / args.s2_dir, args.output_dir / f"{prefix}_s2.scp")
    print(f"[WHAMR] Wrote SCP files to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
