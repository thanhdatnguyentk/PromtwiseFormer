#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


def build_scp(split_dir: Path, subdir: str, output_path: Path) -> int:
    source_dir = split_dir / subdir
    if not source_dir.exists():
        raise FileNotFoundError(f"Missing source directory: {source_dir}")

    wavs = sorted(path for path in source_dir.glob("*.wav") if path.is_file())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for wav_path in wavs:
            handle.write(f"{wav_path.name} {wav_path.resolve()}\n")
    return len(wavs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create SCP files for MiniLibriMix.")
    parser.add_argument(
        "--data-root", type=Path, required=True, help="Path to extracted MiniLibriMix root."
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Directory for generated SCP files."
    )
    parser.add_argument(
        "--mix-type", choices=["clean", "both"], default="clean", help="Mixture subdirectory name."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split_map = {"tr": "train", "cv": "val", "tt": "test"}
    mix_subdir = f"mix_{args.mix_type}"

    for prefix, split_name in split_map.items():
        split_dir = args.data_root / split_name
        if not split_dir.exists() and split_name == "test":
            split_dir = args.data_root / "val"
        build_scp(split_dir, mix_subdir, args.output_dir / f"{prefix}_mix.scp")
        build_scp(split_dir, "s1", args.output_dir / f"{prefix}_s1.scp")
        build_scp(split_dir, "s2", args.output_dir / f"{prefix}_s2.scp")

    print(f"[MiniLibriMix] Wrote SCP files to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
