#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

SPLITS = {
    "tr": "train-100",
    "cv": "dev",
    "tt": "test",
}


def collect_wavs(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing Libri2Mix directory: {directory}")
    wavs = {
        path.name: path.absolute() for path in sorted(directory.glob("*.wav")) if path.is_file()
    }
    if not wavs:
        raise RuntimeError(f"No WAV files found in: {directory}")
    return wavs


def write_scp(entries: dict[str, Path], output_path: Path) -> None:
    with output_path.open("x", encoding="utf-8") as handle:
        for key, wav_path in entries.items():
            handle.write(f"{key} {wav_path}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create non-overwriting SCP manifests for Libri2Mix train-100/dev/test."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Path to the Libri2Mix wav8k/min directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Empty directory in which SCP files will be created.",
    )
    parser.add_argument(
        "--mix-subdir",
        default="mix_clean",
        choices=["mix_clean", "mix_both"],
        help="Mixture condition. PromptFormer clean experiments use mix_clean.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_paths = [
        args.output_dir / f"{prefix}_{kind}.scp"
        for prefix in SPLITS
        for kind in ("mix", "s1", "s2")
    ]
    existing = [path for path in output_paths if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing SCP files: " + ", ".join(str(path) for path in existing)
        )

    manifests: dict[Path, dict[str, Path]] = {}
    for prefix, split in SPLITS.items():
        split_root = args.data_root / split
        mix = collect_wavs(split_root / args.mix_subdir)
        s1 = collect_wavs(split_root / "s1")
        s2 = collect_wavs(split_root / "s2")
        if mix.keys() != s1.keys() or mix.keys() != s2.keys():
            raise RuntimeError(f"Key mismatch among mixture/s1/s2 for split: {split}")
        manifests[args.output_dir / f"{prefix}_mix.scp"] = mix
        manifests[args.output_dir / f"{prefix}_s1.scp"] = s1
        manifests[args.output_dir / f"{prefix}_s2.scp"] = s2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for output_path, entries in manifests.items():
        write_scp(entries, output_path)
        print(f"{output_path}: {len(entries)} entries")


if __name__ == "__main__":
    main()
