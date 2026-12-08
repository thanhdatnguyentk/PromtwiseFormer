#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import soundfile as sf

SPLITS = ("tr", "cv", "tt")
MIN_FREE_MARGIN_BYTES = 5 * 1024**3


def collect(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing source directory: {directory}")
    files = {path.name: path for path in sorted(directory.glob("*.wav")) if path.is_file()}
    if not files:
        raise RuntimeError(f"No WAV files found in: {directory}")
    return files


def write_scp(entries: dict[str, Path], output_path: Path) -> None:
    with output_path.open("x", encoding="utf-8") as handle:
        for key, path in entries.items():
            handle.write(f"{key} {path.absolute()}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Reconstruct clean WSJ0-2Mix as s1+s2 from an official WHAM wav8k/min tree. "
            "All outputs are new; existing targets are never overwritten."
        )
    )
    parser.add_argument("--wham-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--scp-output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_root.exists():
        raise FileExistsError(f"Refusing to reuse existing output root: {args.output_root}")
    if args.scp_output_dir.exists():
        raise FileExistsError(f"Refusing to reuse existing SCP directory: {args.scp_output_dir}")

    split_sources: dict[str, tuple[dict[str, Path], dict[str, Path]]] = {}
    estimated_output_bytes = 0
    for split in SPLITS:
        s1 = collect(args.wham_root / split / "s1")
        s2 = collect(args.wham_root / split / "s2")
        if s1.keys() != s2.keys():
            raise RuntimeError(f"s1/s2 key mismatch for split: {split}")
        split_sources[split] = (s1, s2)
        estimated_output_bytes += sum(path.stat().st_size for path in s1.values())

    free_bytes = shutil.disk_usage(args.output_root.parent).free
    required_bytes = estimated_output_bytes + MIN_FREE_MARGIN_BYTES
    if free_bytes < required_bytes:
        raise RuntimeError(
            f"Insufficient disk space: free={free_bytes}, required_with_margin={required_bytes}"
        )

    args.output_root.mkdir(parents=True)
    mixture_manifests: dict[str, dict[str, Path]] = {}
    for split, (s1, s2) in split_sources.items():
        mix_dir = args.output_root / split / "mix"
        mix_dir.mkdir(parents=True)
        mixture_manifests[split] = {}
        for index, key in enumerate(s1, start=1):
            audio1, sample_rate1 = sf.read(s1[key], dtype="float32")
            audio2, sample_rate2 = sf.read(s2[key], dtype="float32")
            if sample_rate1 != 8000 or sample_rate2 != 8000:
                raise RuntimeError(f"Expected 8 kHz sources for {split}/{key}")
            if audio1.ndim != 1 or audio2.ndim != 1 or audio1.shape != audio2.shape:
                raise RuntimeError(f"Invalid source shapes for {split}/{key}")
            mix_path = mix_dir / key
            sf.write(mix_path, audio1 + audio2, 8000, subtype="FLOAT")
            mixture_manifests[split][key] = mix_path
            if index % 1000 == 0 or index == len(s1):
                print(f"{split}: {index}/{len(s1)} mixtures", flush=True)

    args.scp_output_dir.mkdir(parents=True)
    for split, prefix in zip(SPLITS, ("tr", "cv", "tt")):
        s1, s2 = split_sources[split]
        write_scp(mixture_manifests[split], args.scp_output_dir / f"{prefix}_mix.scp")
        write_scp(s1, args.scp_output_dir / f"{prefix}_s1.scp")
        write_scp(s2, args.scp_output_dir / f"{prefix}_s2.scp")

    marker = args.output_root / "GENERATION_COMPLETE.txt"
    with marker.open("x", encoding="utf-8") as handle:
        handle.write(f"source={args.wham_root.absolute()}\n")
        for split in SPLITS:
            handle.write(f"{split}={len(mixture_manifests[split])}\n")
    print(f"Completed clean WSJ0-2Mix reconstruction: {args.output_root}")


if __name__ == "__main__":
    main()
