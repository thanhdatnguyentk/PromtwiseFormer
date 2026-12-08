#!/usr/bin/env python3
"""Create the canonical WSJ0-2Mix 8 kHz/min dataset.

The signal-generation operations are imported from the official WHAM!
``create_wav_2speakers.py`` bundle:

1. scale each WSJ0 utterance with ``scaling_wsjmix_8k_min``;
2. downsample to 8 kHz;
3. truncate both speakers to the shorter utterance (``min``);
4. add the speakers;
5. write the mixture and sources using the official PCM-16 quantization.

All output locations must be absent. Existing files are never overwritten.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

EXPECTED_SPLIT_COUNTS = {"tr": 20_000, "cv": 5_000, "tt": 3_000}
MIN_FREE_BYTES = 30 * 1024**3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wsj0-root", type=Path, required=True)
    parser.add_argument("--wham-noise-root", type=Path, required=True)
    parser.add_argument("--official-wham-script-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--scp-output-dir", type=Path, required=True)
    return parser.parse_args()


def require_absent(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to reuse or overwrite existing path: {path}")


def check_free_space(path: Path) -> None:
    free_bytes = shutil.disk_usage(path).free
    if free_bytes < MIN_FREE_BYTES:
        raise RuntimeError(
            f"Insufficient free space: {free_bytes / 2**30:.2f} GiB; "
            f"at least {MIN_FREE_BYTES / 2**30:.2f} GiB is required"
        )


def write_scp(entries: dict[str, Path], output_path: Path) -> None:
    with output_path.open("x", encoding="utf-8") as handle:
        for key, path in entries.items():
            handle.write(f"{key} {path.absolute()}\n")


def validate_written_file(path: Path, expected_frames: int) -> None:
    info = sf.info(path)
    if not (
        info.samplerate == 8000
        and info.channels == 1
        and info.subtype == "PCM_16"
        and info.frames == expected_frames
    ):
        raise RuntimeError(f"Invalid generated WAV: {path}: {info}")


def main() -> None:
    args = parse_args()
    require_absent(args.output_root)
    require_absent(args.scp_output_dir)
    if not args.wsj0_root.is_dir():
        raise FileNotFoundError(f"Missing WSJ0 root: {args.wsj0_root}")
    if not args.wham_noise_root.is_dir():
        raise FileNotFoundError(f"Missing WHAM! noise root: {args.wham_noise_root}")
    if not args.official_wham_script_dir.is_dir():
        raise FileNotFoundError(
            f"Missing official WHAM! script directory: {args.official_wham_script_dir}"
        )
    check_free_space(args.output_root.parent)

    # Import the exact scaling, resampling, length, and PCM-16 write functions
    # shipped in the official WHAM! generation bundle.
    sys.path.insert(0, str(args.official_wham_script_dir))
    from utils import fix_length, read_scaled_wav, wavwrite  # type: ignore

    args.output_root.mkdir(parents=True)
    manifests: dict[str, dict[str, dict[str, Path]]] = {}

    for split, expected_count in EXPECTED_SPLIT_COUNTS.items():
        csv_path = args.official_wham_script_dir / "data" / f"mix_2_spk_filenames_{split}.csv"
        scaling_path = args.wham_noise_root / "metadata" / f"scaling_{split}.npz"
        if not csv_path.is_file() or not scaling_path.is_file():
            raise FileNotFoundError(
                f"Missing official metadata for {split}: {csv_path}, {scaling_path}"
            )

        with csv_path.open(newline="", encoding="utf-8") as handle:
            mixture_rows = list(csv.DictReader(handle))
        scaling = np.load(scaling_path, allow_pickle=True)["scaling_wsjmix_8k_min"]
        if len(mixture_rows) != expected_count or len(scaling) != expected_count:
            raise RuntimeError(
                f"{split}: expected {expected_count} rows, got "
                f"csv={len(mixture_rows)} scaling={len(scaling)}"
            )
        output_names = [row["output_filename"] for row in mixture_rows]
        if len(set(output_names)) != len(output_names):
            raise RuntimeError(f"{split}: duplicate output filenames")

        split_root = args.output_root / split
        output_dirs = {name: split_root / name for name in ("mix", "s1", "s2")}
        for directory in output_dirs.values():
            directory.mkdir(parents=True)
        manifests[split] = {name: {} for name in output_dirs}

        for index, row in enumerate(mixture_rows):
            output_name = row["output_filename"]
            s1_rel = row["s1_path"]
            s2_rel = row["s2_path"]
            s1_path = args.wsj0_root / s1_rel
            s2_path = args.wsj0_root / s2_rel
            if not s1_path.is_file() or not s2_path.is_file():
                raise FileNotFoundError(
                    f"{split}/{output_name}: missing source: {s1_path}, {s2_path}"
                )

            s1 = read_scaled_wav(s1_path, scaling[index][0], downsample_8K=True)
            s2 = read_scaled_wav(s2_path, scaling[index][1], downsample_8K=True)
            s1, s2 = fix_length(s1, s2, "min")
            signals = {"mix": s1 + s2, "s1": s1, "s2": s2}

            for stream_name, samples in signals.items():
                output_path = output_dirs[stream_name] / output_name
                if output_path.exists():
                    raise FileExistsError(f"Refusing to overwrite: {output_path}")
                wavwrite(output_path, samples, 8000)
                validate_written_file(output_path, len(samples))
                manifests[split][stream_name][output_name] = output_path

            completed = index + 1
            if completed % 500 == 0 or completed == expected_count:
                check_free_space(args.output_root.parent)
                print(
                    f"{split}: {completed}/{expected_count}; "
                    f"free={shutil.disk_usage(args.output_root.parent).free / 2**30:.2f} GiB",
                    flush=True,
                )

    args.scp_output_dir.mkdir(parents=True)
    for split in EXPECTED_SPLIT_COUNTS:
        for stream_name in ("mix", "s1", "s2"):
            write_scp(
                manifests[split][stream_name],
                args.scp_output_dir / f"{split}_{stream_name}.scp",
            )

    marker = args.output_root / "GENERATION_COMPLETE.txt"
    with marker.open("x", encoding="utf-8") as handle:
        handle.write("recipe=official_wham_create_wav_2speakers_8k_min\n")
        handle.write(f"wsj0_root={args.wsj0_root.absolute()}\n")
        handle.write(f"metadata_root={args.wham_noise_root.absolute()}\n")
        for split, count in EXPECTED_SPLIT_COUNTS.items():
            handle.write(f"{split}={count}\n")

    print(f"Completed canonical WSJ0-2Mix: {args.output_root}", flush=True)


if __name__ == "__main__":
    main()
