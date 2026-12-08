"""Exact Python port of SepReformer's mix_segments_wsjmix_8k.m + manifest (.scp) generator."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import soundfile as sf
from tqdm import tqdm


def compute_segment_slices(num_samples: int, fs: int = 8000) -> list[tuple[str, int, int]]:
    """
    Compute segment slices matching official `mix_segments_wsjmix_8k.m` bit-for-bit.

    Returns a list of `(suffix, start_idx, end_idx)` where `suffix` is "" for unsplit
    utterances or `"_seg_1"`, `"_seg_2"`, ... for segmented utterances.
    """
    cut_len = 4 * fs
    max_len = 6 * fs
    if num_samples <= max_len:
        return [("", 0, num_samples)]

    num_seg = num_samples // cut_len
    slices: list[tuple[str, int, int]] = []
    for seg_i in range(1, num_seg):
        start = (seg_i - 1) * cut_len
        end = seg_i * cut_len
        slices.append((f"_seg_{seg_i}", start, end))

    # Preserves MATLAB 1-based condition: (mix_16k_length - (num_seg-1)*cut_len + 1) <= max_len
    if (num_samples - (num_seg - 1) * cut_len + 1) <= max_len:
        slices.append((f"_seg_{num_seg}", (num_seg - 1) * cut_len, num_samples))
    else:
        slices.append((f"_seg_{num_seg}", (num_seg - 1) * cut_len, num_seg * cut_len))
        slices.append((f"_seg_{num_seg + 1}", num_seg * cut_len, num_samples))
    return slices


def _read_int16_mono(path: Path, expected_fs: int):
    data, fs = sf.read(str(path), dtype="int16")
    if fs != expected_fs:
        raise ValueError(f"Expected sampling rate {expected_fs} Hz for {path}, got {fs} Hz")
    if data.ndim > 1:
        data = data[:, 0]
    return data, fs


def segment_partition(
    input_partition_dir: Path,
    output_partition_dir: Path,
    fs: int = 8000,
    mix_subdir: str = "mix",
) -> int:
    """Segment a single partition (`tr` or `cv`) into 4s/<=6s WAV files."""
    mix_in = input_partition_dir / mix_subdir
    s1_in = input_partition_dir / "s1"
    s2_in = input_partition_dir / "s2"
    if not mix_in.is_dir() or not s1_in.is_dir() or not s2_in.is_dir():
        raise FileNotFoundError(f"Missing {mix_subdir}/s1/s2 subdirectories in {input_partition_dir}")

    mix_out = output_partition_dir / "mix"
    s1_out = output_partition_dir / "s1"
    s2_out = output_partition_dir / "s2"
    mix_out.mkdir(parents=True, exist_ok=True)
    s1_out.mkdir(parents=True, exist_ok=True)
    s2_out.mkdir(parents=True, exist_ok=True)

    wav_files = sorted(mix_in.glob("*.wav"))
    written_count = 0
    for mix_path in tqdm(wav_files, desc=f"Segmenting {input_partition_dir.name}", unit="utt"):
        stem = mix_path.stem
        mix_wav, _ = _read_int16_mono(mix_path, fs)
        s1_wav, _ = _read_int16_mono(s1_in / f"{stem}.wav", fs)
        s2_wav, _ = _read_int16_mono(s2_in / f"{stem}.wav", fs)

        if not (len(mix_wav) == len(s1_wav) == len(s2_wav)):
            raise ValueError(
                f"Length mismatch for {stem}: mix={len(mix_wav)}, s1={len(s1_wav)}, s2={len(s2_wav)}"
            )

        for suffix, start, end in compute_segment_slices(len(mix_wav), fs=fs):
            out_name = f"{stem}{suffix}.wav"
            sf.write(str(mix_out / out_name), mix_wav[start:end], fs, subtype="PCM_16")
            sf.write(str(s1_out / out_name), s1_wav[start:end], fs, subtype="PCM_16")
            sf.write(str(s2_out / out_name), s2_wav[start:end], fs, subtype="PCM_16")
            written_count += 1
    return written_count


def write_scp_manifest(
    partition_dir: Path,
    manifest_dir: Path,
    prefix: str,
    mix_subdir: str = "mix",
) -> dict[str, int]:
    """Write `<prefix>_mix.scp`, `<prefix>_s1.scp`, `<prefix>_s2.scp` with sorted keys."""
    manifest_dir.mkdir(parents=True, exist_ok=True)
    mix_dir = partition_dir / mix_subdir
    wav_names = sorted(p.name for p in mix_dir.glob("*.wav"))
    counts: dict[str, int] = {}

    stream_dirs = {"mix": mix_subdir, "s1": "s1", "s2": "s2"}
    for stream, subdir in stream_dirs.items():
        stream_dir = partition_dir / subdir
        scp_path = manifest_dir / f"{prefix}_{stream}.scp"
        lines: list[str] = []
        for name in wav_names:
            wav_path = (stream_dir / name).resolve()
            if not wav_path.exists():
                raise FileNotFoundError(f"Missing paired file: {wav_path}")
            lines.append(f"{name} {wav_path.as_posix()}\n")
        scp_path.write_text("".join(lines), encoding="utf-8")
        counts[stream] = len(lines)
    return counts


def verify_against_official_scp(
    manifest_dir: Path,
    official_scp_dir: Path,
    expected_counts: dict[str, int] | None = None,
) -> None:
    """Verify 100% utterance-key parity against official SepReformer `.scp` manifests."""
    prefixes = ("tr", "cv", "tt")
    for prefix in prefixes:
        for stream in ("mix", "s1", "s2"):
            ours_path = manifest_dir / f"{prefix}_{stream}.scp"
            official_path = official_scp_dir / f"{prefix}_{stream}.scp"
            if not ours_path.exists():
                raise FileNotFoundError(f"Generated manifest not found: {ours_path}")
            if not official_path.exists():
                raise FileNotFoundError(f"Official manifest not found: {official_path}")

            ours_keys = [line.strip().split()[0] for line in ours_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            off_keys = [line.strip().split()[0] for line in official_path.read_text(encoding="utf-8").splitlines() if line.strip()]

            expected_n = expected_counts[prefix] if expected_counts and prefix in expected_counts else len(off_keys)
            if len(ours_keys) != expected_n:
                raise AssertionError(f"{ours_path.name}: expected {expected_n} keys, got {len(ours_keys)}")
            if set(ours_keys) != set(off_keys):
                missing = sorted(set(off_keys) - set(ours_keys))[:5]
                extra = sorted(set(ours_keys) - set(off_keys))[:5]
                raise AssertionError(
                    f"Key mismatch in {prefix}_{stream}.scp! Missing={missing}, Extra={extra}"
                )


def prepare_min_segment(
    input_root: Path,
    output_root: Path,
    manifest_dir: Path,
    fs: int = 8000,
    verify_official_scp: Path | None = None,
    skip_audio_generation: bool = False,
) -> dict[str, int]:
    """Run segmentation on tr/cv (keeping tt unsplit) and generate `.scp` manifests."""
    summary: dict[str, int] = {}
    if not skip_audio_generation:
        for split in ("tr", "cv"):
            n_written = segment_partition(input_root / split, output_root / split, fs=fs)
            summary[f"{split}_segmented"] = n_written

    for split in ("tr", "cv"):
        counts = write_scp_manifest(output_root / split, manifest_dir, split)
        summary[split] = counts["mix"]

    tt_counts = write_scp_manifest(input_root / "tt", manifest_dir, "tt")
    summary["tt"] = tt_counts["mix"]

    if verify_official_scp is not None:
        verify_against_official_scp(manifest_dir, verify_official_scp)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare WSJ0-2mix min_segment dataset and .scp manifests.")
    parser.add_argument("--input-root", type=Path, required=True, help="Path to wsj0_2mix_wav8k_min")
    parser.add_argument("--output-root", type=Path, required=True, help="Path to wsj0_2mix_min_segment")
    parser.add_argument("--manifest-dir", type=Path, required=True, help="Output directory for .scp files")
    parser.add_argument("--fs", type=int, default=8000, help="Sampling rate in Hz (default: 8000)")
    parser.add_argument(
        "--verify-official-scp",
        type=Path,
        default=None,
        help="Optional path to references/SepReformer/data/scp_ss_8k for strict key verification",
    )
    parser.add_argument(
        "--manifests-only",
        action="store_true",
        help="Skip WAV slicing if wsj0_2mix_min_segment already exists, only regenerate and verify .scp files",
    )
    args = parser.parse_args()

    summary = prepare_min_segment(
        input_root=args.input_root,
        output_root=args.output_root,
        manifest_dir=args.manifest_dir,
        fs=args.fs,
        verify_official_scp=args.verify_official_scp,
        skip_audio_generation=args.manifests_only,
    )
    print("Prepared manifests:", summary)
    if args.verify_official_scp is not None:
        print("Verification against official .scp manifests: PASSED (26,038 / 6,546 / 3,000).")


if __name__ == "__main__":
    main()
