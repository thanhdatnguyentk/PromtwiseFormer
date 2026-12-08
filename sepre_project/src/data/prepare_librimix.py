"""Automated downloader, synthesizer, and min_segment manifest builder for MiniLibriMix and Libri2Mix."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import csv
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time
import urllib.request
import zipfile
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
from tqdm import tqdm

from src.data.segment_prep import (
    segment_partition,
    verify_against_official_scp,
    write_scp_manifest,
)

MINILIBRIMIX_URL = "https://zenodo.org/records/3871592/files/MiniLibriMix.zip?download=1"

LIBRI2MIX_CSV_URLS = {
    "train-100": "https://raw.githubusercontent.com/JorisCos/LibriMix/master/metadata/Libri2Mix/libri2mix_train-clean-100.csv",
    "dev": "https://raw.githubusercontent.com/JorisCos/LibriMix/master/metadata/Libri2Mix/libri2mix_dev-clean.csv",
    "test": "https://raw.githubusercontent.com/JorisCos/LibriMix/master/metadata/Libri2Mix/libri2mix_test-clean.csv",
}

OPENSLR12_MIRRORS = [
    "https://openslr.magicdatatech.com/resources/12",
    "https://openslr.elda.org/resources/12",
    "https://www.openslr.org/resources/12",
]


def _download_with_curl(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Using existing download: {dest} ({dest.stat().st_size / (1024 ** 2):.1f} MB)")
        return
    tmp = dest.with_name(dest.name + ".part")
    curl_bin = shutil.which("curl.exe") or shutil.which("curl") or "curl"
    cmd = [
        curl_bin,
        "-L",
        "--fail",
        "--retry",
        "20",
        "--retry-delay",
        "5",
        "-C",
        "-",
        "-o",
        str(tmp),
        url,
    ]
    print(f"Downloading {url} -> {dest}")
    subprocess.run(cmd, check=True)
    tmp.replace(dest)


def _probe_remote_size(urls: list[str]) -> int | None:
    for url in urls:
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                length = resp.headers.get("Content-Length")
                accept_ranges = resp.headers.get("Accept-Ranges", "")
                if length and int(length) > 0 and "none" not in accept_ranges.lower():
                    return int(length)
        except Exception:
            continue
    return None


def _download_chunk(
    idx: int,
    start: int,
    end: int,
    urls: list[str],
    chunk_dir: Path,
) -> int:
    expected_len = end - start + 1
    chunk_path = chunk_dir / f"chunk_{idx:05d}.part"
    if chunk_path.exists() and chunk_path.stat().st_size == expected_len:
        return expected_len

    tmp_path = chunk_dir / f"chunk_{idx:05d}.tmp"
    last_err: Exception | None = None
    for attempt in range(8):
        url = urls[(idx + attempt) % len(urls)]
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": "Mozilla/5.0",
                },
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                if resp.status not in (200, 206):
                    raise RuntimeError(f"Unexpected HTTP status {resp.status} for {url}")
                with tmp_path.open("wb") as out_f:
                    while True:
                        buf = resp.read(262144)
                        if not buf:
                            break
                        out_f.write(buf)
            if tmp_path.stat().st_size != expected_len:
                raise RuntimeError(
                    f"Chunk {idx} truncated: got {tmp_path.stat().st_size}, expected {expected_len}"
                )
            tmp_path.replace(chunk_path)
            return expected_len
        except Exception as exc:
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            time.sleep(min(10, 1.5 * (attempt + 1)))
    raise RuntimeError(f"Failed downloading chunk {idx} ({start}-{end}): {last_err}")


def _download_openslr_archive(filename: str, dest: Path, workers: int = 12, chunk_mb: int = 8) -> None:
    """Resumable multi-range downloader across OpenSLR mirrors with automatic curl fallback."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Using existing download: {dest} ({dest.stat().st_size / (1024 ** 2):.1f} MB)")
        return

    urls = [f"{mirror}/{filename}" for mirror in OPENSLR12_MIRRORS]
    total_size = _probe_remote_size(urls)
    if total_size is None:
        _download_with_curl(urls[0], dest)
        return

    chunk_bytes = chunk_mb * 1024 * 1024
    ranges: list[tuple[int, int, int]] = []
    pos = 0
    idx = 0
    while pos < total_size:
        end = min(total_size - 1, pos + chunk_bytes - 1)
        ranges.append((idx, pos, end))
        pos = end + 1
        idx += 1

    chunk_dir = dest.with_name(dest.name + ".chunks")
    chunk_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Downloading {filename} ({total_size / (1024 ** 3):.2f} GiB) in {len(ranges)} chunks "
        f"({workers} workers via OpenSLR mirrors)"
    )
    # Prioritize primary fast mirror (magicdatatech) with secondary fallback (elda)
    fast_urls = urls[:2] if len(urls) >= 2 else urls
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_download_chunk, c_idx, start, end, fast_urls, chunk_dir)
            for c_idx, start, end in ranges
        ]
        with tqdm(total=total_size, unit="B", unit_scale=True, desc=filename) as pbar:
            for fut in as_completed(futures):
                pbar.update(fut.result())

    tmp_full = dest.with_name(dest.name + ".part")
    with tmp_full.open("wb") as out_f:
        for c_idx, _, _ in ranges:
            c_path = chunk_dir / f"chunk_{c_idx:05d}.part"
            with c_path.open("rb") as in_f:
                shutil.copyfileobj(in_f, out_f, length=4 * 1024 * 1024)

    if tmp_full.stat().st_size != total_size:
        raise RuntimeError(f"Assembled size mismatch for {dest}: {tmp_full.stat().st_size} != {total_size}")
    tmp_full.replace(dest)
    shutil.rmtree(chunk_dir, ignore_errors=True)


def _detect_minilibrimix_root(data_dir: Path) -> Path:
    candidates = [data_dir / "MiniLibriMix", data_dir / "MiniLibriMix" / "MiniLibriMix"]
    for cand in candidates:
        if (cand / "train").is_dir() and (cand / "val").is_dir():
            return cand
    raise FileNotFoundError(f"Could not locate extracted MiniLibriMix train/val directories under {data_dir}")


def prepare_minilibrimix(
    data_dir: Path,
    manifest_dir: Path,
    fs: int = 8000,
    mix_subdir: str = "mix_clean",
) -> dict[str, int]:
    """Download MiniLibriMix, slice min_segment (tr/cv), and emit tr/cv/tt .scp manifests."""
    zip_path = data_dir / "downloads" / "MiniLibriMix.zip"
    if not (data_dir / "MiniLibriMix" / "train").is_dir():
        _download_with_curl(MINILIBRIMIX_URL, zip_path)
        print(f"Extracting {zip_path} -> {data_dir}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)

    raw_root = _detect_minilibrimix_root(data_dir)
    seg_root = data_dir / "minilibrimix_min_segment"

    summary: dict[str, int] = {}
    split_map = {"tr": "train", "cv": "val"}
    for prefix, raw_split in split_map.items():
        seg_dir = seg_root / prefix
        marker = seg_dir / ".segmentation_complete"
        if not marker.exists():
            segment_partition(raw_root / raw_split, seg_dir, fs=fs, mix_subdir=mix_subdir)
            marker.write_text("ok\n", encoding="utf-8")
        counts = write_scp_manifest(seg_dir, manifest_dir, prefix, mix_subdir="mix")
        summary[prefix] = counts["mix"]

    tt_counts = write_scp_manifest(raw_root / "val", manifest_dir, "tt", mix_subdir=mix_subdir)
    summary["tt"] = tt_counts["mix"]
    return summary


def _extract_tar_gz(tar_path: Path, target_dir: Path, expected_subdir: Path) -> None:
    marker = expected_subdir / ".extracted"
    if marker.exists():
        print(f"Using existing extracted LibriSpeech subset: {expected_subdir}")
        return
    print(f"Extracting {tar_path} -> {target_dir}")
    target_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(target_dir)
    marker.write_text("ok\n", encoding="utf-8")


def _synthesize_one_mixture(task: tuple[str, str, str, float, float, str, int, int]) -> int:
    """Top-level picklable worker synthesizing one 8 kHz min clean mixture as PCM_16."""
    mix_id, src1_path, src2_path, gain1, gain2, out_split_dir_str, fs, src_fs = task
    out_split_dir = Path(out_split_dir_str)
    out_name = f"{mix_id}.wav"
    mix_out = out_split_dir / "mix_clean" / out_name
    s1_out = out_split_dir / "s1" / out_name
    s2_out = out_split_dir / "s2" / out_name

    if mix_out.exists() and s1_out.exists() and s2_out.exists():
        return 0

    s1_wav, sr1 = sf.read(src1_path, dtype="float32")
    s2_wav, sr2 = sf.read(src2_path, dtype="float32")
    if sr1 != src_fs or sr2 != src_fs:
        raise ValueError(f"Expected {src_fs} Hz LibriSpeech audio, got {sr1}, {sr2}")

    s1_scaled = resample_poly(s1_wav * gain1, fs, src_fs)
    s2_scaled = resample_poly(s2_wav * gain2, fs, src_fs)
    min_len = min(len(s1_scaled), len(s2_scaled))
    s1_min = np.clip(s1_scaled[:min_len], -1.0, 1.0)
    s2_min = np.clip(s2_scaled[:min_len], -1.0, 1.0)
    mix_min = np.clip(s1_min + s2_min, -1.0, 1.0)

    sf.write(str(s1_out), s1_min, fs, subtype="PCM_16")
    sf.write(str(s2_out), s2_min, fs, subtype="PCM_16")
    sf.write(str(mix_out), mix_min, fs, subtype="PCM_16")
    return 1


def _synthesize_clean_libri2mix_split(
    csv_path: Path,
    librispeech_dir: Path,
    out_split_dir: Path,
    fs: int = 8000,
    src_fs: int = 16000,
) -> int:
    marker = out_split_dir / ".synthesis_complete"
    with csv_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    if marker.exists():
        print(f"Using existing synthesized Libri2Mix split: {out_split_dir} ({len(rows)} utts)")
        return len(rows)

    for subdir in ("mix_clean", "s1", "s2"):
        (out_split_dir / subdir).mkdir(parents=True, exist_ok=True)

    tasks = [
        (
            row["mixture_ID"],
            str(librispeech_dir / row["source_1_path"]),
            str(librispeech_dir / row["source_2_path"]),
            float(row["source_1_gain"]),
            float(row["source_2_gain"]),
            str(out_split_dir),
            fs,
            src_fs,
        )
        for row in rows
    ]

    workers = min(8, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(
            tqdm(
                pool.map(_synthesize_one_mixture, tasks, chunksize=32),
                total=len(tasks),
                desc=f"Synthesizing {out_split_dir.name} (8k min, {workers} workers)",
                unit="utt",
            )
        )

    marker.write_text(f"{len(rows)}\n", encoding="utf-8")
    return len(rows)


def prepare_libri2mix(
    data_dir: Path,
    manifest_dir: Path,
    official_scp_dir: Path | None = None,
    fs: int = 8000,
    splits: tuple[str, ...] = ("dev", "test", "train-100"),
    workers: int = 12,
) -> dict[str, int]:
    """Download LibriSpeech + official LibriMix CSVs, synthesize 8k min mix_clean, segment, and emit .scp."""
    downloads_dir = data_dir / "downloads"
    meta_dir = data_dir / "libri2mix_metadata"
    ls_extract_root = data_dir / "librispeech_raw"
    ls_dir = ls_extract_root / "LibriSpeech"
    raw_libri2mix = data_dir / "Libri2Mix" / "wav8k" / "min"
    seg_libri2mix = data_dir / "Libri2Mix" / "wav8k" / "min_segment"

    split_to_subset = {
        "train-100": "train-clean-100",
        "dev": "dev-clean",
        "test": "test-clean",
    }

    for split in splits:
        _download_with_curl(LIBRI2MIX_CSV_URLS[split], meta_dir / f"{split}.csv")

    for split in splits:
        subset = split_to_subset[split]
        tar_name = f"{subset}.tar.gz"
        tar_path = downloads_dir / tar_name
        _download_openslr_archive(tar_name, tar_path, workers=workers)
        _extract_tar_gz(tar_path, ls_extract_root, ls_dir / subset)

    summary: dict[str, int] = {}
    for split in splits:
        n_utt = _synthesize_clean_libri2mix_split(
            csv_path=meta_dir / f"{split}.csv",
            librispeech_dir=ls_dir,
            out_split_dir=raw_libri2mix / split,
            fs=fs,
        )
        summary[f"{split}_raw"] = n_utt

    for prefix, split in (("tr", "train-100"), ("cv", "dev")):
        if split not in splits:
            continue
        seg_dir = seg_libri2mix / split
        seg_marker = seg_dir / ".segmentation_complete"
        if not seg_marker.exists():
            segment_partition(raw_libri2mix / split, seg_dir, fs=fs, mix_subdir="mix_clean")
            seg_marker.write_text("ok\n", encoding="utf-8")
        counts = write_scp_manifest(seg_dir, manifest_dir, prefix, mix_subdir="mix")
        summary[prefix] = counts["mix"]

    if "test" in splits:
        tt_counts = write_scp_manifest(raw_libri2mix / "test", manifest_dir, "tt", mix_subdir="mix_clean")
        summary["tt"] = tt_counts["mix"]

    if official_scp_dir is not None and set(splits) == {"train-100", "dev", "test"}:
        verify_against_official_scp(
            manifest_dir,
            official_scp_dir,
            expected_counts={"tr": 39077, "cv": 4062, "tt": 3000},
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare open MiniLibriMix or Libri2Mix datasets for SepReformer.")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["minilibrimix", "libri2mix"],
        help="Which open dataset to download and prepare",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("../data"), help="Root data directory")
    parser.add_argument("--manifest-dir", type=Path, required=True, help="Output directory for .scp manifests")
    parser.add_argument("--fs", type=int, default=8000, help="Target sampling rate in Hz (default: 8000)")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["dev", "test", "train-100"],
        choices=["dev", "test", "train-100"],
        help="Subsets to prepare for libri2mix (default: dev test train-100)",
    )
    parser.add_argument("--workers", type=int, default=12, help="Download worker threads for OpenSLR ranges")
    parser.add_argument(
        "--verify-official-scp",
        type=Path,
        default=None,
        help="Optional path to references/SepReformer/data/scp_ss_8k_libri (for libri2mix)",
    )
    args = parser.parse_args()

    if args.dataset == "minilibrimix":
        summary = prepare_minilibrimix(args.data_dir, args.manifest_dir, fs=args.fs)
    else:
        summary = prepare_libri2mix(
            args.data_dir,
            args.manifest_dir,
            official_scp_dir=args.verify_official_scp,
            fs=args.fs,
            splits=tuple(args.splits),
            workers=args.workers,
        )
    print(f"[{args.dataset}] Prepared manifests:", summary)


if __name__ == "__main__":
    main()
