"""Tests for MATLAB-exact min_segment slicing, SCP manifest creation, and SeparationDataset."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import soundfile as sf
import torch

from src.data.dataset import SeparationDataset, collate_separation_batch
from src.data.segment_prep import compute_segment_slices, prepare_min_segment


def _write_dummy_wav(path: Path, length: int, fs: int = 8000, seed: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    samples = rng.integers(-10000, 10000, size=length, dtype=np.int16)
    sf.write(str(path), samples, fs, subtype="PCM_16")


def test_segment_slices_matlab_boundaries():
    fs = 8000
    # <= 6s kept intact
    assert compute_segment_slices(48000, fs) == [("", 0, 48000)]
    # 6s + 1 sample -> 48001 - 0 + 1 = 48002 > 48000 -> split into 4s + remainder
    assert compute_segment_slices(48001, fs) == [
        ("_seg_1", 0, 32000),
        ("_seg_2", 32000, 48001),
    ]
    # 79999 -> 79999 - 32000 + 1 = 48000 <= 48000 -> 2 segments
    assert compute_segment_slices(79999, fs) == [
        ("_seg_1", 0, 32000),
        ("_seg_2", 32000, 79999),
    ]
    # 80000 -> 80000 - 32000 + 1 = 48001 > 48000 -> 3 segments
    assert compute_segment_slices(80000, fs) == [
        ("_seg_1", 0, 32000),
        ("_seg_2", 32000, 64000),
        ("_seg_3", 64000, 80000),
    ]


def test_prepare_min_segment_and_dataset(tmp_path: Path):
    in_root = tmp_path / "wsj0_2mix_wav8k_min"
    out_root = tmp_path / "wsj0_2mix_min_segment"
    manifest_dir = tmp_path / "manifests"

    for split in ("tr", "cv", "tt"):
        for stream in ("mix", "s1", "s2"):
            _write_dummy_wav(in_root / split / stream / "short.wav", 24003, seed=1)
            _write_dummy_wav(in_root / split / stream / "long.wav", 80003, seed=2)

    summary = prepare_min_segment(in_root, out_root, manifest_dir, fs=8000)
    # short (1) + long 80003 (3 segments) = 4
    assert summary["tr"] == 4
    assert summary["cv"] == 4
    assert summary["tt"] == 2

    train_ds = SeparationDataset(
        max_len=32000,
        fs=8000,
        partition="train",
        scp_mix=manifest_dir / "tr_mix.scp",
        scp_spks=[manifest_dir / "tr_s1.scp", manifest_dir / "tr_s2.scp"],
    )
    assert len(train_ds) == 4
    items = [train_ds[i] for i in range(4)]
    for item in items:
        assert item["num_sample"] % 4 == 0
        assert item["num_sample"] <= 32000

    sizes, mix, srcs, keys = collate_separation_batch(items[:2])
    assert mix.shape[0] == 2
    assert len(srcs) == 2
    assert len(keys) == 2
    assert torch.equal(sizes, torch.sort(sizes, descending=True).values)

    test_ds = SeparationDataset(
        max_len=32000,
        fs=8000,
        partition="test",
        scp_mix=manifest_dir / "tt_mix.scp",
        scp_spks=[manifest_dir / "tt_s1.scp", manifest_dir / "tt_s2.scp"],
    )
    # test keeps full uncropped length (only % 4 tail trimmed)
    lengths = sorted(test_ds[i]["num_sample"] for i in range(2))
    assert lengths == [24000, 80000]
