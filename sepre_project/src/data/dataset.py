"""Clean-room WSJ0-2mix Dataset and DataLoader builders."""

from __future__ import annotations

from pathlib import Path
import random
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset


def parse_scp(scp_path: str | Path) -> dict[str, str]:
    """Parse a two-column `.scp` manifest (`<utt_key> <wav_path>`)."""
    path = Path(scp_path)
    if not path.exists():
        raise FileNotFoundError(f"SCP manifest not found: {path}")
    mapping: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            tokens = line.strip().split(maxsplit=1)
            if not tokens:
                continue
            if len(tokens) != 2:
                raise ValueError(f"Malformed SCP line in {path}: {line!r}")
            key, wav_path = tokens
            mapping[key] = wav_path
    return mapping


def _load_wav_float32(wav_path: str | Path, expected_fs: int) -> torch.Tensor:
    path = Path(wav_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    audio, fs = sf.read(str(path), dtype="float32")
    if fs != expected_fs:
        raise ValueError(f"Expected {expected_fs} Hz for {path}, got {fs} Hz")
    if audio.ndim > 1:
        audio = audio[:, 0]
    return torch.from_numpy(audio)


class SeparationDataset(Dataset):
    """Dataset for 2-speaker mixture separation following official SepReformer length handling."""

    def __init__(
        self,
        max_len: int,
        fs: int,
        partition: str,
        scp_mix: str | Path,
        scp_spks: list[str | Path],
    ):
        self.max_len = int(max_len)
        self.fs = int(fs)
        self.partition = partition
        self.mix_map = parse_scp(scp_mix)
        self.spk_maps = [parse_scp(p) for p in scp_spks]
        self.keys = list(self.mix_map.keys())
        for key in self.keys:
            for spk_map in self.spk_maps:
                if key not in spk_map:
                    raise KeyError(f"Utterance {key!r} missing from speaker SCP manifest")

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, index: int) -> dict:
        key = self.keys[index]
        mix = _load_wav_float32(self.mix_map[key], self.fs)
        srcs = [_load_wav_float32(spk_map[key], self.fs) for spk_map in self.spk_maps]

        # Ensure sample count is divisible by AudioEncoder stride (4).
        remains = mix.shape[0] % 4
        if remains != 0:
            mix = mix[:-remains]
            srcs = [s[:-remains] for s in srcs]

        if self.partition != "test" and mix.shape[0] > self.max_len:
            start = random.randint(0, mix.shape[0] - self.max_len)
            end = start + self.max_len
            mix = mix[start:end]
            srcs = [s[start:end] for s in srcs]

        return {
            "num_sample": int(mix.shape[0]),
            "mix": mix,
            "src": srcs,
            "key": key,
        }


def collate_separation_batch(batch: list[dict]) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[str]]:
    """Top-level picklable collate function sorting descending by utterance length."""
    if not isinstance(batch, list) or len(batch) == 0:
        raise ValueError("Batch must be a non-empty list of utterance dicts")

    ordered = sorted(batch, key=lambda item: item["num_sample"], reverse=True)
    num_spks = len(ordered[0]["src"])
    mixture = torch.nn.utils.rnn.pad_sequence([item["mix"] for item in ordered], batch_first=True)
    sources = [
        torch.nn.utils.rnn.pad_sequence([item["src"][spk_idx] for item in ordered], batch_first=True)
        for spk_idx in range(num_spks)
    ]
    input_sizes = torch.tensor([item["num_sample"] for item in ordered], dtype=torch.float32)
    keys = [item["key"] for item in ordered]
    return input_sizes, mixture, sources, keys


def build_dataloaders(
    cfg: dict,
    base_dir: str | Path = ".",
    partitions: tuple[str, ...] = ("train", "valid", "test"),
) -> dict[str, DataLoader]:
    """Build DataLoaders for requested partitions, enforcing batch_size=2 on train/valid."""
    root = Path(base_dir)
    ds_cfg = cfg["dataset"]
    dl_cfg = cfg["dataloader"]
    manifests_dir = Path(ds_cfg["manifests_dir"])
    if not manifests_dir.is_absolute():
        manifests_dir = root / manifests_dir

    train_batch_size = int(dl_cfg["batch_size"])
    if train_batch_size != 2:
        raise ValueError(
            f"Hard spec rule: dataloader.batch_size must be 2 to preserve BatchNorm1d stats, got {train_batch_size}"
        )

    loaders: dict[str, DataLoader] = {}
    for part in partitions:
        part_cfg = ds_cfg[part]
        spk_keys = sorted(k for k in part_cfg if k.startswith("spk"))
        dataset = SeparationDataset(
            max_len=int(ds_cfg["max_len"]),
            fs=int(ds_cfg["sampling_rate"]),
            partition=part,
            scp_mix=manifests_dir / part_cfg["mixture"],
            scp_spks=[manifests_dir / part_cfg[k] for k in spk_keys],
        )
        is_test = part == "test"
        num_workers = int(dl_cfg.get("num_workers", 2))
        loaders[part] = DataLoader(
            dataset=dataset,
            batch_size=1 if is_test else train_batch_size,
            shuffle=(part == "train"),
            pin_memory=bool(dl_cfg.get("pin_memory", True)),
            num_workers=num_workers,
            persistent_workers=bool(dl_cfg.get("persistent_workers", False)) if num_workers > 0 else False,
            drop_last=bool(dl_cfg.get("drop_last", False)),
            collate_fn=collate_separation_batch,
        )
    return loaders
