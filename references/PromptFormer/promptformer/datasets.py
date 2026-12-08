from __future__ import annotations

import random
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from loguru import logger
from torch.utils.data import DataLoader, Dataset

from .utils import parse_scp, resolve_path


@dataclass(frozen=True)
class PartitionSpec:
    mixture: Path
    sources: tuple[Path, ...]


def _trim_to_common_stride(
    signals: list[np.ndarray],
    stride: int,
) -> list[np.ndarray]:
    common_length = min(len(signal) for signal in signals)
    common_length -= common_length % stride
    if common_length == 0:
        raise ValueError("Audio is shorter than the encoder stride")
    return [signal[:common_length] for signal in signals]


class AudioSeparationDataset(Dataset):
    """Fixed-mixture speech-separation dataset backed by SCP manifests."""

    def __init__(
        self,
        sample_rate: int,
        max_train_length: int,
        encoder_stride: int,
        partition: str,
        spec: PartitionSpec,
    ):
        self.sample_rate = sample_rate
        self.max_train_length = max_train_length
        self.encoder_stride = encoder_stride
        self.partition = partition
        self.mixture_map = parse_scp(spec.mixture)
        self.source_maps = [parse_scp(path) for path in spec.sources]
        self.keys = sorted(self.mixture_map)
        self._validate_keys()
        logger.info("Loaded {} {} utterances", partition, len(self.keys))

    def _validate_keys(self) -> None:
        mixture_keys = set(self.mixture_map)
        if not mixture_keys:
            raise ValueError(f"Empty mixture manifest for partition {self.partition}")
        for index, source_map in enumerate(self.source_maps, start=1):
            source_keys = set(source_map)
            if source_keys != mixture_keys:
                missing = sorted(mixture_keys - source_keys)[:3]
                extra = sorted(source_keys - mixture_keys)[:3]
                raise ValueError(
                    f"Source {index} keys do not match mixture keys "
                    f"(missing={missing}, extra={extra})"
                )

    def __len__(self) -> int:
        return len(self.keys)

    def _load_audio(self, path: Path) -> np.ndarray:
        if not path.is_file():
            raise FileNotFoundError(f"Missing audio file: {path}")
        audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
        if sample_rate != self.sample_rate:
            raise ValueError(f"Expected {self.sample_rate} Hz audio, got {sample_rate} Hz: {path}")
        audio = audio.mean(axis=1)
        return np.asarray(audio, dtype=np.float32)

    def _crop_training_sample(
        self,
        mixture: np.ndarray,
        sources: list[np.ndarray],
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        if self.partition != "train" or len(mixture) <= self.max_train_length:
            return mixture, sources
        start = random.randint(0, len(mixture) - self.max_train_length)
        end = start + self.max_train_length
        return mixture[start:end], [source[start:end] for source in sources]

    def __getitem__(self, index: int) -> dict:
        key = self.keys[index]
        mixture = self._load_audio(self.mixture_map[key])
        sources = [self._load_audio(source_map[key]) for source_map in self.source_maps]
        signals = _trim_to_common_stride(
            [mixture, *sources],
            stride=self.encoder_stride,
        )
        mixture, sources = self._crop_training_sample(signals[0], signals[1:])
        return {
            "key": key,
            "num_samples": len(mixture),
            "mixture": mixture,
            "sources": sources,
        }


def _build_partition_spec(
    dataset_config: dict,
    partition: str,
    config_dir: Path,
) -> PartitionSpec:
    scp_dir = resolve_path(config_dir, dataset_config["scp_dir"])
    if not scp_dir.is_dir():
        raise FileNotFoundError(f"Missing SCP directory: {scp_dir}")

    partition_config = dataset_config[partition]
    mixture = resolve_path(scp_dir, partition_config["mixture"])
    sources = tuple(resolve_path(scp_dir, path) for path in partition_config["sources"])
    return PartitionSpec(mixture=mixture, sources=sources)


def separation_collate(
    batch: list[dict],
    num_speakers: int,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[str]]:
    batch = sorted(batch, key=lambda item: item["num_samples"], reverse=True)
    lengths = torch.tensor([item["num_samples"] for item in batch], dtype=torch.long)
    mixtures = torch.nn.utils.rnn.pad_sequence(
        [torch.from_numpy(item["mixture"]) for item in batch],
        batch_first=True,
    )
    sources = [
        torch.nn.utils.rnn.pad_sequence(
            [torch.from_numpy(item["sources"][speaker_index]) for item in batch],
            batch_first=True,
        )
        for speaker_index in range(num_speakers)
    ]
    keys = [item["key"] for item in batch]
    return lengths, mixtures, sources, keys


def build_dataloaders(config: dict) -> dict[str, DataLoader]:
    dataset_config = config["dataset"]
    dataloader_config = config["dataloader"]
    config_dir = Path(config["_config_path"]).parent
    num_speakers = int(config["model"]["num_speakers"])
    encoder_stride = int(config["model"]["audio_encoder"]["stride"])
    num_workers = int(dataloader_config.get("num_workers", 0))

    dataloaders: dict[str, DataLoader] = {}
    for partition in ("train", "valid", "test"):
        spec = _build_partition_spec(dataset_config, partition, config_dir)
        if len(spec.sources) != num_speakers:
            raise ValueError(
                f"{partition} defines {len(spec.sources)} sources, "
                f"but the model expects {num_speakers}"
            )

        dataset = AudioSeparationDataset(
            sample_rate=int(dataset_config["sample_rate"]),
            max_train_length=int(dataset_config["max_length"]),
            encoder_stride=encoder_stride,
            partition=partition,
            spec=spec,
        )
        dataloaders[partition] = DataLoader(
            dataset,
            batch_size=1 if partition == "test" else int(dataloader_config["batch_size"]),
            shuffle=partition == "train",
            pin_memory=bool(dataloader_config.get("pin_memory", False)),
            num_workers=num_workers,
            drop_last=(
                bool(dataloader_config.get("drop_last", False)) if partition == "train" else False
            ),
            collate_fn=partial(separation_collate, num_speakers=num_speakers),
            multiprocessing_context="spawn" if num_workers > 0 else None,
        )
    return dataloaders
