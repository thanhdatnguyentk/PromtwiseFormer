from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from loguru import logger


def setup_logger() -> None:
    logger.remove()
    logger.add(
        sink=lambda message: print(message, end=""),
        level="INFO",
        colorize=True,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_path(base_dir: str | Path, value: str | None) -> Path | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return Path(base_dir) / path


def parse_scp(path: str | Path) -> dict[str, Path]:
    entries: dict[str, Path] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split(maxsplit=1)
            if len(parts) != 2:
                raise ValueError(f"Invalid SCP line in {path}: {line!r}")
            key, value = parts
            if key in entries:
                raise ValueError(f"Duplicate key {key!r} in {path}")
            entries[key] = Path(value).expanduser()
    return entries


def select_device(runtime_config: dict) -> tuple[torch.device, list[int]]:
    requested = str(runtime_config.get("device", "auto")).lower()
    configured_devices = [int(device) for device in runtime_config.get("devices", [])]

    if requested == "cpu":
        return torch.device("cpu"), []

    if requested == "auto":
        if not torch.cuda.is_available():
            return torch.device("cpu"), []
        devices = configured_devices or [0]
        return torch.device(f"cuda:{devices[0]}"), devices

    if requested == "cuda" or requested.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA was requested but is unavailable: {requested}")
        if requested.startswith("cuda:"):
            primary = int(requested.split(":", maxsplit=1)[1])
            devices = configured_devices or [primary]
        else:
            devices = configured_devices or [0]
        return torch.device(f"cuda:{devices[0]}"), devices

    raise ValueError("runtime.device must be one of: auto, cpu, cuda, or cuda:<index>")


def checkpoint_state(
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loss: float,
    valid_loss: float,
    config: dict,
    scheduler_state_dict: dict | None = None,
    best_valid_loss: float | None = None,
) -> dict:
    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_loss": train_loss,
        "valid_loss": valid_loss,
        "config": config,
    }
    if scheduler_state_dict is not None:
        state["scheduler_state_dict"] = scheduler_state_dict
    if best_valid_loss is not None:
        state["best_valid_loss"] = best_valid_loss
    return state


def save_checkpoint(
    path: str | Path,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loss: float,
    valid_loss: float,
    config: dict,
    scheduler_state_dict: dict | None = None,
    best_valid_loss: float | None = None,
) -> None:
    torch.save(
        checkpoint_state(
            epoch,
            model,
            optimizer,
            train_loss,
            valid_loss,
            config,
            scheduler_state_dict=scheduler_state_dict,
            best_valid_loss=best_valid_loss,
        ),
        Path(path),
    )


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: torch.device | str = "cpu",
) -> dict:
    checkpoint = torch.load(Path(path), map_location=map_location)
    state_dict = dict(checkpoint["model_state_dict"])
    # Early all-shared PromptFormer checkpoints serialized two aliases of the
    # same conditioning MLP. They carry no unique parameters.
    state_dict = {
        key: value
        for key, value in state_dict.items()
        if ".condition_left." not in key and ".condition_right." not in key
    }
    model.load_state_dict(state_dict, strict=True)
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint


def find_latest_checkpoint(directory: str | Path) -> Path | None:
    directory = Path(directory)
    if not directory.exists():
        return None
    checkpoints = sorted(directory.glob("epoch.*.pth"))
    return checkpoints[-1] if checkpoints else None
