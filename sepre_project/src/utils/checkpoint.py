"""Fault-tolerant atomic checkpointing, rolling window retention, and weight averaging."""

from __future__ import annotations

import os
from pathlib import Path
import torch


def atomic_torch_save(payload: dict, path: str | Path) -> None:
    """Write checkpoint atomically via temporary file + `os.replace`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(target.name + ".tmp")
    torch.save(payload, str(tmp_path))
    os.replace(str(tmp_path), str(target))


class CheckpointManager:
    """Manages `last.pth`, `best_valid.pth`, milestone epochs, and last-N rolling checkpoints."""

    def __init__(
        self,
        ckpt_dir: str | Path,
        keep_last_n: int = 5,
        milestone_epochs: tuple[int, ...] = (100, 180),
    ):
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.keep_last_n = int(keep_last_n)
        self.milestone_epochs = set(int(e) for e in milestone_epochs)

    @property
    def last_path(self) -> Path:
        return self.ckpt_dir / "last.pth"

    @property
    def best_path(self) -> Path:
        return self.ckpt_dir / "best_valid.pth"

    def epoch_path(self, epoch: int) -> Path:
        return self.ckpt_dir / f"epoch_{epoch:04d}.pth"

    def save(
        self,
        epoch: int,
        global_step: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        plateau_scheduler,
        warmup_scheduler,
        alpha: float,
        best_valid_loss: float,
        valid_loss: float,
        rng_state: dict,
        config: dict,
    ) -> bool:
        """Save `last.pth`, rolling/milestone `epoch_XXXX.pth`, and `best_valid.pth` if improved."""
        is_best = valid_loss < best_valid_loss
        new_best = valid_loss if is_best else best_valid_loss

        payload = {
            "epoch": int(epoch),
            "global_step": int(global_step),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "plateau_scheduler_state_dict": plateau_scheduler.state_dict(),
            "warmup_scheduler_state_dict": warmup_scheduler.state_dict(),
            "alpha": float(alpha),
            "best_valid_loss": float(new_best),
            "valid_loss": float(valid_loss),
            "rng_state": rng_state,
            "config": config,
        }

        atomic_torch_save(payload, self.last_path)
        atomic_torch_save(payload, self.epoch_path(epoch))
        if is_best:
            atomic_torch_save(payload, self.best_path)

        self._prune_old_epochs(current_epoch=epoch)
        return is_best

    def _prune_old_epochs(self, current_epoch: int) -> None:
        keep_epochs = set(self.milestone_epochs)
        min_keep = max(1, current_epoch - self.keep_last_n + 1)
        for ep in range(min_keep, current_epoch + 1):
            keep_epochs.add(ep)

        for path in self.ckpt_dir.glob("epoch_*.pth"):
            stem = path.stem  # e.g. epoch_0005
            try:
                ep_num = int(stem.split("_")[1])
            except (IndexError, ValueError):
                continue
            if ep_num not in keep_epochs and path.exists():
                path.unlink()


def average_checkpoints(ckpt_paths: list[str | Path], output_path: str | Path) -> dict:
    """
    Average floating-point model weights and BN running stats across multiple checkpoints.
    Non-floating buffers (e.g., `num_batches_tracked`) are taken from the last checkpoint.
    """
    if not ckpt_paths:
        raise ValueError("ckpt_paths must be non-empty")

    loaded = [torch.load(str(p), map_location="cpu", weights_only=False) for p in ckpt_paths]
    state_dicts = [
        item["model_state_dict"] if isinstance(item, dict) and "model_state_dict" in item else item
        for item in loaded
    ]
    avg_state: dict[str, torch.Tensor] = {}
    num_ckpts = len(state_dicts)

    for key, ref_tensor in state_dicts[-1].items():
        if torch.is_floating_point(ref_tensor):
            acc = sum(sd[key].to(torch.float64) for sd in state_dicts) / float(num_ckpts)
            avg_state[key] = acc.to(ref_tensor.dtype)
        else:
            avg_state[key] = ref_tensor.clone()

    out_payload = {
        "epoch": loaded[-1].get("epoch", None) if isinstance(loaded[-1], dict) else None,
        "averaged_from": [str(p) for p in ckpt_paths],
        "model_state_dict": avg_state,
    }
    atomic_torch_save(out_payload, output_path)
    return out_payload
