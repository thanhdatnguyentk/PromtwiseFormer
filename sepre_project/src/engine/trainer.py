"""Single-GPU RTX 5050 trainer for clean-room SepReformer-B (A0) and extensions."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import time
import warnings
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.losses.pit_sisnr import MultiStageSeparationLoss
from src.utils.checkpoint import CheckpointManager
from src.utils.seed import get_rng_state, set_rng_state


class WarmupConstantSchedule(torch.optim.lr_scheduler.LambdaLR):
    """Linear warmup over `warmup_steps` iterations, then constant 1.0 multiplier."""

    def __init__(self, optimizer: torch.optim.Optimizer, warmup_steps: int, last_epoch: int = -1):
        self.warmup_steps = max(1, int(warmup_steps))
        super().__init__(optimizer, self._lr_lambda, last_epoch=last_epoch)

    def _lr_lambda(self, step: int) -> float:
        if step < self.warmup_steps:
            return float(step) / float(self.warmup_steps)
        return 1.0


def configure_cuda_runtime(runtime_cfg: dict) -> torch.device:
    """Configure device, TF32 flags, and cuDNN behavior for RTX 5050 Blackwell."""
    req_device = str(runtime_cfg.get("device", "cuda"))
    if req_device.startswith("cuda") and torch.cuda.is_available():
        device = torch.device(req_device)
        tf32 = bool(runtime_cfg.get("tf32", True))
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        torch.backends.cudnn.benchmark = bool(runtime_cfg.get("cudnn_benchmark", False))
        return device
    return torch.device("cpu")


class Trainer:
    """Fault-tolerant, VRAM-hygienic single-GPU trainer preserving batch_size=2."""

    def __init__(
        self,
        cfg: dict,
        model: torch.nn.Module,
        criterion: MultiStageSeparationLoss,
        train_loader,
        valid_loader,
        device: torch.device,
        output_dir: str | Path,
        resume_path: str | Path | None = None,
    ):
        self.cfg = cfg
        self.device = device
        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)
        self.train_loader = train_loader
        self.valid_loader = valid_loader

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = self.output_dir / "checkpoints"
        self.tb_dir = self.output_dir / "tensorboard"
        self.metrics_path = self.output_dir / "metrics.jsonl"

        self.logger = self._build_logger(self.output_dir / "train.log")
        self.writer = SummaryWriter(log_dir=str(self.tb_dir))

        opt_cfg = cfg["optimizer"]
        if opt_cfg.get("type", "AdamW") != "AdamW":
            raise ValueError(f"Unsupported optimizer: {opt_cfg.get('type')}")
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(opt_cfg["lr"]),
            betas=tuple(float(b) for b in opt_cfg.get("betas", [0.9, 0.999])),
            weight_decay=float(opt_cfg.get("weight_decay", 1.0e-2)),
        )

        sched_cfg = cfg["scheduler"]
        self.warmup_steps = int(sched_cfg["warmup_steps"])
        self.start_scheduling_epoch = int(sched_cfg["start_scheduling_epoch"])
        plateau_cfg = sched_cfg["plateau"]
        self.warmup_scheduler = WarmupConstantSchedule(self.optimizer, warmup_steps=self.warmup_steps)
        self.plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode=str(plateau_cfg.get("mode", "min")),
            factor=float(plateau_cfg.get("factor", 0.8)),
            patience=int(plateau_cfg.get("patience", 2)),
            min_lr=float(plateau_cfg.get("min_lr", 1.0e-10)),
        )

        tr_cfg = cfg["trainer"]
        self.max_epochs = int(tr_cfg["max_epochs"])
        self.grad_clip_norm = float(tr_cfg.get("grad_clip_norm", 5.0))
        self.log_interval = int(tr_cfg.get("log_interval", 200))

        self.ckpt_manager = CheckpointManager(
            ckpt_dir=self.ckpt_dir,
            keep_last_n=int(tr_cfg.get("keep_last_n", 5)),
            milestone_epochs=tuple(int(e) for e in tr_cfg.get("milestone_epochs", [100, 180])),
        )

        # Initialized OUTSIDE the epoch loop (fixes official SepReformer bug).
        self.best_valid_loss = float("inf")
        self.start_epoch = 1
        self.global_step = 0

        if resume_path is not None:
            self._load_resume_checkpoint(Path(resume_path))

    @staticmethod
    def _build_logger(log_file: Path) -> logging.Logger:
        logger = logging.getLogger(f"sepre.trainer.{log_file.parent.name}")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

        fh = logging.FileHandler(str(log_file), encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
        return logger

    def _load_resume_checkpoint(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {path}")
        ckpt = torch.load(str(path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "plateau_scheduler_state_dict" in ckpt:
            self.plateau_scheduler.load_state_dict(ckpt["plateau_scheduler_state_dict"])
        if "warmup_scheduler_state_dict" in ckpt:
            self.warmup_scheduler.load_state_dict(ckpt["warmup_scheduler_state_dict"])
        self.best_valid_loss = float(ckpt.get("best_valid_loss", float("inf")))
        self.start_epoch = int(ckpt["epoch"]) + 1
        self.global_step = int(ckpt.get("global_step", 0))
        set_rng_state(ckpt.get("rng_state"))
        self.logger.info(
            f"Resumed from {path} | next_epoch={self.start_epoch} | best_valid_loss={self.best_valid_loss:.4f} | lr={self.current_lr:.3e}"
        )

    @property
    def current_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def _train_epoch(self, epoch: int, max_steps: int | None = None, show_pbar: bool = True) -> tuple[float, float, int]:
        self.model.train()
        total_time_loss = 0.0
        total_aux_loss = 0.0
        num_batches = 0
        t_epoch_start = time.perf_counter()

        total_iters = min(len(self.train_loader), max_steps) if max_steps else len(self.train_loader)
        pbar = tqdm(
            self.train_loader,
            total=total_iters,
            desc=f"Train Ep {epoch}/{self.max_epochs}",
            unit="batch",
            disable=not show_pbar,
            dynamic_ncols=True,
        )

        for _, mixture, targets, _ in pbar:
            if max_steps is not None and num_batches >= max_steps:
                break

            num_batches += 1
            self.global_step += 1

            # Linear warmup only during Epoch 1 (matches official SepReformer).
            if epoch == 1:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    self.warmup_scheduler.step()

            mixture_dev = mixture.to(self.device, non_blocking=True)
            targets_dev = [t.to(self.device, non_blocking=True) for t in targets]

            self.optimizer.zero_grad(set_to_none=True)
            estim_main, estim_aux = self.model(mixture_dev, return_aux=True)
            loss, time_per_spk, aux_per_spk, _ = self.criterion(estim_main, estim_aux, targets_dev, epoch=epoch)
            loss.backward()

            if self.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.optimizer.step()

            total_time_loss += time_per_spk
            total_aux_loss += aux_per_spk

            # Explicit tensor lifetime release to protect 8 GB VRAM.
            del mixture_dev, targets_dev, estim_main, estim_aux, loss

            if show_pbar and (num_batches % 20 == 0 or num_batches == total_iters):
                pbar.set_postfix(
                    T_loss=f"{total_time_loss / num_batches:.3f}",
                    Aux=f"{total_aux_loss / num_batches:.3f}",
                    LR=f"{self.current_lr:.2e}",
                )

            if self.log_interval > 0 and (num_batches % self.log_interval == 0 or num_batches == total_iters):
                elapsed = time.perf_counter() - t_epoch_start
                self.logger.info(
                    f"Epoch {epoch:03d} [{num_batches}/{total_iters}] | "
                    f"T_loss={total_time_loss / num_batches:.4f} | Aux={total_aux_loss / num_batches:.4f} | "
                    f"LR={self.current_lr:.2e} | {elapsed:.1f}s"
                )

        pbar.close()
        return total_time_loss / max(1, num_batches), total_aux_loss / max(1, num_batches), num_batches

    @torch.inference_mode()
    def validate(self, epoch: int, max_steps: int | None = None, show_pbar: bool = True) -> tuple[float, float, int]:
        self.model.eval()
        total_time_loss = 0.0
        total_aux_loss = 0.0
        num_batches = 0

        total_iters = min(len(self.valid_loader), max_steps) if max_steps else len(self.valid_loader)
        pbar = tqdm(
            self.valid_loader,
            total=total_iters,
            desc=f"Valid Ep {epoch}/{self.max_epochs}",
            unit="batch",
            disable=not show_pbar,
            dynamic_ncols=True,
        )

        for _, mixture, targets, _ in pbar:
            if max_steps is not None and num_batches >= max_steps:
                break

            num_batches += 1
            mixture_dev = mixture.to(self.device, non_blocking=True)
            targets_dev = [t.to(self.device, non_blocking=True) for t in targets]

            estim_main, estim_aux = self.model(mixture_dev, return_aux=True)
            loss, time_per_spk, aux_per_spk, _ = self.criterion(estim_main, estim_aux, targets_dev, epoch=epoch)

            total_time_loss += time_per_spk
            total_aux_loss += aux_per_spk
            del mixture_dev, targets_dev, estim_main, estim_aux, loss

        pbar.close()
        return total_time_loss / max(1, num_batches), total_aux_loss / max(1, num_batches), num_batches

    def fit(
        self,
        max_epochs: int | None = None,
        max_train_steps: int | None = None,
        max_valid_steps: int | None = None,
        show_pbar: bool = True,
    ) -> list[dict]:
        """Run training from `self.start_epoch` up to `max_epochs`."""
        target_epochs = int(max_epochs) if max_epochs is not None else self.max_epochs
        history: list[dict] = []

        self.logger.info(
            f"Starting training | device={self.device} | tf32={torch.backends.cuda.matmul.allow_tf32 if self.device.type == 'cuda' else False} "
            f"| start_epoch={self.start_epoch} | target_epochs={target_epochs} | start_scheduling={self.start_scheduling_epoch}"
        )

        for epoch in range(self.start_epoch, target_epochs + 1):
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)

            t0 = time.perf_counter()
            train_time, train_aux, train_batches = self._train_epoch(
                epoch, max_steps=max_train_steps, show_pbar=show_pbar
            )

            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            valid_time, valid_aux, valid_batches = self.validate(
                epoch, max_steps=max_valid_steps, show_pbar=show_pbar
            )

            if self.device.type == "cuda":
                torch.cuda.empty_cache()
                peak_vram_gb = torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 3)
            else:
                peak_vram_gb = 0.0

            lr_before_sched = self.current_lr
            if epoch > self.start_scheduling_epoch:
                self.plateau_scheduler.step(valid_time)
            lr_after_sched = self.current_lr

            alpha = self.criterion.get_alpha(epoch)
            is_best = self.ckpt_manager.save(
                epoch=epoch,
                global_step=self.global_step,
                model=self.model,
                optimizer=self.optimizer,
                plateau_scheduler=self.plateau_scheduler,
                warmup_scheduler=self.warmup_scheduler,
                alpha=alpha,
                best_valid_loss=self.best_valid_loss,
                valid_loss=valid_time,
                rng_state=get_rng_state(),
                config=self.cfg,
            )
            if is_best:
                self.best_valid_loss = valid_time

            elapsed_sec = time.perf_counter() - t0
            record = {
                "epoch": epoch,
                "global_step": self.global_step,
                "train_time_loss": round(train_time, 6),
                "train_aux_loss": round(train_aux, 6),
                "valid_time_loss": round(valid_time, 6),
                "valid_aux_loss": round(valid_aux, 6),
                "best_valid_loss": round(self.best_valid_loss, 6),
                "is_best": is_best,
                "lr": lr_after_sched,
                "lr_used_in_epoch": lr_before_sched,
                "alpha": round(alpha, 6),
                "peak_vram_gb": round(peak_vram_gb, 4),
                "epoch_sec": round(elapsed_sec, 2),
                "train_batches": train_batches,
                "valid_batches": valid_batches,
            }
            history.append(record)

            with self.metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")

            self.writer.add_scalars(
                "Loss/time",
                {"train": train_time, "valid": valid_time},
                epoch,
            )
            self.writer.add_scalars(
                "Loss/aux_mag",
                {"train": train_aux, "valid": valid_aux},
                epoch,
            )
            self.writer.add_scalar("Train/lr", lr_after_sched, epoch)
            self.writer.add_scalar("Train/alpha", alpha, epoch)
            self.writer.add_scalar("System/peak_vram_gb", peak_vram_gb, epoch)
            self.writer.flush()

            self.logger.info(
                f"Epoch {epoch:03d} | Train T={train_time:.4f} Aux={train_aux:.4f} | "
                f"Valid T={valid_time:.4f} Aux={valid_aux:.4f} (Best={self.best_valid_loss:.4f}) | "
                f"LR={lr_after_sched:.2e} | alpha={alpha:.4f} | PeakVRAM={peak_vram_gb:.2f} GB | {elapsed_sec:.1f}s"
            )

        self.writer.close()
        return history
