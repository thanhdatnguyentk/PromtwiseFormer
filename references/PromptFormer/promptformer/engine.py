from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from loguru import logger
from torch.utils.data import DataLoader
from tqdm import tqdm

from .datasets import build_dataloaders
from .losses import (
    MultiResolutionSTFTLoss,
    PermutationInvariantSISNRLoss,
    SDRImprovement,
    SISNRImprovement,
)
from .model import build_model
from .utils import (
    ensure_dir,
    find_latest_checkpoint,
    load_checkpoint,
    resolve_path,
    save_checkpoint,
    select_device,
    set_seed,
)


class LinearWarmup:
    def __init__(self, optimizer: torch.optim.Optimizer, warmup_steps: int):
        if warmup_steps < 1:
            raise ValueError("warmup_steps must be positive")
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.step_count = 0
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        for group in self.optimizer.param_groups:
            group["lr"] = 0.0

    def step(self) -> None:
        if self.step_count >= self.warmup_steps:
            return
        self.step_count += 1
        scale = self.step_count / self.warmup_steps
        for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups):
            group["lr"] = base_lr * scale

    @property
    def finished(self) -> bool:
        return self.step_count >= self.warmup_steps

    def state_dict(self) -> dict:
        return {
            "warmup_steps": self.warmup_steps,
            "step_count": self.step_count,
            "base_lrs": self.base_lrs,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        self.warmup_steps = int(state_dict["warmup_steps"])
        self.step_count = int(state_dict["step_count"])
        self.base_lrs = list(state_dict["base_lrs"])


class PromptFormerSystem:
    def __init__(self, config: dict):
        self.config = config
        set_seed(int(config.get("seed", 42)))
        self.device, self.device_ids = select_device(config["runtime"])

        config_dir = Path(config["_config_path"]).parent
        output_dir = resolve_path(config_dir, config["output_dir"])
        if output_dir is None:
            raise ValueError("output_dir must be configured")
        self.output_dir = ensure_dir(output_dir)
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.tensorboard_dir = self.output_dir / "tensorboard"

        self.model = build_model(config).to(self.device)
        if len(self.device_ids) > 1:
            self.model = torch.nn.DataParallel(self.model, device_ids=self.device_ids)

        num_speakers = int(config["model"]["num_speakers"])
        self.sisnr_loss = PermutationInvariantSISNRLoss(num_speakers)
        self.stft_loss = MultiResolutionSTFTLoss(
            device=self.device,
            resolutions=config["loss"]["multi_resolution_stft"],
            num_speakers=num_speakers,
        )
        self.sisnri_metric = SISNRImprovement(num_speakers)
        self.sdri_metric = SDRImprovement()

        self._dataloaders: dict[str, DataLoader] | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.plateau_scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None
        self.warmup: LinearWarmup | None = None
        self.writer: Any | None = None
        self.wandb_run: Any | None = None
        self.start_epoch = 1
        self.best_valid_loss = float("inf")

    @property
    def dataloaders(self) -> dict[str, DataLoader]:
        if self._dataloaders is None:
            self._dataloaders = build_dataloaders(self.config)
        return self._dataloaders

    def _unwrap_model(self) -> torch.nn.Module:
        if isinstance(self.model, torch.nn.DataParallel):
            return self.model.module
        return self.model

    def _initialize_training(self) -> None:
        if self.optimizer is not None:
            return

        optimization = self.config["optimization"]
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(optimization["learning_rate"]),
            weight_decay=float(optimization["weight_decay"]),
        )
        plateau = optimization["plateau"]
        self.plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=float(plateau["factor"]),
            patience=int(plateau["patience"]),
            min_lr=float(plateau["min_lr"]),
        )
        self.warmup = LinearWarmup(
            self.optimizer,
            warmup_steps=int(optimization["warmup_steps"]),
        )
        tensorboard_config = self.config.get("logging", {}).get("tensorboard", {})
        if tensorboard_config.get("enabled", False):
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError:
                logger.warning("TensorBoard logging is enabled, but tensorboard is not installed")
            else:
                self.writer = SummaryWriter(ensure_dir(self.tensorboard_dir))
        self.wandb_run = self._initialize_wandb()

    def _initialize_wandb(self) -> Any | None:
        wandb_config = self.config.get("logging", {}).get("wandb", {})
        if not wandb_config.get("enabled", False):
            return None
        try:
            import wandb
        except ImportError:
            logger.warning("W&B logging is enabled, but wandb is not installed")
            return None
        return wandb.init(
            project=wandb_config.get("project", "PromptFormer"),
            name=wandb_config.get("name", self.config["experiment"]["name"]),
            tags=wandb_config.get("tags"),
            config=self.config,
            dir=str(self.output_dir),
        )

    def _log_metrics(self, metrics: dict[str, float | int], step: int) -> None:
        if self.wandb_run is not None:
            self.wandb_run.log(metrics, step=step)

    def _scheduler_state(self) -> dict:
        state = {}
        if self.plateau_scheduler is not None:
            state["plateau"] = self.plateau_scheduler.state_dict()
        if self.warmup is not None:
            state["warmup"] = self.warmup.state_dict()
        return state

    def _load_scheduler_state(self, checkpoint: dict) -> None:
        scheduler_state = checkpoint.get("scheduler_state_dict", {})
        if self.plateau_scheduler is not None and "plateau" in scheduler_state:
            self.plateau_scheduler.load_state_dict(scheduler_state["plateau"])
        if self.warmup is not None:
            if "warmup" in scheduler_state:
                self.warmup.load_state_dict(scheduler_state["warmup"])
            else:
                # Legacy checkpoints were written after warm-up without
                # serializing its state. Do not restart warm-up on resume.
                self.warmup.step_count = self.warmup.warmup_steps

    def _resume_training(self, checkpoint_path: str | Path | None) -> None:
        if self.optimizer is None:
            raise RuntimeError("Training is not initialized")
        target = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else find_latest_checkpoint(self.checkpoint_dir)
        )
        if target is None:
            return

        checkpoint = load_checkpoint(
            target,
            self._unwrap_model(),
            optimizer=self.optimizer,
            map_location=self.device,
        )
        self._load_scheduler_state(checkpoint)
        self.start_epoch = int(checkpoint["epoch"]) + 1
        self.best_valid_loss = float(
            checkpoint.get(
                "best_valid_loss",
                checkpoint.get("valid_loss", float("inf")),
            )
        )
        logger.info("Resumed training from {}", target)

    def _auxiliary_weight(self, epoch: int) -> float:
        config = self.config["training"]["auxiliary_loss"]
        initial = float(config["initial_weight"])
        decay_start = int(config["decay_start_epoch"])
        if epoch < decay_start:
            return initial
        decay_steps = 1 + (epoch - decay_start) // max(int(config["decay_every"]), 1)
        return initial * float(config["decay_factor"]) ** decay_steps

    def _run_epoch(
        self,
        partition: str,
        epoch: int,
    ) -> tuple[float, float, float | None]:
        training = partition == "train"
        model = self.model.train(training)
        dataloader = self.dataloaders[partition]
        num_speakers = int(self.config["model"]["num_speakers"])
        accumulation_steps = max(
            1,
            int(self.config["training"]["gradient_accumulation_steps"]),
        )

        total_sisnr_loss = 0.0
        total_stft_loss = 0.0
        total_sisnri = 0.0
        num_batches = 0
        progress = tqdm(dataloader, desc=f"{partition} {epoch}", dynamic_ncols=True)

        if training:
            if self.optimizer is None:
                raise RuntimeError("Training is not initialized")
            self.optimizer.zero_grad(set_to_none=True)

        grad_context = torch.enable_grad() if training else torch.inference_mode()
        with grad_context:
            for lengths, mixture, sources, _ in progress:
                mixture = mixture.to(self.device, non_blocking=True)
                sources = [source.to(self.device, non_blocking=True) for source in sources]
                estimates, auxiliary_estimates = model(mixture)
                estimates = [estimate.contiguous() for estimate in estimates]

                stage_losses = [
                    self.stft_loss(
                        [estimate.contiguous() for estimate in stage_estimates],
                        sources,
                        lengths=lengths,
                    )
                    for stage_estimates in auxiliary_estimates
                ]
                auxiliary_loss = sum(stage_losses) / len(stage_losses)
                main_loss = self.sisnr_loss(estimates, sources, lengths=lengths)

                num_batches += 1
                total_sisnr_loss += main_loss.item() / num_speakers
                total_stft_loss += auxiliary_loss.item() / num_speakers

                if not training:
                    sisnri, _ = self.sisnri_metric(
                        estimates,
                        mixture,
                        sources,
                        lengths=lengths,
                    )
                    total_sisnri += sisnri

                if training:
                    auxiliary_weight = self._auxiliary_weight(epoch)
                    combined = (
                        1.0 - auxiliary_weight
                    ) * main_loss + auxiliary_weight * auxiliary_loss
                    (combined / num_speakers / accumulation_steps).backward()
                    should_step = num_batches % accumulation_steps == 0 or num_batches == len(
                        dataloader
                    )
                    if should_step:
                        clip_norm = float(self.config["training"]["clip_grad_norm"])
                        if clip_norm > 0.0:
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip_norm)
                        if self.warmup is not None:
                            self.warmup.step()
                        self.optimizer.step()
                        self.optimizer.zero_grad(set_to_none=True)

                status = {
                    "sisnr_loss": total_sisnr_loss / num_batches,
                    "stft_loss": total_stft_loss / num_batches,
                }
                if not training:
                    status["sisnri"] = total_sisnri / num_batches
                progress.set_postfix(**status)

        denominator = max(num_batches, 1)
        if num_batches == 0:
            raise RuntimeError(f"The {partition} dataloader is empty")
        mean_sisnri = None if training else total_sisnri / denominator
        return (
            total_sisnr_loss / denominator,
            total_stft_loss / denominator,
            mean_sisnri,
        )

    def train(self, resume: str | Path | None = None) -> None:
        self._initialize_training()
        self._resume_training(resume)
        if self.optimizer is None:
            raise RuntimeError("Training initialization failed")

        training_config = self.config["training"]
        epochs = int(training_config["epochs"])
        checkpoint_start = max(1, int(training_config["checkpoint_start_epoch"]))
        test_epochs = {int(epoch) for epoch in training_config["evaluate_test_epochs"]}
        ensure_dir(self.checkpoint_dir)

        try:
            for epoch in range(self.start_epoch, epochs + 1):
                start_time = time.time()
                train_sisnr, train_stft, _ = self._run_epoch("train", epoch)
                valid_sisnr, valid_stft, valid_sisnri = self._run_epoch("valid", epoch)

                if (
                    self.plateau_scheduler is not None
                    and self.warmup is not None
                    and self.warmup.finished
                ):
                    self.plateau_scheduler.step(valid_sisnr)

                metrics: dict[str, float | int] = {
                    "epoch": epoch,
                    "loss/train_sisnr": train_sisnr,
                    "loss/valid_sisnr": valid_sisnr,
                    "loss/train_mrstft": train_stft,
                    "loss/valid_mrstft": valid_stft,
                    "lr": self.optimizer.param_groups[0]["lr"],
                }
                if valid_sisnri is not None:
                    metrics["metric/valid_sisnri"] = valid_sisnri

                if self.writer is not None:
                    for name, value in metrics.items():
                        if name != "epoch":
                            self.writer.add_scalar(name, value, epoch)
                    self.writer.flush()
                self._log_metrics(metrics, step=epoch)

                if epoch >= checkpoint_start or epoch in test_epochs:
                    is_best = valid_sisnr < self.best_valid_loss
                    if is_best:
                        self.best_valid_loss = valid_sisnr
                    checkpoint_path = self.checkpoint_dir / f"epoch.{epoch:04d}.pth"
                    save_checkpoint(
                        checkpoint_path,
                        epoch,
                        self._unwrap_model(),
                        self.optimizer,
                        train_sisnr,
                        valid_sisnr,
                        self.config,
                        scheduler_state_dict=self._scheduler_state(),
                        best_valid_loss=self.best_valid_loss,
                    )
                    if is_best:
                        save_checkpoint(
                            self.checkpoint_dir / "best.pth",
                            epoch,
                            self._unwrap_model(),
                            self.optimizer,
                            train_sisnr,
                            valid_sisnr,
                            self.config,
                            scheduler_state_dict=self._scheduler_state(),
                            best_valid_loss=self.best_valid_loss,
                        )

                logger.info(
                    "Epoch {:03d} | train SI-SNR loss={:.4f} | "
                    "valid SI-SNR loss={:.4f} | valid SI-SNRi={:.4f} dB | "
                    "lr={:.3e} | {:.2f}s",
                    epoch,
                    train_sisnr,
                    valid_sisnr,
                    valid_sisnri if valid_sisnri is not None else float("nan"),
                    self.optimizer.param_groups[0]["lr"],
                    time.time() - start_time,
                )

                if epoch in test_epochs:
                    sisnri, sdri = self.evaluate(
                        checkpoint=None,
                        save_wavs=False,
                    )
                    self._log_metrics(
                        {"metric/test_sisnri": sisnri, "metric/test_sdri": sdri},
                        step=epoch,
                    )
        finally:
            if self.writer is not None:
                self.writer.close()
            if self.wandb_run is not None:
                self.wandb_run.finish()

    @staticmethod
    def _normalize_audio(audio: np.ndarray, peak: float) -> np.ndarray:
        return peak * audio / max(float(np.max(np.abs(audio))), 1.0e-8)

    def evaluate(
        self,
        checkpoint: str | Path | None = None,
        save_wavs: bool = False,
        output_wav_dir: str | Path | None = None,
    ) -> tuple[float, float]:
        if checkpoint is not None:
            load_checkpoint(
                checkpoint,
                self._unwrap_model(),
                map_location=self.device,
            )

        self.model.eval()
        sample_rate = int(self.config["dataset"]["sample_rate"])
        wav_dir = ensure_dir(output_wav_dir or self.output_dir / "wav_out") if save_wavs else None
        sisnri_total = 0.0
        sdri_total = 0.0
        num_samples = 0

        with (
            (self.output_dir / "test_sisnri.csv").open(
                "w",
                newline="",
                encoding="utf-8",
            ) as sisnri_handle,
            (self.output_dir / "test_sdri.csv").open(
                "w",
                newline="",
                encoding="utf-8",
            ) as sdri_handle,
        ):
            sisnri_writer = csv.writer(sisnri_handle)
            sdri_writer = csv.writer(sdri_handle)
            header = [
                "key",
                *[
                    f"speaker_{index + 1}"
                    for index in range(int(self.config["model"]["num_speakers"]))
                ],
            ]
            sisnri_writer.writerow(header)
            sdri_writer.writerow(header)

            with torch.inference_mode():
                for lengths, mixture, sources, keys in tqdm(
                    self.dataloaders["test"],
                    desc="test",
                    dynamic_ncols=True,
                ):
                    if mixture.shape[0] != 1:
                        raise ValueError("Test evaluation requires batch_size=1")
                    mixture = mixture.to(self.device)
                    sources = [source.to(self.device) for source in sources]
                    estimates, _ = self.model(mixture)
                    estimates = [estimate.contiguous() for estimate in estimates]

                    sisnri, sisnri_per_speaker = self.sisnri_metric(
                        estimates,
                        mixture,
                        sources,
                        lengths=lengths,
                    )
                    sdri, sdri_per_speaker = self.sdri_metric(
                        estimates,
                        mixture,
                        sources,
                    )
                    sisnri_total += sisnri
                    sdri_total += sdri
                    num_samples += 1

                    key = keys[0]
                    sisnri_writer.writerow([key, *sisnri_per_speaker.tolist()])
                    sdri_writer.writerow([key, *sdri_per_speaker.tolist()])

                    if wav_dir is not None:
                        mixture_np = mixture.squeeze(0).cpu().numpy()
                        sf.write(
                            wav_dir / f"{key}_mixture.wav",
                            self._normalize_audio(mixture_np, peak=0.5),
                            sample_rate,
                        )
                        for speaker_index, estimate in enumerate(estimates, start=1):
                            estimate_np = estimate.squeeze(0).cpu().numpy()
                            sf.write(
                                wav_dir / f"{key}_speaker_{speaker_index}.wav",
                                self._normalize_audio(estimate_np, peak=0.5),
                                sample_rate,
                            )

        mean_sisnri = sisnri_total / max(num_samples, 1)
        mean_sdri = sdri_total / max(num_samples, 1)
        if num_samples == 0:
            raise RuntimeError("The test dataloader is empty")
        logger.info(
            "Test results | SI-SNRi={:.4f} dB | SDRi={:.4f} dB",
            mean_sisnri,
            mean_sdri,
        )
        return mean_sisnri, mean_sdri

    def infer_sample(
        self,
        sample_path: str | Path,
        checkpoint: str | Path,
        output_dir: str | Path | None = None,
    ) -> list[Path]:
        load_checkpoint(
            checkpoint,
            self._unwrap_model(),
            map_location=self.device,
        )
        self.model.eval()

        sample_path = Path(sample_path)
        output_dir = ensure_dir(output_dir or sample_path.parent)
        mixture, sample_rate = sf.read(sample_path, dtype="float32")
        if mixture.ndim > 1:
            mixture = mixture.mean(axis=1)
        if mixture.size == 0:
            raise ValueError(f"Input waveform is empty: {sample_path}")

        expected_sample_rate = int(self.config["dataset"]["sample_rate"])
        if sample_rate != expected_sample_rate:
            raise ValueError(f"Expected {expected_sample_rate} Hz audio, got {sample_rate} Hz")

        mixture_tensor = torch.from_numpy(mixture).unsqueeze(0)
        encoder_config = self.config["model"]["audio_encoder"]
        kernel_size = int(encoder_config["kernel_size"])
        stride = int(encoder_config["stride"])
        padded_length = max(mixture_tensor.shape[-1], kernel_size)
        remainder = (padded_length - kernel_size) % stride
        if remainder:
            padded_length += stride - remainder
        mixture_tensor = torch.nn.functional.pad(
            mixture_tensor,
            (0, padded_length - mixture_tensor.shape[-1]),
        )

        with torch.inference_mode():
            estimates, _ = self.model(mixture_tensor.to(self.device))

        output_paths = [output_dir / f"{sample_path.stem}_input.wav"]
        sf.write(
            output_paths[0],
            self._normalize_audio(mixture, peak=0.9),
            expected_sample_rate,
        )
        for speaker_index, estimate in enumerate(estimates, start=1):
            estimate_np = estimate.squeeze(0).cpu().numpy()[: len(mixture)]
            output_path = output_dir / f"{sample_path.stem}_speaker_{speaker_index}.wav"
            sf.write(
                output_path,
                self._normalize_audio(estimate_np, peak=0.9),
                expected_sample_rate,
            )
            output_paths.append(output_path)

        logger.info("Wrote separated audio to {}", output_dir)
        return output_paths


def build_system(config: dict) -> PromptFormerSystem:
    return PromptFormerSystem(config)
