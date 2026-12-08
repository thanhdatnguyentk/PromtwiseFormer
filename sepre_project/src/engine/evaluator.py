"""Test-set evaluator exporting per-utterance SI-SNRi / SDRi CSV for paired t-tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm

from src.losses.pit_sisnr import compute_pit_sdri, compute_pit_sisnri


@torch.inference_mode()
def evaluate_model(
    model: torch.nn.Module,
    test_loader,
    device: torch.device,
    output_dir: str | Path,
    checkpoint_label: str = "",
    compute_sdri: bool = True,
    max_utts: int | None = None,
    show_pbar: bool = True,
) -> dict:
    """Evaluate `model` on `test_loader` (batch_size=1) and export per-utterance CSV + summary JSON."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "per_utterance_metrics.csv"
    summary_path = out_dir / "summary.json"

    model = model.to(device)
    model.eval()

    sisnri_list: list[float] = []
    sdri_list: list[float] = []
    total_iters = min(len(test_loader), max_utts) if max_utts else len(test_loader)

    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["utt_id", "sisnri", "sdri", "spk0_sisnri", "spk1_sisnri"])

        pbar = tqdm(
            test_loader,
            total=total_iters,
            desc="Evaluating test set",
            unit="utt",
            disable=not show_pbar,
            dynamic_ncols=True,
        )
        for idx, (_, mixture, targets, keys) in enumerate(pbar):
            if max_utts is not None and idx >= max_utts:
                break
            if len(keys) != 1:
                raise ValueError(f"Evaluation requires batch_size=1, got {len(keys)}")

            utt_id = Path(keys[0]).stem
            mixture_dev = mixture.to(device, non_blocking=True)
            targets_dev = [t.to(device, non_blocking=True) for t in targets]

            estims, _ = model(mixture_dev, return_aux=False)
            mean_sisnri, per_spk_sisnri = compute_pit_sisnri(estims, targets_dev, mixture_dev)
            sisnri_list.append(mean_sisnri)

            if compute_sdri:
                mean_sdri, _ = compute_pit_sdri(estims, targets_dev, mixture_dev)
                sdri_list.append(mean_sdri)
                sdri_cell = f"{mean_sdri:.6f}"
            else:
                sdri_cell = ""

            writer.writerow(
                [
                    utt_id,
                    f"{mean_sisnri:.6f}",
                    sdri_cell,
                    f"{per_spk_sisnri[0]:.6f}",
                    f"{per_spk_sisnri[1]:.6f}",
                ]
            )

            del mixture_dev, targets_dev, estims
            if show_pbar and (idx + 1) % 50 == 0:
                pbar.set_postfix(SISNRi=f"{np.mean(sisnri_list):.3f}")

        pbar.close()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    summary = {
        "checkpoint": str(checkpoint_label),
        "num_utts": len(sisnri_list),
        "mean_sisnri": float(np.mean(sisnri_list)) if sisnri_list else 0.0,
        "std_sisnri": float(np.std(sisnri_list)) if sisnri_list else 0.0,
        "mean_sdri": float(np.mean(sdri_list)) if sdri_list else None,
        "std_sdri": float(np.std(sdri_list)) if sdri_list else None,
        "csv_path": str(csv_path.resolve()),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
