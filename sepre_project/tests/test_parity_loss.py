"""Numerical parity tests for time-domain, magnitude-aux, SI-SNRi losses, and alpha schedule."""

from __future__ import annotations

from pathlib import Path
import sys
import torch
import yaml

from src.losses.pit_sisnr import (
    PITMagSISNRLoss,
    PITTimeSISNRLoss,
    build_criterion,
    compute_pit_sisnri,
)

NLP_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_ROOT = NLP_ROOT / "references" / "SepReformer"
CLEAN_CFG = Path(__file__).resolve().parents[1] / "configs" / "a0_sepreformer_b.yaml"


def _import_official_criterions():
    if str(OFFICIAL_ROOT) not in sys.path:
        sys.path.insert(0, str(OFFICIAL_ROOT))
    from utils.implements.criterions import PIT_SISNR_mag, PIT_SISNR_time, PIT_SISNRi

    return PIT_SISNR_time, PIT_SISNR_mag, PIT_SISNRi


def test_loss_parity_with_official():
    PIT_SISNR_time, PIT_SISNR_mag, PIT_SISNRi = _import_official_criterions()
    device = torch.device("cpu")

    torch.manual_seed(42)
    batch_size, seq_len = 2, 16000
    estims = [torch.randn(batch_size, seq_len), torch.randn(batch_size, seq_len)]
    targets = [torch.randn(batch_size, seq_len), torch.randn(batch_size, seq_len)]
    input_sizes = torch.tensor([seq_len, seq_len], dtype=torch.float32)

    ref_time = PIT_SISNR_time(device=device, num_spks=2, scale_inv=True)
    clean_time = PITTimeSISNRLoss(num_spks=2, scale_inv=True, clip_sisnr_db=30.0)
    v_ref_time = ref_time(estims=estims, input_sizes=input_sizes, target_attr=targets).item()
    v_clean_time = clean_time(estims, targets).item()
    assert abs(v_ref_time - v_clean_time) < 1.0e-4

    ref_mag = PIT_SISNR_mag(
        device=device,
        frame_length=512,
        frame_shift=128,
        window="hann",
        num_stages=4,
        num_spks=2,
        scale_inv=True,
        mel_opt=False,
    )
    clean_mag = PITMagSISNRLoss(num_spks=2, frame_length=512, frame_shift=128, window="hann", scale_inv=True)
    for stage_idx in range(4):
        v_ref_mag = ref_mag(estims=estims, idx=stage_idx, input_sizes=input_sizes, target_attr=targets).item()
        v_clean_mag = clean_mag(estims, targets).item()
        assert abs(v_ref_mag - v_clean_mag) < 1.0e-4

    # Test utterance-level SI-SNRi (batch_size=1)
    mix_1 = torch.randn(1, seq_len)
    est_1 = [torch.randn(1, seq_len), torch.randn(1, seq_len)]
    tgt_1 = [torch.randn(1, seq_len), torch.randn(1, seq_len)]
    ref_sisnri = PIT_SISNRi(device=device, num_spks=2, scale_inv=True)
    ref_val, ref_per_spk = ref_sisnri(
        estims=est_1,
        mixture=mix_1,
        input_sizes=torch.tensor([seq_len], dtype=torch.float32),
        target_attr=tgt_1,
        eps=1.0e-15,
    )
    clean_val, clean_per_spk = compute_pit_sisnri(est_1, tgt_1, mix_1, eps=1.0e-15)
    assert abs((ref_val.item() / 2.0) - clean_val) < 1.0e-4
    for a, b in zip(ref_per_spk.tolist(), clean_per_spk):
        assert abs(a - b) < 1.0e-4


def test_alpha_schedule():
    cfg = yaml.safe_load(CLEAN_CFG.read_text(encoding="utf-8"))
    criterion = build_criterion(cfg)

    assert criterion.get_alpha(1) == 0.4
    assert criterion.get_alpha(50) == 0.4
    assert criterion.get_alpha(100) == 0.4
    assert abs(criterion.get_alpha(101) - 0.4 * 0.8) < 1e-12
    assert abs(criterion.get_alpha(105) - 0.4 * 0.8) < 1e-12
    assert abs(criterion.get_alpha(106) - 0.4 * (0.8 ** 2)) < 1e-12
    assert abs(criterion.get_alpha(111) - 0.4 * (0.8 ** 3)) < 1e-12
