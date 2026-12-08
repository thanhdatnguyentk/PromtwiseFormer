"""RTX 5050 VRAM budget, step timing, Trainer LR schedule, resume, and checkpoint averaging tests."""

from __future__ import annotations

import json
from pathlib import Path
import time
import pytest
import torch
from torch.utils.data import DataLoader, Dataset
import yaml

from src.data.dataset import collate_separation_batch
from src.engine.trainer import Trainer, configure_cuda_runtime
from src.losses.pit_sisnr import build_criterion
from src.models.sepreformer import build_model
from src.utils.checkpoint import average_checkpoints
from src.utils.seed import seed_everything

CLEAN_CFG = Path(__file__).resolve().parents[1] / "configs" / "a0_sepreformer_b.yaml"


class _SyntheticSepDataset(Dataset):
    def __init__(self, num_items: int, seq_len: int):
        self.num_items = num_items
        self.seq_len = seq_len

    def __len__(self) -> int:
        return self.num_items

    def __getitem__(self, idx: int) -> dict:
        g = torch.Generator().manual_seed(1000 + idx)
        s1 = torch.randn(self.seq_len, generator=g)
        s2 = torch.randn(self.seq_len, generator=g)
        return {
            "num_sample": self.seq_len,
            "mix": s1 + s2,
            "src": [s1, s2],
            "key": f"utt_{idx:04d}.wav",
        }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_rtx5050_vram_and_timing_batch2():
    cfg = yaml.safe_load(CLEAN_CFG.read_text(encoding="utf-8"))
    device = configure_cuda_runtime(cfg["runtime"])

    # Benchmark 4s (max_len=32000, batch_size=2) used in training/validation
    model = build_model(cfg).to(device).train()
    criterion = build_criterion(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1.0e-2)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    mix = torch.randn(2, 32000, device=device)
    targets = [torch.randn(2, 32000, device=device), torch.randn(2, 32000, device=device)]

    # Warmup step
    optimizer.zero_grad(set_to_none=True)
    out, aux = model(mix, return_aux=True)
    loss, _, _, _ = criterion(out, aux, targets, epoch=1)
    loss.backward()
    optimizer.step()
    del out, aux, loss
    torch.cuda.synchronize()

    # Timed steps
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        out, aux = model(mix, return_aux=True)
        loss, _, _, _ = criterion(out, aux, targets, epoch=1)
        loss.backward()
        optimizer.step()
        del out, aux, loss
    torch.cuda.synchronize()
    ms_per_step = ((time.perf_counter() - t0) / 3.0) * 1000.0
    peak_gb_4s = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
    print(f"\n[RTX 5050 | B=2, T=32000 (4s)] Peak VRAM = {peak_gb_4s:.3f} GB | {ms_per_step:.1f} ms/step")
    assert peak_gb_4s < 7.8

    del model, criterion, optimizer, mix, targets
    torch.cuda.empty_cache()


def test_trainer_schedule_resume_and_averaging(tmp_path: Path):
    cfg = yaml.safe_load(CLEAN_CFG.read_text(encoding="utf-8"))
    cfg["trainer"]["max_epochs"] = 2
    cfg["trainer"]["keep_last_n"] = 2
    cfg["trainer"]["milestone_epochs"] = []
    cfg["scheduler"]["warmup_steps"] = 4

    seed_everything(42)
    device = configure_cuda_runtime(cfg["runtime"])
    train_ds = _SyntheticSepDataset(num_items=8, seq_len=8000)
    valid_ds = _SyntheticSepDataset(num_items=4, seq_len=8000)
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=False, collate_fn=collate_separation_batch)
    valid_loader = DataLoader(valid_ds, batch_size=2, shuffle=False, collate_fn=collate_separation_batch)

    run_dir = tmp_path / "run"
    model1 = build_model(cfg)
    crit1 = build_criterion(cfg)
    trainer1 = Trainer(
        cfg=cfg,
        model=model1,
        criterion=crit1,
        train_loader=train_loader,
        valid_loader=valid_loader,
        device=device,
        output_dir=run_dir,
    )
    hist1 = trainer1.fit(max_epochs=1, show_pbar=False)
    assert len(hist1) == 1
    assert hist1[0]["epoch"] == 1
    assert abs(hist1[0]["lr"] - 1.0e-3) < 1e-12
    assert (run_dir / "checkpoints" / "last.pth").exists()
    assert (run_dir / "checkpoints" / "best_valid.pth").exists()

    # Resume for epoch 2
    model2 = build_model(cfg)
    crit2 = build_criterion(cfg)
    trainer2 = Trainer(
        cfg=cfg,
        model=model2,
        criterion=crit2,
        train_loader=train_loader,
        valid_loader=valid_loader,
        device=device,
        output_dir=run_dir,
        resume_path=run_dir / "checkpoints" / "last.pth",
    )
    assert trainer2.start_epoch == 2
    hist2 = trainer2.fit(max_epochs=2, show_pbar=False)
    assert len(hist2) == 1
    assert hist2[0]["epoch"] == 2
    assert abs(hist2[0]["lr"] - 1.0e-3) < 1e-12  # Locked through epoch 50

    lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["epoch"] == 2

    # Test checkpoint averaging
    avg_out = run_dir / "checkpoints" / "avg_ep1_ep2.pth"
    avg_payload = average_checkpoints(
        [
            run_dir / "checkpoints" / "epoch_0001.pth",
            run_dir / "checkpoints" / "epoch_0002.pth",
        ],
        avg_out,
    )
    assert avg_out.exists()
    assert "model_state_dict" in avg_payload


def test_gradient_checkpointing_bn_and_grad_equivalence():
    """Verify gradient_checkpointing=True matches non-checkpointed loss, grads, and single BN stat update."""
    cfg_no_ckpt = yaml.safe_load(CLEAN_CFG.read_text(encoding="utf-8"))
    cfg_no_ckpt["runtime"]["gradient_checkpointing"] = False
    cfg_ckpt = yaml.safe_load(CLEAN_CFG.read_text(encoding="utf-8"))
    cfg_ckpt["runtime"]["gradient_checkpointing"] = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else None
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32 if device.type == "cuda" else None
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    try:
        seed_everything(123)
        m_ref = build_model(cfg_no_ckpt).to(device).train()
        m_ckpt = build_model(cfg_ckpt).to(device).train()
        m_ckpt.load_state_dict(m_ref.state_dict())

        # Disable dropout randomness so forward/backward comparison is deterministic
        for mod in list(m_ref.modules()) + list(m_ckpt.modules()):
            if isinstance(mod, torch.nn.Dropout):
                mod.p = 0.0

        crit = build_criterion(cfg_no_ckpt).to(device)
        torch.manual_seed(77)
        mix = torch.randn(2, 8000, device=device)
        targets = [torch.randn(2, 8000, device=device), torch.randn(2, 8000, device=device)]

        out_ref, aux_ref = m_ref(mix, return_aux=True)
        loss_ref, _, _, _ = crit(out_ref, aux_ref, targets, epoch=1)
        loss_ref.backward()

        out_ckpt, aux_ckpt = m_ckpt(mix, return_aux=True)
        loss_ckpt, _, _, _ = crit(out_ckpt, aux_ckpt, targets, epoch=1)
        loss_ckpt.backward()

        assert abs(loss_ref.item() - loss_ckpt.item()) < 1.0e-5

        max_grad_diff = 0.0
        for (name, p_ref), (_, p_ckpt) in zip(m_ref.named_parameters(), m_ckpt.named_parameters()):
            assert p_ref.grad is not None and p_ckpt.grad is not None, f"Missing grad for {name}"
            diff = (p_ref.grad - p_ckpt.grad).abs().max().item()
            if diff > max_grad_diff:
                max_grad_diff = diff
        print(f"\n[GradCkpt Equivalence] max_param_grad_diff = {max_grad_diff:.3e}")
        assert max_grad_diff < 1.0e-4

        for (name, mod_ref), (_, mod_ckpt) in zip(m_ref.named_modules(), m_ckpt.named_modules()):
            if isinstance(mod_ref, torch.nn.BatchNorm1d):
                assert mod_ref.num_batches_tracked.item() == 1
                assert mod_ckpt.num_batches_tracked.item() == 1, f"BN double update detected in {name}"
                assert (mod_ref.running_mean - mod_ckpt.running_mean).abs().max().item() < 1.0e-6
                assert (mod_ref.running_var - mod_ckpt.running_var).abs().max().item() < 1.0e-6
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
