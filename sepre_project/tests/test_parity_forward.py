"""Numerical forward-pass and parameter-count parity tests against official SepReformer_Base_WSJ0."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import torch
import yaml

from src.models.sepreformer import build_model
from src.utils.weight_mapper import load_official_checkpoint

NLP_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_ROOT = NLP_ROOT / "references" / "SepReformer"
OFFICIAL_MODEL_DIR = OFFICIAL_ROOT / "models" / "SepReformer_Base_WSJ0"
OFFICIAL_CKPT = OFFICIAL_MODEL_DIR / "log" / "scratch_weights" / "epoch.0180.pth"
CLEAN_CFG = Path(__file__).resolve().parents[1] / "configs" / "a0_sepreformer_b.yaml"


def _load_official_model():
    sys.path.insert(0, str(OFFICIAL_ROOT))
    sys.path.insert(0, str(OFFICIAL_MODEL_DIR))
    old_cwd = os.getcwd()
    try:
        os.chdir(str(OFFICIAL_MODEL_DIR))
        from models.SepReformer_Base_WSJ0.model import Model as OfficialModel

        off_cfg = yaml.safe_load((OFFICIAL_MODEL_DIR / "configs.yaml").read_text(encoding="utf-8"))["config"]
        model_ref = OfficialModel(**off_cfg["model"])
        ckpt = torch.load(str(OFFICIAL_CKPT), map_location="cpu", weights_only=False)
        raw_sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        stripped_sd = {k[len("module.") :] if k.startswith("module.") else k: v for k, v in raw_sd.items()}
        model_ref.load_state_dict(stripped_sd, strict=True)
        return model_ref
    finally:
        os.chdir(old_cwd)


def test_parameter_counts_exact():
    cfg = yaml.safe_load(CLEAN_CFG.read_text(encoding="utf-8"))
    model = build_model(cfg)
    assert model.count_parameters(include_aux=False) == 14_147_840
    assert model.count_parameters(include_aux=True) == 14_691_584


def test_forward_parity_with_official_epoch180():
    assert OFFICIAL_CKPT.exists(), f"Missing official checkpoint: {OFFICIAL_CKPT}"
    assert OFFICIAL_CKPT.stat().st_size > 10_000_000, "epoch.0180.pth looks like an unpulled Git LFS pointer"

    cfg = yaml.safe_load(CLEAN_CFG.read_text(encoding="utf-8"))
    model_clean = build_model(cfg)
    load_official_checkpoint(model_clean, OFFICIAL_CKPT, map_location="cpu")
    model_ref = _load_official_model()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else None
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32 if device.type == "cuda" else None
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    try:
        model_clean = model_clean.to(device).eval()
        model_ref = model_ref.to(device).eval()

        torch.manual_seed(2026)
        for shape in [(1, 8000), (2, 16000), (1, 12348)]:
            x = torch.randn(*shape, device=device)
            with torch.inference_mode():
                audio_ref, aux_ref = model_ref(x)
                audio_clean, aux_clean = model_clean(x, return_aux=True)
                audio_inf, aux_inf = model_clean(x, return_aux=False)

            assert aux_inf == []
            for spk in range(2):
                diff_main = (audio_clean[spk] - audio_ref[spk]).abs().max().item()
                diff_inf = (audio_inf[spk] - audio_clean[spk]).abs().max().item()
                print(f"[Parity shape={shape} spk={spk}] max_abs_diff={diff_main:.3e}")
                assert diff_main < 1.0e-5
                assert diff_inf < 1.0e-6

            for stg in range(4):
                for spk in range(2):
                    diff_aux = (aux_clean[stg][spk] - aux_ref[stg][spk]).abs().max().item()
                    assert diff_aux < 1.0e-5
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
