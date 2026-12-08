# PromtwiseFormer

Workspace nghiên cứu, tái lập chuẩn **SepReformer-B (`A0`)** và triển khai cải tiến **PromptFormer** (`A1` + **Frame-wise Prompt-FiLM v2 `B1/B2/B3`** + **DySample1D**) trên **`WSJ0-2mix (8 kHz min_segment)`** cho hạ tầng **`2 × NVIDIA GeForce RTX 5090 (32 GB VRAM, Blackwell sm_120)`**.

**Mục tiêu nghiệm thu chính:**
- Tái lập Baseline `A0_sepreformer_b` đạt **`>= 23.60 dB` SI-SNRi** (`mean` qua `>= 2` seeds `42, 123` trên `3,000` câu `tt` của `WSJ0-2mix`, không dùng Dynamic Mixing).
- Phiên bản cải tiến **PromptFormer (`B1` / `B3`)** vượt `A0` ít nhất **`+0.10 dB` SI-SNRi** (kèm `paired t-test` theo từng utterance $p < 0.05$ trên `N = 3,000` câu `tt`), hướng tới mốc tuyệt đối **`>= 23.90 dB`**.

---

## 1. Bản đồ Cấu trúc Repository

```text
PromtwiseFormer/
├── README.md                                       # Tài liệu khởi tạo nhanh cho team dev trên 2× RTX 5090
├── .gitignore                                      # Chặn data/, .venv/, runs/, manifests/*.scp, checkpoints cục bộ
├── .gitattributes                                  # Quản lý trọng số lớn (epoch.0180.pth ~170 MB) qua Git LFS
├── docs/
│   ├── 01_roadmap_sepreformer_promptformer.md      # Lộ trình tổng thể & khảo sát related work (SepReformer, PromptFormer, SepTDA, SR-CorrNet...)
│   ├── 02_spec_sepreformer_b_a0_rtx5050.md         # Đặc tả Clean-Room Baseline A0 đã triển khai & kiểm thử parity
│   └── 03_spec_promptformer_2x_rtx5090.md          # ĐẶC TẢ CHÍNH CHO TEAM DEV: Fix 8 lỗi gốc, WSJ0-2mix min_segment, B1/B2/B3 & lịch 2× RTX 5090
├── references/                                     # CHỈ ĐỌC (Read-only Reference) — đã đi kèm sẵn trong repo
│   ├── SepReformer/                                # Code gốc SepReformer (6dd3d16), .scp chuẩn data/scp_ss_8k*, & epoch.0180.pth (Git LFS)
│   └── PromptFormer/                               # Code gốc PromptFormer (ffe4c81) để đối chiếu audit
└── sepre_project/                                  # Clean-room PyTorch codebase (đã pass 9/9 pytest parity < 1e-7 với epoch.0180.pth)
    ├── configs/                                    # YAML cấu hình chuẩn hóa (a0_sepreformer_b.yaml, a0_libri2mix.yaml, ...)
    ├── manifests/                                  # Chứa *.scp theo máy cục bộ (ignored bởi git)
    ├── src/
    │   ├── data/                                   # segment_prep.py (min_segment bit-for-bit MATLAB), dataset.py, prepare_librimix.py
    │   ├── models/                                 # encoder_decoder.py, blocks.py, splitters.py, upsamplers.py, sepreformer.py
    │   ├── losses/                                 # pit_sisnr.py (Clipped SI-SNR tau=30dB, STFT-Mag 512/128 clamp scale>=1e-2)
    │   ├── engine/                                 # trainer.py (LR lock 50 epochs, atomic checkpointing), evaluator.py
    │   └── utils/                                  # weight_mapper.py, profiler.py, checkpoint.py, seed.py
    ├── tests/                                      # 9 pytest kiểm tra parity forward/loss, min_segment & trainer
    ├── train.py
    ├── evaluate.py
    └── requirements.txt
```

---

## 2. Hướng dẫn Quickstart trên Máy chủ `2 × RTX 5090` (Ubuntu Linux)

### Bước 1: Clone repo (kèm sẵn `references/` và trọng số `epoch.0180.pth` qua Git LFS)

```bash
git lfs install
git clone https://github.com/thanhdatnguyentk/PromtwiseFormer.git
cd PromtwiseFormer

# Đảm bảo kéo đầy đủ file trọng số Git LFS epoch.0180.pth (~178 MB)
git lfs pull
mkdir -p data
```

> Kiểm tra file `references/SepReformer/models/SepReformer_Base_WSJ0/log/scratch_weights/epoch.0180.pth` có kích thước thật **~178 MB** (`178,067,890` bytes), không phải file pointer Git LFS vài trăm byte.

### Bước 2: Cài môi trường Python 3.11 + PyTorch `cu128` (Blackwell `sm_120`)

```bash
cd sepre_project
python3.11 -m venv .venv
source .venv/bin/activate

# BẮT BUỘC cài PyTorch >= 2.7.0 bản CUDA 12.8 cho RTX 5090 (KHÔNG dùng torch 2.1.2)
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### Bước 3: Chuẩn bị dữ liệu `WSJ0-2mix (8 kHz min)` $\rightarrow$ `min_segment` (`Gate 0.1`)

Đặt dữ liệu nguồn `WSJ0-2mix` (`tr: 20,000 / cv: 5,000 / tt: 3,000`, `8000 Hz`, `PCM_16`) tại `../data/wsj0_2mix_wav8k_min/{tr,cv,tt}/{mix,s1,s2}/`, sau đó chạy script phân đoạn khớp 100% MATLAB gốc:

```bash
python -m src.data.segment_prep \
  --input-root ../data/wsj0_2mix_wav8k_min \
  --output-root ../data/wsj0_2mix_min_segment \
  --manifest-dir manifests/wsj0_2mix \
  --fs 8000 \
  --verify-official-scp ../references/SepReformer/data/scp_ss_8k
```

Kỳ vọng kiểm định vượt qua: **`26,038` mẫu `tr` / `6,546` mẫu `cv` / `3,000` mẫu `tt`**, khớp 100% khóa với `.scp` chính thức.

### Bước 4: Chạy Kiểm thử Parity, Profiler & Zero-Shot Check (`Gate 0.2 - 0.3`)

```bash
# 1) Kiểm thử số học (< 1e-5 so với official epoch.0180.pth) và loss/dataset/trainer
python -m pytest -v -s tests/

# 2) Đo tham số & MACs (1s inference @ 8kHz)
python -m src.utils.profiler --config configs/a0_sepreformer_b.yaml

# 3) Test zero-shot epoch.0180.pth trên 3,000 câu tt (kỳ vọng ~23.8 dB SI-SNRi)
python evaluate.py \
  --config configs/a0_sepreformer_b.yaml \
  --checkpoint ../references/SepReformer/models/SepReformer_Base_WSJ0/log/scratch_weights/epoch.0180.pth \
  --official-format \
  --output-dir runs/gate0_wsj0_official_ep180
```

---

## 3. Quy tắc Vàng & Checklist Triển khai Tiếp theo cho Team Dev

Trước khi viết code hoặc chạy thí nghiệm mới, team dev cần đọc kỹ **[`docs/03_spec_promptformer_2x_rtx5090.md`](./docs/03_spec_promptformer_2x_rtx5090.md)**:

1. **CẤM `nn.DataParallel` hoặc `DDP` chia `batch_size = 2`:** Mọi thí nghiệm phải chạy **1 tiến trình độc lập mỗi GPU** (`CUDA_VISIBLE_DEVICES=0` và `CUDA_VISIBLE_DEVICES=1`) với vật lý `batch_size = 2` để bảo vệ thống kê `BatchNorm1d`.
2. **Tối ưu 32 GB VRAM RTX 5090:** Đổi `runtime.gradient_checkpointing: false` (vì peak VRAM khi tắt là `~11.64 GB < 32 GB`), bật đồng nhất `runtime.tf32: true` cho cả `A0` lẫn `PromptFormer`, và dùng `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` trên Linux.
3. **Checklist các hạng mục cần implement tiếp theo (`Mục 7` trong Spec 03):**
   - [ ] Bổ sung `DySample1DUpsampler` vào `src/models/upsamplers.py` (mỗi khối `EGA` ở `A1/B3` và mỗi tầng decoder ở `B3` sở hữu instance độc lập, không share trọng số giữa các scale).
   - [ ] Bổ sung `PromptSpeakerSplit_v1` (`A1`) và `FrameWisePromptFiLM_v2` / `StaticPromptFiLM_v2` (`B1`, `B2`, `B3`) vào `src/models/splitters.py`.
   - [ ] Mở rộng `src/losses/pit_sisnr.py` thêm `mr_stft_3res_fixed` và `scale_aware_per_stage` cho nhánh ablation `A2` (các model chính `A0/A1/B1/B2/B3` giữ nguyên `sepreformer_multistage 512/128`).
   - [ ] Tạo `scripts/run_2gpu_queue.py`, `scripts/statistical_report.py` (Paired t-test trên `per_utterance_metrics.csv`), cấu hình `configs/wsj0_*_5090.yaml` và bộ test `tests/test_promptformer_modules.py`.
