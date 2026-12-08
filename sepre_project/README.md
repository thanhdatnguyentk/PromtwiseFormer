# `sepre_project` — Clean-Room SepReformer-B (`A0`) for 1× RTX 5050 (8 GB VRAM)

Workspace độc lập tái lập chuẩn **SepReformer-B (`A0`)** (`23.6 - 23.8 dB SI-SNRi` trên WSJ0-2mix, không dùng Dynamic Mixing) và hỗ trợ chạy trực tiếp các bộ dữ liệu mở **MiniLibriMix** / **Libri2Mix** trên **1× RTX 5050 (8 GB VRAM)**.

## 1. Kiến trúc & Môi trường

- **GPU mục tiêu:** `1× NVIDIA GeForce RTX 5050 (8 GB VRAM, Blackwell sm_120)`
- **PyTorch:** `>= 2.7.0` bản CUDA 12.8 (`cu128`) trong `.venv/`
- **Quy tắc cứng:** Bảo toàn `batch_size = 2` (không dùng `DataParallel`, không hạ `batch_size = 1`), bật `runtime.gradient_checkpointing: true` (kèm `_bn1d_forward` chống cập nhật lặp `BatchNorm1d`), khóa LR ở `1.0e-3` trong 50 epoch đầu (`start_scheduling_epoch: 50`), single-resolution aux STFT-mag loss (`512 / 128`), chỉ dùng 1 `FixedConvSplit` (`14,147,840` inference params; `14,691,584` train+aux params).

## 2. Chạy Kiểm thử & Profiler (Gate 0.2)

```powershell
cd "c:\Users\MSI GAMING\NLP\sepre_project"
.\.venv\Scripts\python.exe -m pytest -v -s tests/
.\.venv\Scripts\python.exe -m src.utils.profiler --config configs\a0_sepreformer_b.yaml
```

## 3. Chuẩn bị Dữ liệu (Gate 0.1)

### A. Bộ dữ liệu mở `MiniLibriMix` hoặc `Libri2Mix`

```powershell
# 1) MiniLibriMix (~611 MB, tải tự động từ Zenodo)
.\.venv\Scripts\python.exe -m src.data.prepare_librimix `
  --dataset minilibrimix `
  --data-dir ..\data `
  --manifest-dir manifests\minilibrimix

# 2) Libri2Mix train-100 / dev / test (39,077 / 4,062 / 3,000 mẫu min_segment)
.\.venv\Scripts\python.exe -m src.data.prepare_librimix `
  --dataset libri2mix `
  --data-dir ..\data `
  --manifest-dir manifests\libri2mix `
  --verify-official-scp ..\references\SepReformer\data\scp_ss_8k_libri
```

### B. Bộ dữ liệu chuẩn `WSJ0-2mix` (`wav8k/min`)

Đặt dữ liệu `WSJ0-2mix` vào `..\data\wsj0_2mix_wav8k_min\` (gồm `tr/`, `cv/`, `tt/`), sau đó chạy:

```powershell
.\.venv\Scripts\python.exe -m src.data.segment_prep `
  --input-root ..\data\wsj0_2mix_wav8k_min `
  --output-root ..\data\wsj0_2mix_min_segment `
  --manifest-dir manifests\wsj0_2mix `
  --verify-official-scp ..\references\SepReformer\data\scp_ss_8k
```

## 4. Kiểm định Trọng số Gốc (Gate 0.3 — 0 GPU-giờ train)

```powershell
# Trên MiniLibriMix (hoặc đổi --config thành configs\a0_sepreformer_b.yaml cho WSJ0-2mix)
.\.venv\Scripts\python.exe evaluate.py `
  --config configs\a0_minilibrimix.yaml `
  --checkpoint ..\references\SepReformer\models\SepReformer_Base_WSJ0\log\scratch_weights\epoch.0180.pth `
  --official-format `
  --output-dir runs\gate03_minilibrimix_official_ep180
```

Kỳ vọng trên WSJ0-2mix: `~23.8 - 23.9 dB SI-SNRi` trên 3,000 câu `tt`.

## 5. Benchmark 1 Epoch & Huấn luyện Baseline A0 (Gate 0.4, 1A, 1B)

```powershell
# MiniLibriMix (thay configs\a0_minilibrimix.yaml bằng configs\a0_libri2mix.yaml hoặc configs\a0_sepreformer_b.yaml khi chạy chính thức)
.\.venv\Scripts\python.exe train.py --config configs\a0_minilibrimix.yaml --seed 42 --max-epochs 1 --output-dir runs\a0_minilibrimix_seed42
.\.venv\Scripts\python.exe train.py --config configs\a0_minilibrimix.yaml --max-epochs 2 --output-dir runs\a0_minilibrimix_seed42 --resume runs\a0_minilibrimix_seed42\checkpoints\last.pth

# Huấn luyện đầy đủ WSJ0-2mix (Seed 42 và Seed 123)
.\.venv\Scripts\python.exe train.py --config configs\a0_sepreformer_b.yaml --seed 42 --output-dir runs\a0_seed42
.\.venv\Scripts\python.exe train.py --config configs\a0_sepreformer_b.yaml --seed 123 --output-dir runs\a0_seed123
```

Trung bình 5 checkpoints cuối (`epoch_196`–`epoch_200`) bằng `src.utils.checkpoint.average_checkpoints` và đánh giá bằng `evaluate.py` (không dùng `--official-format`).
