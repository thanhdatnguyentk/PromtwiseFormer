# PromptFormer

PromptFormer is a time-domain model for two-speaker speech separation. The
final architecture combines shared speaker prompts, multi-scale
global/local attention, static DySample-1D, and multi-resolution STFT
supervision.

The repository contains one focused implementation. Superseded Conformer
branches, alternative upsamplers, and experiment-only ablations are not
included.

## Start here

The expected workflow is:

```text
install → prepare manifests → validate data → smoke test → train → evaluate
```

### 1. Install

Python 3.10 or newer is required.

```bash
git clone <your-repository-url>
cd PromptFormer

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Verify the installation:

```bash
python -m promptformer --help
```

### 2. Prepare dataset manifests

PromptFormer reads fixed mixtures from SCP manifests. For example, prepare
Libri2Mix:

```bash
python scripts/data/prepare_libri2mix_manifests.py \
  --data-root /path/to/Libri2Mix/wav8k/min \
  --output-dir data/scp_ss_8k_libri
```

Manifest helpers for WSJ0-2mix, MiniLibriMix, WHAM!, and WHAMR! are in
[`scripts/data`](scripts/data). Input waveforms must be 8 kHz.

### 3. Validate before training

```bash
python scripts/train/validate_dataloader.py \
  --config configs/datasets/libri2mix.yaml
```

Then run one real forward/backward/optimizer step:

```bash
python scripts/train/smoke_train_step.py \
  --config configs/datasets/libri2mix.yaml \
  --device cuda:0
```

### 4. Train

```bash
python -m promptformer train \
  --config configs/datasets/libri2mix.yaml
```

Training automatically resumes from the latest `epoch.*.pth` file in the
configured checkpoint directory. To choose a checkpoint explicitly:

```bash
python -m promptformer train \
  --config configs/datasets/libri2mix.yaml \
  --resume outputs/promptformer_libri2mix/checkpoints/epoch.0150.pth
```

### 5. Evaluate

```bash
python -m promptformer evaluate \
  --config configs/datasets/libri2mix.yaml \
  --checkpoint outputs/promptformer_libri2mix/checkpoints/best.pth
```

Add `--save-wavs` to export separated waveforms. Evaluation writes
per-utterance SI-SNRi and SDRi CSV files into the experiment output
directory.

### 6. Separate one waveform

```bash
python -m promptformer infer \
  --config configs/datasets/wsj0_2mix.yaml \
  --checkpoint /path/to/best.pth \
  --sample examples/audio/wsj0_2mix_sample.wav \
  --output-dir separated
```

Pretrained checkpoints are not bundled with this repository.

## Available configurations

All dataset recipes inherit the final architecture and training settings
from [`configs/base.yaml`](configs/base.yaml).

| Dataset | Config | Default manifest directory |
| --- | --- | --- |
| WSJ0-2mix | `configs/datasets/wsj0_2mix.yaml` | `data/scp_ss_8k_wsj0mix` |
| Libri2Mix | `configs/datasets/libri2mix.yaml` | `data/scp_ss_8k_libri` |
| WHAM! | `configs/datasets/wham.yaml` | `data/scp_ss_8k_wham` |
| WHAMR! | `configs/datasets/whamr.yaml` | `data/scp_ss_8k_whamr` |

Relative paths are resolved from the selected dataset config.

## Main commands

```bash
# Show all commands
python -m promptformer --help

# Train
python -m promptformer train --config CONFIG

# Resume from a selected checkpoint
python -m promptformer train --config CONFIG --resume CHECKPOINT

# Evaluate
python -m promptformer evaluate --config CONFIG --checkpoint CHECKPOINT

# Infer
python -m promptformer infer \
  --config CONFIG \
  --checkpoint CHECKPOINT \
  --sample INPUT.wav \
  --output-dir OUTPUT_DIR
```

After `pip install -e .`, `promptformer` can be used instead of
`python -m promptformer`.

## Architecture highlights

- 16 learned prompt tokens per speaker.
- One shared `PromptSpeakerSplit` across every encoder skip and bottleneck.
- Four-stage temporal encoder/decoder separator.
- Efficient Global Attention with group-wise static DySample-1D.
- Convolutional local attention and gated convolutional feed-forward blocks.
- Speaker attention in every decoder stage.
- Permutation-invariant SI-SNR main loss.
- Auxiliary multi-resolution STFT loss at 256, 512, and 1024 samples with
  weights 0.25, 0.50, and 0.25.

The default model has **14,710,360 trainable parameters**. See
[`docs/architecture.md`](docs/architecture.md) for the model flow.

## Repository layout

```text
PromptFormer/
├── configs/
│   ├── base.yaml                     # final shared architecture/training setup
│   └── datasets/                     # one runnable config per dataset
├── docs/
│   ├── architecture.md               # model design and loss flow
│   └── data.md                       # manifests and dataset preparation
├── examples/
│   └── audio/                        # inference input example
├── promptformer/
│   ├── __main__.py                   # python -m promptformer
│   ├── cli.py                        # train/evaluate/infer interface
│   ├── config.py                     # YAML inheritance
│   ├── datasets.py                   # fixed-mixture SCP pipeline
│   ├── engine.py                     # training, evaluation, checkpoints
│   ├── losses.py                     # SI-SNR, MR-STFT, SI-SNRi, SDRi
│   ├── model.py                      # PromptFormer model assembly
│   ├── modules.py                    # prompts, attention, static DySample-1D
│   └── utils.py
├── scripts/
│   ├── data/                         # dataset and manifest preparation
│   ├── train/                        # validation, smoke tests, launchers
│   └── evaluate/                     # checkpoint sweep utilities
├── tests/
├── pyproject.toml
└── requirements.txt
```

Generated datasets, checkpoints, logs, metrics, and separated waveforms are
ignored by Git.

## Multi-GPU launcher

To launch the four dataset recipes on four physical GPUs:

```bash
PYTHON_BIN=/path/to/python \
  bash scripts/train/launch_four_datasets_4gpu.sh
```

The launcher validates configs and manifests and refuses to overwrite
existing outputs, logs, or PID files.

## Optional logging and development tools

Install TensorBoard and Weights & Biases support:

```bash
python -m pip install -e ".[logging]"
```

Install test and lint tools:

```bash
python -m pip install -e ".[dev]"
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
```

## License

Licensed under the Apache License 2.0. See [`LICENSE`](LICENSE).
