# Data preparation

PromptFormer uses fixed two-speaker mixtures described by SCP manifests.

## Required files

Each dataset manifest directory must contain:

```text
tr_mix.scp  tr_s1.scp  tr_s2.scp
cv_mix.scp  cv_s1.scp  cv_s2.scp
tt_mix.scp  tt_s1.scp  tt_s2.scp
```

Every line contains a unique sample key and an absolute waveform path:

```text
sample_0001 /absolute/path/to/sample_0001.wav
```

The mixture, speaker 1, and speaker 2 manifests must contain exactly the same
keys. Audio must be 8 kHz. Multi-channel files are averaged to mono.

## Manifest commands

### WSJ0-2mix

```bash
python scripts/data/prepare_wsj0_2mix_manifests.py \
  --data-root /path/to/wsj0_2mix \
  --output-dir data/scp_ss_8k_wsj0mix
```

### Libri2Mix

```bash
python scripts/data/prepare_libri2mix_manifests.py \
  --data-root /path/to/Libri2Mix/wav8k/min \
  --output-dir data/scp_ss_8k_libri
```

### WHAM!

```bash
python scripts/data/prepare_wham_manifests.py \
  --data-root /path/to/wham/wav8k/min \
  --output-dir data/scp_ss_8k_wham
```

### WHAMR!

```bash
python scripts/data/prepare_whamr_manifests.py \
  --data-root /path/to/whamr/wav8k/min \
  --output-dir data/scp_ss_8k_whamr
```

## Canonical WSJ0-2mix generation

`scripts/data/create_wsj0_2mix.py` reproduces the canonical 8 kHz,
minimum-length recipe using the official WHAM! generation functions and
metadata. It requires a licensed WSJ0 corpus and does not overwrite existing
targets.

`scripts/data/create_wsj0_2mix_from_wham.py` reconstructs clean mixtures from
an existing official WHAM! source tree.

## Validation

Always validate the selected recipe before starting a long run:

```bash
python scripts/train/validate_dataloader.py \
  --config configs/datasets/wsj0_2mix.yaml
```

The loader checks missing files, duplicate keys, key mismatches, sample rate,
and minimum signal length.
