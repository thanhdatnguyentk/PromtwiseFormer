# Architecture

PromptFormer separates a mixture directly in the waveform domain.

```text
mixture waveform
      │
      ▼
Conv1D audio encoder ───────────────────┐
      │                                 │ encoded mixture
      ▼                                 │ for waveform decoding
feature projection                      │
      │                                 │
      ▼                                 │
four-stage temporal encoder             │
  ├─ efficient global attention         │
  │    └─ static DySample-1D             │
  ├─ convolutional local attention      │
  └─ gated convolutional feed-forward   │
      │                                 │
      ├─ shared speaker prompts on every skip
      ▼
prompt-conditioned bottleneck
      │
      ▼
four-stage decoder + speaker attention
      │
      ├─ auxiliary waveforms ─────────── multi-resolution STFT loss
      ▼
main separated waveforms ─────────────── permutation-invariant SI-SNR loss
```

## Speaker prompting

Each speaker owns 16 learned prompt tokens. Prompt-to-audio attention
summarizes the encoded mixture for each speaker. The summary generates
feature-wise scale and bias terms, followed by a lightweight
depthwise-convolution refinement block.

One `PromptSpeakerSplit` instance is shared across all four skip resolutions
and the bottleneck. This is the `all_shared` design selected by the final
experiments.

## Static DySample-1D

Every Efficient Global Attention block:

1. pools its input to the bottleneck temporal resolution;
2. applies multi-head attention with relative positional keys;
3. predicts one temporal offset per feature group;
4. resamples the pooled features to the input resolution with 1D
   `grid_sample`;
5. fuses the result through a learned gate.

The offset scope is a fixed scalar (`scope_factor: 0.25`). There is no dynamic
scope branch.

## Training objectives

The main decoder output uses permutation-invariant scale-invariant
signal-to-noise ratio loss.

Each intermediate decoder stage also produces separated waveforms. These
outputs use a permutation-invariant, scale-invariant spectral objective at
three STFT resolutions:

| Frame length | Frame shift | Weight |
| ---: | ---: | ---: |
| 256 | 64 | 0.25 |
| 512 | 128 | 0.50 |
| 1024 | 256 | 0.25 |

The auxiliary objective starts at weight 0.4 and decays according to
`training.auxiliary_loss` in `configs/base.yaml`.
