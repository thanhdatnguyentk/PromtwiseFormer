# Scripts

Scripts are grouped by when they are used:

```text
data/ → train/ → evaluate/
```

## Data

`data/prepare_*_manifests.py` creates the nine SCP files required by a
dataset config. The two `create_wsj0_2mix*` scripts are optional dataset
generation utilities.

## Train

Run these commands in order:

```bash
python scripts/train/validate_dataloader.py --config CONFIG
python scripts/train/smoke_train_step.py --config CONFIG --device cuda:0
python -m promptformer train --config CONFIG
```

`train/launch_four_datasets_4gpu.sh` starts the four included dataset recipes
on four GPUs after validating all required files.

## Evaluate

Normal evaluation uses the main CLI:

```bash
python -m promptformer evaluate --config CONFIG --checkpoint CHECKPOINT
```

`evaluate/evaluate_checkpoints_wandb.py` is an optional utility for evaluating
a range of epoch checkpoints and logging the results to Weights & Biases.
