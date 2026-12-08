# Configurations

Do not train directly from `base.yaml`. Select one runnable dataset recipe
from `datasets/`:

```bash
python -m promptformer train --config configs/datasets/wsj0_2mix.yaml
python -m promptformer train --config configs/datasets/libri2mix.yaml
python -m promptformer train --config configs/datasets/wham.yaml
python -m promptformer train --config configs/datasets/whamr.yaml
```

`base.yaml` owns the final PromptFormer architecture, losses, optimizer, and
training schedule. Each dataset file inherits it with `extends: ../base.yaml`
and only defines its experiment name, output directory, and SCP manifest
directory.

To create a custom recipe, copy the closest file in `datasets/` and override
only the values that need to change.
