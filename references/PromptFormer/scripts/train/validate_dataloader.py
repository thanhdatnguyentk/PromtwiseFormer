#!/usr/bin/env python3
from __future__ import annotations

import argparse

from promptformer.config import load_config
from promptformer.datasets import build_dataloaders


def main() -> None:
    parser = argparse.ArgumentParser(description="Load one training batch for a config.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    batch = next(iter(build_dataloaders(config)["train"]))
    _, mixture, sources, keys = batch
    print(
        "batch_ok",
        tuple(mixture.shape),
        len(sources),
        tuple(sources[0].shape),
        keys[:2],
        "num_workers",
        config["dataloader"]["num_workers"],
    )


if __name__ == "__main__":
    main()
