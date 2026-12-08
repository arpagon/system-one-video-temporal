#!/usr/bin/env python
"""Halo training entrypoint for System One Video Temporal Decision Models (Qwen4-35B-A3B).

Discovered automatically by Halo's CLI:
    halo launch temporal-decision examples/sft/qwen4/qwen4-35b-a3b-1gpu-temporal-s1.yaml
Or run directly:
    python scripts/training/temporal_decision.py examples/sft/qwen4/qwen4-35b-a3b-1gpu-temporal-s1.yaml
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Ensure repository root is importable when executed directly
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.configs.temporal_decision import TemporalDecisionTrainingConfig
from halo.log import configure_training_logging
from halo.trainers.temporal_decision import HaloTemporalDecisionTrainer


def main(argv: list[str] | None = None) -> dict:
    configure_training_logging()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        force=True,
    )
    cfg = TemporalDecisionTrainingConfig.from_yaml_and_cli(argv)
    trainer = HaloTemporalDecisionTrainer(cfg)
    return trainer.train()


if __name__ == "__main__":
    main()
