# Seeding, model/data paths, and shared hyperparameters.

import os
import random
from dataclasses import dataclass, field
import numpy as np
import torch


def seed_everything(seed: int = 42) -> None:
    """Set seeds across Python, NumPy, and PyTorch for deterministic runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


@dataclass
class ExperimentConfig:
    model_name: str = "FacebookAI/xlm-roberta-base"
    seed: int = 42
    output_dir: str = "./checkpoints_xlmr_ud"

    # Point these to your local UD_English-EWT and UD_Russian-GSD .conllu files
    en_train_path: str = r"../data/UD_English-EWT/en_ewt-ud-train.conllu"
    en_dev_path: str = r"../data/UD_English-EWT/en_ewt-ud-dev.conllu"
    en_test_path: str = r"../data/UD_English-EWT/en_ewt-ud-test.conllu"

    ru_train_path: str = r"../data/UD_Russian-GSD/ru_gsd-ud-train.conllu"
    ru_dev_path: str = r"../data/UD_Russian-GSD/ru_gsd-ud-dev.conllu"
    ru_test_path: str = r"../data/UD_Russian-GSD/ru_gsd-ud-test.conllu"

    # Training hyperparameters
    batch_size: int = 16
    max_seq_len: int = 128
    lr_backbone: float = 3e-5
    lr_parser_head: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # Matched step budgets:
    # W_EN trains until dev LAS plateaus (up to en_max_steps).
    # Both EN -> RU and 0 -> RU run for the exact same `ru_adapt_steps`.
    en_max_steps: int = 3000
    ru_adapt_steps: int = 1500
    eval_every_steps: int = 250

    # Candidate head selection threshold (z-score of relative delta)
    candidate_z_threshold: float = 1.0

    # Linear probe settings
    probe_epochs: int = 15
    probe_lr: float = 1e-2
    probe_weight_decay: float = 1e-4

    # Core labels of interest
    target_labels: list[str] = field(default_factory=lambda: ["nsubj", "obj"])
    device: str = field(
        default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu"
    )
