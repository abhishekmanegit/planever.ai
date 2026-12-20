"""Typed configuration objects for AbhiAI.

Every hyperparameter is defined here and loaded from
``configs/model_config.yaml``.  Using dataclasses (instead of raw dicts)
catches typos early and gives editors autocomplete.
"""

from __future__ import annotations

import dataclasses
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import yaml


DEFAULT_SPECIAL_TOKENS = [
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
]


@dataclass
class ModelConfig:
    """Architecture of the GPT model.

    Parameters are deliberately named like nanoGPT / GPT-2 so that the code
    maps cleanly onto the original papers.
    """

    vocab_size: int = 8192
    block_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    dropout: float = 0.1
    bias: bool = False
    tie_weights: bool = True
    mlp_ratio: float = 4.0
    norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )
        if self.n_layer <= 0 or self.n_head <= 0:
            raise ValueError("n_layer and n_head must be positive")

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class TokenizerConfig:
    vocab_size: int = 8192
    min_frequency: int = 2
    special_tokens: List[str] = field(
        default_factory=lambda: list(DEFAULT_SPECIAL_TOKENS)
    )


@dataclass
class DataConfig:
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    train_split: float = 0.9
    seed: int = 42
    min_paragraph_chars: int = 80
    max_paragraph_chars: int = 4000
    add_eos_between_documents: bool = True


@dataclass
class TrainingConfig:
    batch_size: int = 8
    grad_accum_steps: int = 4
    max_steps: int = 2000
    eval_interval: int = 100
    eval_steps: int = 20
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_steps: int = 100
    lr_schedule: str = "cosine"
    device: str = "auto"
    dtype: str = "float32"
    seed: int = 42
    checkpoint_dir: str = "training/checkpoints"
    log_interval: int = 10
    sample_interval: int = 250
    num_workers: int = 0
    resume: bool = False


@dataclass
class SFTConfig:
    train_file: str = "data/processed/sft_train.jsonl"
    val_file: str = "data/processed/sft_val.jsonl"
    batch_size: int = 4
    grad_accum_steps: int = 4
    max_steps: int = 800
    eval_interval: int = 50
    eval_steps: int = 10
    learning_rate: float = 1e-4
    min_lr: float = 1e-5
    weight_decay: float = 0.1
    warmup_steps: int = 50
    grad_clip: float = 1.0
    device: str = "auto"
    seed: int = 42
    checkpoint_dir: str = "training/checkpoints/sft"
    log_interval: int = 10
    resume: bool = False


@dataclass
class PreferenceConfig:
    """Direct preference optimisation over chosen/rejected answer pairs.

    DPO is deliberately lightweight here: the reference model is a frozen
    copy of the starting SFT checkpoint, and ``length_normalize`` averages
    token log-probabilities so longer answers do not win by length alone.
    """

    train_file: str = "data/processed/preference_train.jsonl"
    val_file: str = "data/processed/preference_val.jsonl"
    batch_size: int = 2
    grad_accum_steps: int = 4
    max_steps: int = 120
    eval_interval: int = 20
    eval_steps: int = 10
    learning_rate: float = 5e-6
    min_lr: float = 5e-7
    weight_decay: float = 0.01
    warmup_steps: int = 10
    grad_clip: float = 1.0
    beta: float = 0.5
    length_normalize: bool = True
    device: str = "auto"
    seed: int = 42
    checkpoint_dir: str = "training/checkpoints/dpo"
    log_interval: int = 10
    resume: bool = False


@dataclass
class GenerationConfig:
    max_new_tokens: int = 200
    temperature: float = 0.8
    top_k: int = 50
    top_p: float = 0.95
    repetition_penalty: float = 1.1


@dataclass
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    preference: PreferenceConfig = field(default_factory=PreferenceConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def _from_dict(cls: type, values: Dict[str, Any]) -> Any:
    """Build a dataclass from a dict, ignoring unknown keys."""
    if values is None:
        return cls()
    allowed = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in values.items() if k in allowed})


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand_env(value: Any) -> Any:
    """Expand ``${VAR}`` / ``${VAR:-default}`` and ``~`` in config values."""
    if isinstance(value, str):
        def replace(match: re.Match) -> str:
            name, default = match.group(1), match.group(2)
            return os.environ.get(name, default if default is not None else "")

        return os.path.expanduser(_ENV_PATTERN.sub(replace, value))
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    return value


def load_config(path: str | Path = "configs/model_config.yaml") -> AppConfig:
    """Load YAML into a fully typed :class:`AppConfig`."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        raw = _expand_env(yaml.safe_load(f) or {})

    return AppConfig(
        model=_from_dict(ModelConfig, raw.get("model")),
        tokenizer=_from_dict(TokenizerConfig, raw.get("tokenizer")),
        data=_from_dict(DataConfig, raw.get("data")),
        training=_from_dict(TrainingConfig, raw.get("training")),
        sft=_from_dict(SFTConfig, raw.get("sft")),
        preference=_from_dict(PreferenceConfig, raw.get("preference")),
        generation=_from_dict(GenerationConfig, raw.get("generation")),
    )


def model_config_from_dict(data: Dict[str, Any]) -> ModelConfig:
    """Accept either a ModelConfig dict or a full AppConfig dict."""
    if isinstance(data, dict) and "model" in data and isinstance(data["model"], dict):
        data = data["model"]
    allowed = {f.name for f in dataclasses.fields(ModelConfig)}
    return ModelConfig(**{k: v for k, v in data.items() if k in allowed})


def save_config(config: AppConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config.to_dict(), f, sort_keys=False)


def resolve_device(device: str = "auto") -> str:
    """Resolve ``auto`` to CUDA when available, otherwise CPU."""
    import torch

    if device in (None, "", "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is not available. Use device: cpu or auto."
        )
    return device
