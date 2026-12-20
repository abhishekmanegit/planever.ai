"""Runtime paths kept outside the synced project directory.

Training binaries, tokenizer files and checkpoints can be large.  By default
they live in ``~/.abhiai`` (override with ``ABHIAI_HOME``), which avoids
OneDrive/Dropbox synchronization overhead.  Source data under ``data/raw``
stays in the repository because it is small and useful to version.
"""

from __future__ import annotations

import os
from pathlib import Path


def runtime_root() -> Path:
    return Path(os.environ.get("ABHIAI_HOME", "~/.abhiai")).expanduser()


def data_root() -> Path:
    return runtime_root() / "data"


def default_processed_dir() -> Path:
    return data_root() / "processed"


def default_checkpoint_dir() -> Path:
    return runtime_root() / "checkpoints"


def default_tokenizer_path() -> Path:
    return default_processed_dir() / "tokenizer.json"
