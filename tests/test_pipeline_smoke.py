"""Integration test: tiny tokenizer -> data -> training -> checkpoint."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.integration
def test_tiny_pipeline_end_to_end(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    runtime = tmp_path / "runtime"
    env = os.environ.copy()
    env["ABHIAI_HOME"] = str(runtime)
    env["PYTHONPATH"] = str(root)

    result = subprocess.run(
        [
            sys.executable,
            "scripts/tiny_smoke.py",
            "--steps",
            "6",
            "--raw-dir",
            str(tmp_path / "tiny_raw"),
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Smoke test complete" in result.stdout

    checkpoint = runtime / "checkpoints" / "tiny" / "ckpt_final.pt"
    assert checkpoint.exists()
    assert (runtime / "checkpoints" / "tiny" / "metrics.jsonl").exists()
    assert (runtime / "data" / "tiny_processed" / "train.bin").exists()
    assert (runtime / "data" / "tiny_processed" / "val.bin").exists()
