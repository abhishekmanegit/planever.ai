"""Print a parameter-count report for an AbhiAI configuration.

Run:
    python scripts/param_report.py
    python scripts/param_report.py --config configs/tiny_config.yaml
"""

from __future__ import annotations

import argparse
import sys
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.config import load_config
from model.gpt import GPT


def human(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def main() -> None:
    parser = argparse.ArgumentParser(description="AbhiAI parameter report")
    parser.add_argument("--config", default="configs/model_config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    model = GPT(config.model)

    groups: "OrderedDict[str, int]" = OrderedDict()
    for name, parameter in model.named_parameters():
        if name.startswith("transformer.wte"):
            key = "token embeddings"
        elif name.startswith("transformer.wpe"):
            key = "position embeddings"
        elif ".attn." in name:
            key = "attention"
        elif ".mlp." in name:
            key = "feed-forward (MLP)"
        elif "ln_" in name or name.startswith("transformer.ln_f"):
            key = "layer norm"
        elif name.startswith("lm_head"):
            key = "LM head"
        else:
            key = "other"
        groups[key] = groups.get(key, 0) + parameter.numel()

    print(f"Configuration: {args.config}")
    print(
        f"Architecture: {config.model.n_layer} layers, "
        f"{config.model.n_head} heads, d_model={config.model.n_embd}, "
        f"context={config.model.block_size}, vocab={config.model.vocab_size}"
    )
    print("-" * 58)
    for name, count in groups.items():
        print(f"{name:24s} {count:>12,}  ({human(count)})")
    print("-" * 58)
    print(f"{'total':24s} {model.num_parameters():>12,}  ({human(model.num_parameters())})")
    print(
        f"{'non-embedding':24s} "
        f"{model.num_parameters(non_embedding=True):>12,}  "
        f"({human(model.num_parameters(non_embedding=True))})"
    )
    if config.model.tie_weights:
        print("Note: token embedding and LM head share weights (counted once).")


if __name__ == "__main__":
    main()
