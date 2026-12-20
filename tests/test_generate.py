from types import SimpleNamespace

import torch

from model.attention import make_causal_mask
from model.config import ModelConfig
from model.generate import filter_top_k, filter_top_p, generate
from model.gpt import GPT


class DummyModel:
    """A deterministic model used to test the sampling loop itself."""

    def __init__(self, vocab_size: int = 20, block_size: int = 8, eos: int | None = None):
        self.config = SimpleNamespace(block_size=block_size)
        self.vocab_size = vocab_size
        self.eos = eos

    def eval(self):
        return self

    def __call__(self, idx):
        logits = torch.zeros(idx.size(0), idx.size(1), self.vocab_size)
        if self.eos is None:
            logits[..., 1] = 100.0
        else:
            logits[..., self.eos] = 100.0
        return logits, None


def test_top_k_limits_finite_logits() -> None:
    logits = torch.randn(2, 10)
    filtered = filter_top_k(logits, 3)
    finite_per_row = torch.isfinite(filtered).sum(dim=-1)
    assert torch.equal(finite_per_row, torch.tensor([3, 3]))


def test_top_p_keeps_at_least_one_token() -> None:
    logits = torch.randn(2, 10)
    filtered = filter_top_p(logits, 0.5)
    finite_per_row = torch.isfinite(filtered).sum(dim=-1)
    assert bool((finite_per_row >= 1).all())


def test_generation_length() -> None:
    model = DummyModel(vocab_size=20, block_size=8)
    prompt = torch.tensor([[2, 3, 4]])
    out = generate(model, prompt, max_new_tokens=5, temperature=0.0)
    assert out.shape == (1, 8)
    assert torch.equal(out[:, :3], prompt)


def test_eos_stops_generation() -> None:
    model = DummyModel(vocab_size=20, block_size=8, eos=5)
    prompt = torch.tensor([[2, 3, 4]])
    out = generate(model, prompt, max_new_tokens=10, temperature=0.0, eos_token_id=5)
    assert out.shape == (1, 4)
    assert int(out[0, -1]) == 5


def test_temperature_zero_is_greedy() -> None:
    model = DummyModel(vocab_size=20, block_size=8)
    prompt = torch.tensor([[1]])
    out = generate(model, prompt, max_new_tokens=4, temperature=0.0)
    assert torch.equal(out[0, 1:], torch.ones(4, dtype=torch.long))


def test_cached_mask_allows_full_history_for_next_token() -> None:
    mask = make_causal_mask(1, None, key_len=4, cache_len=3)
    assert mask.shape == (1, 1, 1, 4)
    assert bool(mask.all())


def test_kv_cache_matches_full_generation() -> None:
    config = ModelConfig(
        vocab_size=32,
        block_size=16,
        n_layer=2,
        n_head=2,
        n_embd=16,
        dropout=0.0,
        bias=True,
        tie_weights=False,
        mlp_ratio=2.0,
    )
    torch.manual_seed(7)
    model = GPT(config)
    model.eval()
    prompt = torch.tensor([[1, 2, 3, 4, 5]])

    with torch.no_grad():
        full = generate(
            model,
            prompt,
            max_new_tokens=6,
            temperature=0.0,
            repetition_penalty=1.2,
            use_cache=False,
        )
        cached = generate(
            model,
            prompt,
            max_new_tokens=6,
            temperature=0.0,
            repetition_penalty=1.2,
            use_cache=True,
        )

    assert torch.equal(full, cached)

