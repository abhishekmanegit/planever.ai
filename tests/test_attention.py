import torch

from model.attention import make_causal_mask
from model.config import ModelConfig
from model.gpt import GPT


def tiny_model() -> GPT:
    config = ModelConfig(
        vocab_size=128,
        block_size=16,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )
    model = GPT(config)
    model.eval()
    return model


def test_causal_mask_shape_and_values() -> None:
    mask = make_causal_mask(5)
    assert mask.shape == (1, 1, 5, 5)
    expected = torch.tril(torch.ones(5, 5, dtype=torch.bool))
    assert torch.equal(mask[0, 0], expected)
    assert not bool(mask[0, 0, 0, 1])
    assert bool(mask[0, 0, 1, 0])


def test_attention_output_shape_and_causality() -> None:
    torch.manual_seed(0)
    model = tiny_model()
    x = torch.randint(0, 128, (2, 10))

    with torch.no_grad():
        _, _, attentions = model(x, return_attn=True)

    for attention in attentions:
        assert attention.shape == (2, 2, 10, 10)
        upper = torch.triu(attention, diagonal=1)
        assert torch.allclose(upper, torch.zeros_like(upper))


def test_future_tokens_cannot_change_past_logits() -> None:
    """The core causal-masking guarantee, checked numerically."""
    torch.manual_seed(1)
    model = tiny_model()
    x = torch.randint(0, 128, (2, 10))
    x_future_changed = x.clone()
    x_future_changed[:, 7:] = (x_future_changed[:, 7:] + 11) % 128

    with torch.no_grad():
        logits_original, _ = model(x)
        logits_changed, _ = model(x_future_changed)

    # Positions 0..6 must be identical because they cannot attend to 7..9.
    assert torch.allclose(
        logits_original[:, :7], logits_changed[:, :7], atol=1e-6
    )
    # Sanity check: the changed future positions really do differ.
    assert not torch.allclose(logits_original[:, 7:], logits_changed[:, 7:])
