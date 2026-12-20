import torch

from model.config import ModelConfig
from model.gpt import GPT


def make_model() -> GPT:
    config = ModelConfig(
        vocab_size=100,
        block_size=12,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )
    return GPT(config)


def test_forward_shapes_and_loss() -> None:
    model = make_model()
    x = torch.randint(0, 100, (3, 12))
    y = torch.randint(0, 100, (3, 12))
    logits, loss = model(x, y)
    assert logits.shape == (3, 12, 100)
    assert loss is not None
    assert torch.isfinite(loss)
    assert loss.item() > 0


def test_ignore_index_is_respected() -> None:
    model = make_model()
    x = torch.randint(0, 100, (2, 8))
    y = torch.randint(0, 100, (2, 8))
    y[:, :4] = -100
    logits, loss = model(x, y)
    assert logits.shape == (2, 8, 100)
    assert torch.isfinite(loss)


def test_parameter_count_report() -> None:
    model = make_model()
    total = model.num_parameters()
    non_embedding = model.num_parameters(non_embedding=True)
    assert total > 0
    assert 0 < non_embedding < total


def test_gradients_flow() -> None:
    model = make_model()
    x = torch.randint(0, 100, (2, 8))
    y = torch.randint(0, 100, (2, 8))
    _, loss = model(x, y)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_checkpoint_save_and_reload(tmp_path) -> None:
    model = make_model()
    model.eval()
    path = tmp_path / "ckpt.pt"
    model.save_checkpoint(path, step=7)

    loaded = GPT.from_checkpoint(path)
    x = torch.randint(0, 100, (2, 12))
    with torch.no_grad():
        original_logits, _ = model(x)
        loaded_logits, _ = loaded(x)

    assert torch.allclose(original_logits, loaded_logits, atol=1e-6)
    assert loaded.num_parameters() == model.num_parameters()
    assert loaded.config.vocab_size == 100
