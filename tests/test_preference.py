from pathlib import Path

import pytest
import torch

from model.tokenizer import BPETokenizer
from training.preference import (
    PreferenceDataset,
    collate_preference,
    dpo_loss,
    sequence_logprobs,
)


def test_preference_dataset_and_collate(tmp_path: Path) -> None:
    tokenizer = BPETokenizer().train(
        ["What is a stack? A stack is last-in first-out. I do not know."],
        vocab_size=360,
        min_frequency=1,
    )
    path = tmp_path / "preference.jsonl"
    path.write_text(
        '{"instruction": "What is a stack?", '
        '"chosen": "A stack is a last-in, first-out data structure.", '
        '"rejected": "I do not know."}\n',
        encoding="utf-8",
    )
    dataset = PreferenceDataset(path, tokenizer, max_length=64)
    assert len(dataset) == 1

    chosen_x, chosen_y, rejected_x, rejected_y = dataset[0]
    assert chosen_x.shape == chosen_y.shape
    assert rejected_x.shape == rejected_y.shape
    assert (chosen_y == -100).any()
    assert (chosen_y != -100).any()
    assert (rejected_y != -100).any()

    batch = collate_preference([dataset[0], dataset[0]], tokenizer.pad_id)
    chosen_x_b, chosen_y_b, rejected_x_b, rejected_y_b = batch
    assert chosen_x_b.shape[0] == 2
    assert chosen_x_b.shape == chosen_y_b.shape == rejected_x_b.shape == rejected_y_b.shape
    assert chosen_x_b.shape[1] == max(chosen_x.size(0), rejected_x.size(0))


def test_sequence_logprobs_and_dpo_loss() -> None:
    class ConstantModel(torch.nn.Module):
        def forward(self, idx, targets=None, return_attn=False):
            batch, length = idx.shape
            logits = torch.zeros(batch, length, 4)
            logits[..., 3] = 2.0
            return logits, None

    model = ConstantModel()
    input_ids = torch.tensor([[0, 1, 2, 3]])
    labels = torch.tensor([[-100, -100, 3, 3]])
    logp, lengths = sequence_logprobs(model, input_ids, labels, length_normalize=True)
    assert int(lengths[0]) == 2
    assert logp.item() == pytest.approx(-0.340, abs=1e-3)

    loss, chosen_reward, rejected_reward, accuracy = dpo_loss(
        policy_chosen_logp=torch.tensor([-0.5]),
        policy_rejected_logp=torch.tensor([-1.5]),
        reference_chosen_logp=torch.tensor([0.0]),
        reference_rejected_logp=torch.tensor([0.0]),
        beta=1.0,
    )
    assert loss.item() < 0.7
    assert chosen_reward.item() == pytest.approx(-0.5)
    assert rejected_reward.item() == pytest.approx(-1.5)
    assert accuracy.item() == 1.0
