from pathlib import Path

import torch

from model.tokenizer import BPETokenizer
from training.dataset import PretrainDataset, SFTDataset, collate_sft
from training.prepare_data import prepare_data


def test_prepare_data_and_memmap(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.txt").write_text(
        "Arrays store elements in contiguous memory. "
        "Binary search needs a sorted array.\n\n"
        "A stack is last-in first-out. A queue is first-in first-out.\n",
        encoding="utf-8",
    )
    (raw / "b.txt").write_text(
        "Java supports encapsulation, inheritance, and polymorphism.\n\n"
        "SQL joins combine rows from related tables.\n",
        encoding="utf-8",
    )

    tokenizer = BPETokenizer().train(
        [p.read_text(encoding="utf-8") for p in raw.glob("*.txt")],
        vocab_size=360,
        min_frequency=1,
    )
    processed = tmp_path / "processed"
    metadata = prepare_data(
        raw_dir=raw,
        processed_dir=processed,
        tokenizer=tokenizer,
        train_split=0.5,
        min_chars=20,
        max_chars=1000,
    )
    assert metadata["total_tokens"] > 0
    assert (processed / "train.bin").exists()
    assert (processed / "val.bin").exists()

    dataset = PretrainDataset(processed / "train.bin", block_size=16)
    x, y = dataset[0]
    assert x.shape == (16,)
    assert y.shape == (16,)
    assert int(y[0]) == int(x[1])


def test_sft_dataset_masks_prompt(tmp_path: Path) -> None:
    tokenizer = BPETokenizer().train(
        ["What is a stack? A stack is last-in first-out."],
        vocab_size=340,
        min_frequency=1,
    )
    path = tmp_path / "sft.jsonl"
    path.write_text(
        '{"instruction": "What is a stack?", '
        '"response": "A stack is a last-in, first-out data structure."}\n',
        encoding="utf-8",
    )
    dataset = SFTDataset(path, tokenizer, max_length=64)
    x, y = dataset[0]
    full_ids, full_labels = tokenizer.format_sft_example(
        "What is a stack?",
        "A stack is a last-in, first-out data structure.",
        max_length=64,
    )
    assert x.shape == y.shape
    assert torch.equal(x, torch.tensor(full_ids[:-1], dtype=torch.long))
    assert torch.equal(y, torch.tensor(full_labels[1:], dtype=torch.long))
    assert (y == -100).any()
    assert (y != -100).any()

    x_batch, y_batch = collate_sft([dataset[0], dataset[0]], tokenizer.pad_id)
    assert x_batch.shape[0] == 2
    assert y_batch.shape == x_batch.shape
