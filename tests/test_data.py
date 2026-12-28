import json

import numpy as np
import pytest
import torch

from benchmarks.datasets import StoryRules, digest, load_splits, verify
from benchmarks.prepare import (
    conditional_arrays,
    fetch,
    image_arrays,
    make_chunks,
    split_indices,
    wiki_articles,
)
from benchmarks.quality import balanced_indices, frechet
from benchmarks.train import EarlyStopping


def test_story_pair_has_same_visible_text_and_response_only_loss(tmp_path):
    path = tmp_path / "train.npy"
    np.save(path, np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 0], [0] * 12], dtype=np.uint16))
    data = StoryRules(path, 16, 32)
    assert len(data) == 2
    for i, answer in enumerate(([8, 9, 1], [4, 5, 1])):
        prompt = [1, 32 + i, 2, 3, 35, 6, 7, 34]
        assert data.example(i) == (prompt, answer)
        x, y = data[i]["tokens"], data[i]["targets"]
        assert x[:8].tolist() == prompt
        assert y[:7].count_nonzero() == 0
        assert y[7:10].tolist() == answer
        assert y[10:].count_nonzero() == 0


def test_synthetic_rule_splits_do_not_overlap():
    data, info = load_splits(None, "rule_bridge")
    assert info["vocab_size"] == 23
    for i, split in enumerate(data):
        for other in data[:i]:
            assert set(split.contents).isdisjoint(other.contents)
        assert all(split[j]["targets"].count_nonzero() > 0 for j in range(3))


class Tokens:
    def __init__(self, ids):
        self.ids = ids


class Tokenizer:
    def encode(self, x):
        return Tokens(x)

    def encode_batch(self, xs):
        return [self.encode(x) for x in xs]

    def token_to_id(self, marker):
        assert marker == "<response>"
        return 3


def test_text_chunks_preserve_document_boundaries():
    chunks = make_chunks([[4, 5, 6, 7], [8]], Tokenizer(), 3)
    assert chunks.tolist() == [[1, 4, 5, 6], [6, 7, 1, 0], [1, 8, 1, 0]]
    articles = wiki_articles(["\n", "= First =\n", "x\n", "= Second =\n", "y\n"])
    assert len(articles) == 2 and "First" not in articles[1]


def test_conditional_task_keeps_recent_history_and_full_targets():
    records = [
        {"prompt": list(range(4, 144)), "response": [30, 31], "id": "a"},
        {"prompt": [5], "response": [4] * 256, "id": "b"},
    ]
    x, y, kept, dropped = conditional_arrays(records, Tokenizer(), 256, True)
    assert len(kept) == 1 and dropped == ["b"]
    assert x[0, :130].tolist() == [1, *range(16, 144), 3]
    assert not y[0, :129].any()
    assert y[0, 129:132].tolist() == [30, 31, 1]


def test_class_splits_and_zero_padding():
    labels = np.repeat([0, 1], [101, 118])
    train, val = split_indices(labels, "svhn")
    assert np.bincount(labels[val]).tolist() == [10, 11]
    assert not set(train).intersection(val) and len(train) + len(val) == len(labels)
    dataset = type("Gray", (), {"data": np.ones((1, 28, 28), dtype=np.uint8), "targets": [0]})()
    images, _ = image_arrays(dataset, "kmnist")
    assert images.shape == (1, 1, 32, 32)
    assert images[:, :, :2].sum() == 0 and images.sum() == 28 * 28


def test_hash_mismatch_rejected_before_loading(tmp_path):
    f = tmp_path / "input.txt"
    f.write_text("example")
    with pytest.raises(ValueError, match="SHA-256"):
        fetch("shakespeare", tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps({"files": {f.name: digest(f)}}))
    verify(tmp_path)
    f.write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        verify(tmp_path)


def test_plateau_patience_requires_floor_and_minimum_steps():
    stopper = EarlyStopping(patience=2, min_steps=5, min_delta=0.001)
    assert not stopper.update(1.0, 1)
    assert not stopper.update(1.0, 4)
    assert not stopper.update(1.0, 5, eligible=False)
    assert not stopper.update(1.0, 6)
    assert not stopper.update(0.98, 7)
    assert not stopper.update(0.98, 8)
    assert stopper.update(0.98, 9)


def test_quality_reference_balance_and_singular_covariance():
    labels = np.array([0, 0, 1, 1, 2, 2])
    indices = balanced_indices(labels, 3, 1729, 3)
    assert labels[indices].tolist() == [0, 1, 2]
    x = torch.randn(7, 20, dtype=torch.double)
    assert frechet(x, x) == pytest.approx(0, abs=1e-8)
    assert frechet(x, x + 1) == pytest.approx(20, abs=1e-8)
