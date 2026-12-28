"""Paired causal rule generation with identical content, three observable instructions."""

import hashlib
import json
import random

import torch
from torch.utils.data import Dataset

PAD, BOS, SEP, EOS = 0, 1, 2, 3
RULES = ("copy", "reverse", "shift")
SYMBOL_START, SYMBOLS, VOCAB_SIZE = 7, 16, 23
DATA_SEED = 20261023
SPLITS = {
    "train": (2048, 8, 16),
    "validation": (256, 8, 16),
    "test": (512, 8, 16),
    "longer_test": (256, 20, 24),
}


def transform(content, rule):
    if rule == 0:
        return tuple(content)
    if rule == 1:
        return tuple(reversed(content))
    if rule == 2:
        return tuple(SYMBOL_START + (x - SYMBOL_START + 1) % SYMBOLS for x in content)
    raise ValueError("Unknown rule")


class RuleDataset(Dataset):
    def __init__(self, contents, length):
        self.contents, self.length = contents, length
        if any(2 * len(c) + 3 > length for c in contents):
            raise ValueError("Context is too short for prompt plus response")

    def __len__(self):
        return len(self.contents) * len(RULES)

    def example(self, index):
        content = self.contents[index // len(RULES)]
        rule = index % len(RULES)
        return (BOS, 4 + rule, *content, SEP), (*transform(content, rule), EOS)

    def __getitem__(self, index):
        prompt, response = self.example(index)
        sequence = (*prompt, *response)
        tokens = torch.zeros(self.length, dtype=torch.long)
        targets = torch.zeros_like(tokens)
        tokens[: len(sequence) - 1] = torch.tensor(sequence[:-1])
        # The separator predicts the first response token. Prompt/padding have no loss.
        targets[len(prompt) - 1 : len(sequence) - 1] = torch.tensor(response)
        return {"tokens": tokens, "targets": targets}


def build_datasets(length):
    rng, seen, datasets, hashes = random.Random(DATA_SEED), set(), {}, {}
    for name, (size, low, high) in SPLITS.items():
        contents = []
        while len(contents) < size:
            content = tuple(rng.randrange(SYMBOL_START, VOCAB_SIZE) for _ in range(rng.randint(low, high)))
            if content in seen:
                continue
            seen.add(content)
            contents.append(content)
        datasets[name] = RuleDataset(tuple(contents), length)
        hashes[name] = hashlib.sha256(json.dumps(contents, separators=(",", ":")).encode()).hexdigest()
    manifest = {
        "dataset": "rule_bridge",
        "seed": DATA_SEED,
        "vocab_size": VOCAB_SIZE,
        "length": length,
        "rules": list(RULES),
        "symbols": SYMBOLS,
        "splits": {
            name: {"contents": size, "examples": size * 3, "length_range": [lo, hi]}
            for name, (size, lo, hi) in SPLITS.items()
        },
        "content_sha256": hashes,
        "loss": "response including EOS only",
        "conditioning": "rule token in identical causal prompt for every architecture",
    }
    return datasets, manifest
