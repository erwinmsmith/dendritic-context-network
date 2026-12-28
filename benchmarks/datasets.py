"""Dataset verification and loading. All splits are fixed before training."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

IMAGES = ("cifar10", "svhn", "cifar100", "fashion_mnist", "kmnist")
LANGUAGES = ("story_rules", "wikitext2", "shakespeare", "e2e", "cornell", "tinystories")
SPLITS = ("train", "validation", "test")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify(root):
    path = root / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run python -m benchmarks.prepare {root.name} --data {root.parent}"
        )
    manifest = json.loads(path.read_text())
    for filename, expected in manifest["files"].items():
        if digest(root / filename) != expected:
            raise ValueError(f"Prepared data changed: {root / filename}")
    return manifest


class StoryRules(Dataset):
    def __init__(self, path, length, base_vocab):
        self.chunks = np.load(path, mmap_mode="r")
        self.length, self.base_vocab = length, base_vocab
        # Each source chunk yields two prompts with the same visible context and equal-length, different targets.
        self.indices = [i for i, row in enumerate(self.chunks) if np.count_nonzero(row > 1) >= 8]
        if not self.indices:
            raise ValueError("No sufficiently long story chunks")

    def __len__(self):
        return len(self.indices) * 2

    def example(self, index):
        row = self.chunks[self.indices[index // 2]]
        content = row[row > 1][: self.length - 5].astype(np.int64).tolist()
        size = len(content) // 4
        left, missing = content[:size], content[size : 2 * size]
        right, continuation = content[2 * size : 3 * size], content[3 * size : 4 * size]
        rule = index % 2
        # The same visible text is paired with each instruction.
        prompt = [1, self.base_vocab + rule, *left, self.base_vocab + 3, *right, self.base_vocab + 2]
        response = continuation if rule == 0 else missing
        return prompt, [*response, 1]

    def __getitem__(self, index):
        prompt, response = self.example(index)
        sequence = prompt + response
        tokens = torch.zeros(self.length, dtype=torch.long)
        targets = torch.zeros_like(tokens)
        tokens[: len(sequence) - 1] = torch.tensor(sequence[:-1])
        targets[len(prompt) - 1 : len(sequence) - 1] = torch.tensor(response)
        return {"tokens": tokens, "targets": targets}


class ArrayDataset(Dataset):
    def __init__(self, root, split, manifest):
        self.data = np.load(Path(root) / f"{split}.npy", mmap_mode="r")
        self.manifest = manifest
        suffix = "labels" if manifest["task"] == "image" else "targets"
        self.targets = (
            np.load(Path(root) / f"{split}_{suffix}.npy", mmap_mode="r")
            if manifest["task"] == "image" or manifest.get("conditional")
            else None
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        if self.manifest["task"] == "image":
            return torch.from_numpy(self.data[index].copy()).float().div(127.5).sub(1), int(
                self.targets[index]
            )
        x = torch.tensor(self.data[index].astype(np.int64))
        return (
            {"tokens": x, "targets": torch.tensor(self.targets[index].astype(np.int64))}
            if self.targets is not None
            else x
        )


def load_splits(data, name):
    if name == "rule_bridge":
        from .rules import build_datasets

        splits, manifest = build_datasets(64)
        return [splits[s] for s in SPLITS], manifest
    if name not in (*IMAGES, *LANGUAGES):
        raise ValueError(f"Unknown dataset {name}")
    root = Path(data) / ("tinystories" if name == "story_rules" else name)
    manifest = verify(root)
    manifest["task"] = "image" if name in IMAGES else "language"
    if name == "story_rules":
        base_vocab = manifest["vocab_size"]
        datasets = [StoryRules(root / f"{s}.npy", manifest["length"], base_vocab) for s in SPLITS]
        manifest.update(dataset=name, base_vocab_size=base_vocab, vocab_size=base_vocab + 4)
    elif name == "cifar10":
        from torchvision import datasets as vision_datasets
        from torchvision import transforms

        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)]
        )
        source = vision_datasets.CIFAR10(root, train=True, transform=transform)
        datasets = [Subset(source, np.load(root / f"{s}_indices.npy")) for s in ("train", "validation")]
        datasets.append(vision_datasets.CIFAR10(root, train=False, transform=transform))
        manifest.update(channels=3, classes=10)
    else:
        datasets = [ArrayDataset(root, s, manifest) for s in SPLITS]
    return datasets, manifest


def build_loaders(data, name, batch_size, seed):
    datasets, manifest = load_splits(data, name)
    generator = torch.Generator().manual_seed(seed + 100)
    train = DataLoader(datasets[0], batch_size=batch_size, shuffle=True, generator=generator)
    validation, test = [DataLoader(d, batch_size=batch_size) for d in datasets[1:]]
    return train, validation, test, manifest
