"""Pinned data sources, deterministic splits and train-only tokenizers."""

import argparse
import ast
import csv
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from .datasets import IMAGES, LANGUAGES, SPLITS, digest, verify

SOURCES = json.loads(Path(__file__).with_name("sources.json").read_text())
TINY_REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
TINY_SPLIT_SHA256 = {
    "train": "bb35efaa19574b8642b2f00624051df1dc2cdc506432495434dc3229540bde32",
    "validation": "371a0e4d0d3fd4eaa4b65081e530ec41fff0e51d9157b3b6e8d4c8543a02ef0c",
    "test": "24abde99b7bd72129d6ee90451959a1f0a604811a6a214cd215d8247b1073d67",
}


def hf_endpoint():
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def open_source(url):
    """Bound retries for transient network errors and honor numeric Retry-After."""
    for attempt in range(4):
        delay = 5 * 2**attempt
        try:
            return urllib.request.urlopen(url, timeout=120)
        except urllib.error.HTTPError as exc:
            exc.close()
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == 3:
                raise
            wait = exc.headers.get("Retry-After", "")
            if wait.isdecimal():
                delay = max(delay, int(wait))
        except (TimeoutError, urllib.error.URLError):
            if attempt == 3:
                raise
        time.sleep(delay)


def fetch(name, raw):
    """Reuse verified raw files. Never extract or parse a mismatched archive."""
    raw.mkdir(parents=True, exist_ok=True)
    for filename, source in SOURCES[name].items():
        target = raw / filename
        if not target.exists():
            url = source["url"].replace("https://huggingface.co", hf_endpoint())
            if name.startswith("cifar"):
                url = os.environ.get(name.upper() + "_URL", url)
            if name == "svhn" and os.environ.get("SVHN_BASE_URL"):
                url = os.environ["SVHN_BASE_URL"].rstrip("/") + "/" + filename
            temporary = raw / (filename + ".part")
            try:
                with open_source(url) as stream, temporary.open("wb") as out:
                    shutil.copyfileobj(stream, out)
                if digest(temporary) != source["sha256"]:
                    raise ValueError(f"Unexpected SHA-256 for {filename}")
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        elif digest(target) != source["sha256"]:
            raise ValueError(f"Unexpected SHA-256 for cached source {target}")


def split_indices(labels, name):
    rng = np.random.default_rng(1729)
    validation = []
    for c in sorted(set(labels.tolist())):
        ids = np.flatnonzero(labels == c)
        count = max(1, int(len(ids) * 0.1)) if name == "svhn" else 50 if name == "cifar100" else 500
        if len(ids) <= count:
            raise ValueError("Insufficient class examples")
        validation.extend(rng.permutation(ids)[:count])
    validation = np.sort(validation)
    return np.setdiff1d(np.arange(len(labels)), validation), validation


def image_arrays(dataset, name):
    pixels = np.asarray(dataset.data)
    labels = np.asarray(dataset.labels if name == "svhn" else dataset.targets, dtype=np.int64)
    if name in ("cifar10", "cifar100"):
        pixels = pixels.transpose(0, 3, 1, 2)
    elif name in ("fashion_mnist", "kmnist"):
        pixels = np.pad(pixels[:, None], ((0, 0), (0, 0), (2, 2), (2, 2)))
    if pixels.dtype != np.uint8 or pixels.shape[2:] != (32, 32):
        raise ValueError("Expected uint8 NCHW 32x32")
    return pixels, labels


def prepare_image(path, name):
    from torchvision.datasets import CIFAR10, CIFAR100, KMNIST, SVHN, FashionMNIST
    from torchvision.datasets.utils import extract_archive

    cls = {
        "cifar10": CIFAR10,
        "cifar100": CIFAR100,
        "svhn": SVHN,
        "fashion_mnist": FashionMNIST,
        "kmnist": KMNIST,
    }[name]
    raw = path / "raw"
    # CIFAR-10 retains the original torchvision samples and split indices.
    root = path if name == "cifar10" else raw
    if name.startswith("cifar"):
        extract_archive(str(raw / cls.filename), str(root))
    if name in ("fashion_mnist", "kmnist"):
        target = raw / cls.__name__ / "raw"
        target.mkdir(parents=True, exist_ok=True)
        for filename in SOURCES[name]:
            with gzip.open(raw / filename, "rb") as src, (target / Path(filename).stem).open("wb") as out:
                shutil.copyfileobj(src, out)
    datasets = [
        cls(root, split=s) if name == "svhn" else cls(root, train=s == "train") for s in ("train", "test")
    ]
    train, labels = image_arrays(datasets[0], name)
    test, test_labels = image_arrays(datasets[1], name)
    indices, validation = split_indices(labels, name)
    arrays = {
        "train": (train[indices], labels[indices]),
        "validation": (train[validation], labels[validation]),
        "test": (test, test_labels),
    }
    for split, (pixels, targets) in arrays.items():
        if name == "cifar10":
            continue
        np.save(path / f"{split}.npy", pixels)
        np.save(path / f"{split}_labels.npy", targets)
    np.save(path / "train_indices.npy", indices)
    np.save(path / "validation_indices.npy", validation)
    return {
        "task": "image",
        "channels": train.shape[1],
        "classes": len(set(labels.tolist())),
        "split_seed": 1729,
        "splits": {s: len(a[0]) for s, a in arrays.items()},
    }


def read_stories(raw, filename, count, seen):
    url = f"{hf_endpoint()}/datasets/roneneldan/TinyStories/resolve/{TINY_REVISION}/{filename}"
    cached = raw / filename
    result, lines = [], []
    stream = cached.open("rb") if cached.is_file() else open_source(url)
    with stream as response:
        for line in io.TextIOWrapper(response, encoding="utf-8"):
            if line.strip() != "<|endoftext|>":
                lines.append(line)
                continue
            story = "".join(lines).strip()
            lines = []
            key = hashlib.sha256(story.encode()).hexdigest()
            if not story or key in seen:
                continue
            seen.add(key)
            result.append(story)
            if len(result) == count:
                return result
    raise RuntimeError(f"Only found {len(result)} unique stories, requested {count}")


def make_chunks(stories, tokenizer, length):
    chunks = []
    for encoding in tokenizer.encode_batch(stories):
        ids = [1, *encoding.ids, 1]  # EOS also serves as a document start token.
        for start in range(0, len(ids) - 1, length):
            part = ids[start : start + length + 1]
            chunks.append(part + [0] * (length + 1 - len(part)))
    return np.asarray(chunks, dtype=np.uint16)


def wiki_articles(lines):
    articles, current = [], []
    for line in lines:
        if re.fullmatch(r"\s*= [^=\n]+ =\s*", line) and current:
            articles.append("".join(current))
            current = []
        current.append(line)
    if current:
        articles.append("".join(current))
    return [x for x in articles if x.strip()]


def text_records(path, name):
    raw = path / "raw"
    if name == "tinystories":
        seen = set()
        train = read_stories(raw, "TinyStories-train.txt", 20000, seen)
        heldout = read_stories(raw, "TinyStories-valid.txt", 2000, seen)
        stories = (train, heldout[:1000], heldout[1000:])
        records = {s: [{"text": x} for x in data] for s, data in zip(SPLITS, stories)}
        return records, {"revision": TINY_REVISION}
    if name == "wikitext2":
        import pyarrow.parquet as pq

        records = {}
        for split in SPLITS:
            lines = pq.read_table(raw / (split + ".parquet"))["text"].to_pylist()
            records[split] = [
                {"id": f"{split}:{i}", "text": text} for i, text in enumerate(wiki_articles(lines))
            ]
        return records, {"revision": "b08601e04326c79dfdd32d625aee71d232d685c3"}
    if name == "shakespeare":
        text = (raw / "input.txt").read_text(encoding="utf-8")
        a, b = int(len(text) * 0.8), int(len(text) * 0.9)
        records = {
            s: [{"id": s, "text": text[i:j]}] for s, i, j in zip(SPLITS, (0, a, b), (a, b, len(text)))
        }
        return records, {
            "revision": "6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e",
            "boundaries": [0, a, b, len(text)],
        }
    if name == "e2e":
        records = {}
        for split, filename in zip(
            SPLITS, ("train-fixed.no-ol.csv", "devel-fixed.no-ol.csv", "test-fixed.csv")
        ):
            with (raw / filename).open(newline="", encoding="utf-8") as stream:
                records[split] = [
                    {"id": f"{split}:{i}", "prompt": row["mr"], "response": row["ref"]}
                    for i, row in enumerate(csv.DictReader(stream))
                ]
        groups = [{r["prompt"] for r in records[s]} for s in SPLITS]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
            raise ValueError("E2E meaning representations overlap splits")
        return records, {"revision": "164acdf986146d76f18893b3de9488725deda4c2"}
    file = raw / "cornell.zip"
    with zipfile.ZipFile(file) as archive:

        def lines(suffix):
            key = next(
                n for n in archive.namelist() if n.endswith("/" + suffix) and not n.startswith("__MACOSX")
            )
            return archive.read(key).decode("iso-8859-1").splitlines()

        utterances = {
            v[0]: (v[1], v[2], v[4])
            for line in lines("movie_lines.txt")
            if len(v := line.split(" +++$+++ ", 4)) == 5
        }
        conversations = [line.split(" +++$+++ ") for line in lines("movie_conversations.txt")]
    movies = sorted({r[2] for r in conversations})
    movies = np.random.default_rng(1729).permutation(movies).tolist()
    a, b = int(len(movies) * 0.8), int(len(movies) * 0.9)
    movie_splits = dict(zip(SPLITS, (movies[:a], movies[a:b], movies[b:])))
    lookup = {m: s for s, group in movie_splits.items() for m in group}
    records = {s: [] for s in SPLITS}
    for ci, row in enumerate(conversations):
        ids = ast.literal_eval(row[3])
        history = []
        for turn, uid in enumerate(ids):
            speaker, movie, text = utterances[uid]
            if movie != row[2] or speaker not in row[:2]:
                raise ValueError("Invalid conversation linkage")
            role = "A" if speaker == row[0] else "B"
            if history and text.strip():
                records[lookup[movie]].append(
                    {
                        "id": f"{ci}:{turn}",
                        "movie": movie,
                        "prompt": "\n".join(history) + f"\n{role}:",
                        "response": text,
                    }
                )
            history.append(f"{role}: {text}")
    return records, {
        "split_policy": "movie-disjoint seeded 80/10/10",
        "split_seed": 1729,
        "movie_splits": movie_splits,
    }


def conditional_arrays(records, tokenizer, length, truncate_prompt):
    tokens, targets, kept, dropped = [], [], [], []
    for row in records:
        prompt = tokenizer.encode(row["prompt"]).ids
        response = tokenizer.encode(row["response"]).ids + [1]
        # BOS + prompt + response delimiter + response: length+1 tokens for shifting.
        if truncate_prompt:
            # Fixed inference-visible history budget, independent of gold response length.
            prompt = prompt[-min(128, length - 3) :]
        budget = length - len(response) - 1
        if budget < 1 or len(prompt) > budget:
            dropped.append(row["id"])
            continue
        prefix = [1, *prompt, tokenizer.token_to_id("<response>")]
        sequence = prefix + response
        x, y = np.zeros(length, dtype=np.uint16), np.zeros(length, dtype=np.uint16)
        x[: len(sequence) - 1] = sequence[:-1]
        y[len(prefix) - 1 : len(sequence) - 1] = response
        tokens.append(x)
        targets.append(y)
        kept.append(row)
    if not kept:
        raise ValueError("No conditional examples fit")
    return np.stack(tokens), np.stack(targets), kept, dropped


def prepare_language(path, name):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    records, info = text_records(path, name)
    conditional = name in ("e2e", "cornell")
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    special = ["<pad>", "<eos>", "<unk>"] + (["<response>"] if conditional else [])
    trainer = trainers.BpeTrainer(
        vocab_size=4096, special_tokens=special, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    text = [
        part
        for r in records["train"]
        for part in ([r["prompt"], r["response"]] if conditional else [r["text"]])
    ]
    tokenizer.train_from_iterator(text, trainer=trainer)
    tokenizer.save(str(path / "tokenizer.json"))
    length = 256
    if name == "e2e":
        # Coverage check only, never select hyperparameters from validation/test loss.
        maximum = max(
            len(tokenizer.encode(r["prompt"]).ids) + len(tokenizer.encode(r["response"]).ids) + 2
            for rs in records.values()
            for r in rs
        )
        if maximum > 512:
            raise ValueError(f"E2E needs {maximum} positions. Review protocol before training")
        length = 512 if maximum > 256 else 256
        info["max_required_length"] = maximum
    summary = {}
    for split, rows in records.items():
        if conditional:
            x, y, kept, dropped = conditional_arrays(rows, tokenizer, length, name == "cornell")
            if name == "e2e" and dropped:
                raise ValueError("E2E references must not be dropped")
            np.save(path / f"{split}.npy", x)
            np.save(path / f"{split}_targets.npy", y)
            summary[split] = {
                "examples": len(x),
                "target_tokens": int(np.count_nonzero(y)),
                "dropped_ids": dropped,
            }
        else:
            kept = rows
            x = make_chunks([r["text"] for r in rows], tokenizer, length)
            np.save(path / f"{split}.npy", x)
            summary[split] = {
                "documents": len(rows),
                "examples": len(x),
                "target_tokens": int(np.count_nonzero(x[:, 1:])),
            }
        (path / f"{split}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8", newline="\n"
        )
        if name == "tinystories" and digest(path / f"{split}.jsonl") != TINY_SPLIT_SHA256[split]:
            raise ValueError(f"TinyStories {split} source text changed")
    return {
        "task": "language",
        "conditional": conditional,
        "length": length,
        "vocab_size": tokenizer.get_vocab_size(),
        "special_tokens": {t: tokenizer.token_to_id(t) for t in special},
        "splits": summary,
        **info,
    }


def prepare(root, name):
    """Build once, then verify on reuse. StoryRules shares the TinyStories files."""
    if name == "story_rules":
        name = "tinystories"
    path = Path(root) / name
    path.mkdir(parents=True, exist_ok=True)
    if (path / "manifest.json").exists():
        return verify(path)
    if name != "tinystories":
        fetch(name, path / "raw")
    manifest = prepare_image(path, name) if name in IMAGES else prepare_language(path, name)
    files = {
        str(p.relative_to(path)): digest(p)
        for p in sorted(path.rglob("*"))
        if p.is_file() and "raw" not in p.relative_to(path).parts
    }
    manifest.update(dataset=name, sources=SOURCES.get(name, {}), files=files)
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=(*IMAGES, *LANGUAGES, "all"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    names = (*IMAGES, *LANGUAGES) if "all" in args.datasets else args.datasets
    for name in dict.fromkeys("tinystories" if n == "story_rules" else n for n in names):
        info = prepare(args.data, name)
        counts = {
            s: value.get("examples", value.get("chunks")) if isinstance(value, dict) else value
            for s, value in info.get("splits", {}).items()
        }
        print(name, counts or {s: info[s] for s in SPLITS}, flush=True)


if __name__ == "__main__":
    main()
