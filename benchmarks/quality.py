"""Balanced test-set FID and KID with a fixed 1,000-image DDPM sample."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dcn import cosine_schedule, sample_images

from .datasets import IMAGES, digest, verify
from .train import read_checkpoint, restore_model

WEIGHTS = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"


def balanced_indices(labels, count, seed, classes=10):
    if classes < 1 or count < classes or count % classes:
        raise ValueError("Sample count must be a positive multiple of class count")
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(labels == c) for c in range(classes)]
    if any(len(group) < count // classes for group in groups):
        raise ValueError("Not enough reference examples per class")
    return np.concatenate([rng.permutation(group)[: count // classes] for group in groups])


def frechet(real, fake):
    """Sample covariance FID, using singular values of the centered cross-Gram matrix."""
    if (
        real.ndim != 2
        or fake.ndim != 2
        or real.size(1) != fake.size(1)
        or min(len(real), len(fake)) < 2
        or not torch.isfinite(real).all()
        or not torch.isfinite(fake).all()
    ):
        raise ValueError("Expected two finite feature matrices of matching width")
    x, y = real.cpu().double(), fake.cpu().double()
    m, n = x.mean(0), y.mean(0)
    x = (x - m) / math.sqrt(len(x) - 1)
    y = (y - n) / math.sqrt(len(y) - 1)
    # Trace of the covariance geometric mean equals ||x @ y.T||_* even for
    # rank-deficient covariances. No diagonal regularization or complex sqrt.
    trace = torch.linalg.svdvals(x @ y.T).sum()
    fid = ((m - n).square().sum() + x.square().sum() + y.square().sum() - 2 * trace).item()
    if not math.isfinite(fid) or fid < -1e-7:
        raise ArithmeticError("Invalid Frechet distance")
    return max(fid, 0.0)


def rgb(batch):
    return batch.repeat(1, 3, 1, 1) if batch.shape[1] == 1 else batch


def reference_manifest(run, checkpoint, root):
    """Check the prepared split against either current or archived training records."""
    info = verify(root)
    expected = checkpoint.get("data_files")
    if expected is None:
        expected = json.loads((run / "dataset_manifest.json").read_text())["files"]
        # Older CIFAR runs also hashed the raw download. The current preparation
        # records the extracted batches, labels and split indices instead.
        if checkpoint["config"]["dataset"] == "cifar10":
            archive = "cifar-10-python.tar.gz"
            if archive not in info["files"]:
                expected.pop(archive, None)
    if not expected or expected != info["files"]:
        raise ValueError("Reference data differs from training data")
    info.setdefault("classes", 10)
    info.setdefault("channels", 3)
    return info


def reference(root, name, classes):
    if name == "cifar10":
        from torchvision.datasets import CIFAR10

        test = CIFAR10(root, train=False)
        images, labels = test.data.transpose(0, 3, 1, 2), test.targets
    else:
        images = np.load(root / "test.npy", mmap_mode="r")
        labels = np.load(root / "test_labels.npy")
    indices = balanced_indices(labels, 1000, 1729, classes)
    return torch.from_numpy(np.ascontiguousarray(images[indices]))


@torch.no_grad()
def main():
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.kid import KernelInceptionDistance
    from torchvision.utils import save_image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Training output directory with best.pt")
    parser.add_argument("--data", type=Path, help="Override the original data root")
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(8042)
    np.random.seed(8042)
    checkpoint = read_checkpoint(args.run)
    config = checkpoint["config"]
    name = config["dataset"]
    if name not in IMAGES:
        parser.error("Expected a DiT checkpoint")
    root = Path(args.data or config["data"]) / name
    info = reference_manifest(args.run, checkpoint, root)
    model = restore_model(checkpoint, info).to(args.device)

    weight = Path(torch.hub.get_dir()) / "checkpoints/weights-inception-2015-12-05-6726825d.pth"
    if weight.is_file() and digest(weight) != WEIGHTS:
        raise ValueError("Unexpected Inception weights")
    kid = KernelInceptionDistance(subsets=20, subset_size=100, normalize=False).to(args.device)
    if digest(weight) != WEIGHTS:
        raise ValueError("Unexpected Inception weights")
    classes = info["classes"]
    real = reference(root, name, classes)
    for batch in DataLoader(real, batch_size=20):
        kid.update(rgb(batch).to(args.device), real=True)
    beta, alpha_bar = cosine_schedule(config["diffusion_steps"], args.device)
    generator = torch.Generator(device=args.device).manual_seed(8042)
    images = []
    for start in range(0, 1000, 20):
        labels = torch.arange(start, start + 20, device=args.device) % classes
        samples = sample_images(model, labels, beta, alpha_bar, generator)
        pixels = ((samples + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)
        kid.update(rgb(pixels), real=False)
        images.append(pixels.cpu())
    mean, std = kid.compute()
    fake = torch.cat(images)
    save_image(fake[:100].float() / 255, args.run / "samples.png", nrow=10)
    net = FrechetInceptionDistance(feature=2048, normalize=False).inception.to(args.device).eval()

    def features(images):
        return torch.cat([net(rgb(x).to(args.device)).cpu() for x in images.split(50)])

    metrics = {
        "ffn_type": config["ffn_type"],
        "fid": frechet(features(real), features(fake)),
        "kid_mean": mean.item(),
        "kid_subset_std": std.item(),
        "samples": 1000,
        "best_step": checkpoint["step"],
    }
    result = json.dumps(metrics, indent=2, allow_nan=False)
    (args.run / "quality.json").write_text(result)
    print(result)


if __name__ == "__main__":
    main()
