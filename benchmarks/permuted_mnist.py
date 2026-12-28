"""Sequential Permuted MNIST, single shared head, explicit task ID, no replay."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

from .common import parse_config, positive, prepare_run, record, seed_all
from .models import MODEL_NAMES, ImagePresentation, matched_hidden


def permutations(tasks, seed, size=784):
    generator = torch.Generator().manual_seed(seed)
    return [torch.arange(size)] + [torch.randperm(size, generator=generator) for _ in range(tasks - 1)]


def continual_metrics(matrix):
    a = np.asarray(matrix, dtype=float)
    n = len(a)
    forgetting = np.mean([np.max(a[j : n - 1, j]) - a[-1, j] for j in range(n - 1)]) if n > 1 else 0.0
    bwt = np.mean([a[-1, j] - a[j, j] for j in range(n - 1)]) if n > 1 else 0.0
    return {
        "average_accuracy": float(a[-1].mean()),
        "forgetting": float(forgetting),
        "backward_transfer": float(bwt),
    }


@torch.no_grad()
def initialize_task_preferences(model, preferred_tasks, sharp=False):
    """Initialize existing gains for one-hot task IDs; all weights remain trainable."""
    if model.kind not in ("dcn", "active-dendrites"):
        raise ValueError("Task preferences require a DCN or Active Dendrites model")
    layers = model.encoder.layers if model.kind == "dcn" else model.encoder.blocks
    for layer in layers:
        projection = layer.dendrite if model.kind == "dcn" else layer.segments
        width = projection.out_features if model.kind == "dcn" else layer.drive.out_features
        tasks = projection.in_features
        if not 0 < preferred_tasks < tasks:
            raise ValueError("Preferred task count must be between zero and the total task count")
        scores = torch.rand(width, tasks, device=projection.weight.device)
        favored = scores.topk(preferred_tasks, dim=1).indices
        signs = torch.full_like(scores, -1).scatter_(1, favored, 1)
        floor = 0.01 if sharp else 0.1
        if model.kind == "dcn":
            # With constant context, d_K = (1 - (1 - lambda_d)^K) tanh(W_d c).
            # Set the final-presentation gain to floor or (2 - floor).
            strength = 3.0 if sharp else 1.5
            if sharp:
                layer.logit_lambda_d.fill_(math.log(0.95 / 0.05))
            layer.dendrite.weight.copy_(strength * signs)
            layer.dendrite.bias.zero_()
            accumulation = 1 - (1 - layer.lambda_d).pow(model.steps)
            layer.gamma.copy_((1 - floor) / (accumulation * math.tanh(strength)))
        else:
            # Give the control the same high-to-low gain ratio and task preferences.
            # One segment starts dominant; the other three keep their native weights.
            segments = layer.segments.weight.view(width, 4, tasks)
            segments[:, 0].copy_(math.log((2 - floor) / floor) * signs)


@torch.no_grad()
def accuracy(model, loader, permutation, task, tasks, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.flatten(1)[:, permutation].to(device), y.to(device)
        context = F.one_hot(torch.full_like(y, task), tasks).float()
        correct += int((model(x, context).argmax(-1) == y).sum())
        total += len(y)
    return correct / total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=positive, default=10)
    parser.add_argument("--epochs", type=positive, default=1)
    parser.add_argument("--hidden", type=positive, nargs="+", default=[256, 256])
    parser.add_argument("--model", choices=MODEL_NAMES, default="dcn")
    parser.add_argument("--parameter-budget", type=positive, default=None)
    parser.add_argument("--presentation-steps", type=positive, default=4)
    parser.add_argument("--batch-size", type=positive, default=128)
    parser.add_argument("--train-limit", type=int, default=0, help="0 = all official training images")
    parser.add_argument("--test-limit", type=int, default=0, help="0 = all official test images")
    parser.add_argument(
        "--preferred-tasks",
        type=positive,
        default=None,
        help="Initialize high gain for this many random task IDs per unit",
    )
    parser.add_argument(
        "--sharp-preferences",
        action="store_true",
        help="Use a 199:1 initial gain ratio and fast initial DCN dendrites",
    )
    parser.add_argument("--optimizer", choices=("adam", "sgd"), default="adam")
    parser.add_argument("--adam-eps", type=float, default=1e-8)
    parser.add_argument(
        "--context-lr-scale",
        type=float,
        default=1.0,
        help="Constant learning-rate multiplier for trainable context gains",
    )
    parser.add_argument(
        "--validation-images",
        type=positive,
        default=None,
        help="Evaluate on a fixed holdout of official training images",
    )
    parser.add_argument("--data", default="data")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default=None)
    args = parse_config(parser)
    if min(args.train_limit, args.test_limit) < 0 or args.lr <= 0:
        parser.error("limits must be nonnegative and lr positive")
    from torchvision.datasets import MNIST

    if not math.isfinite(args.adam_eps) or args.adam_eps <= 0 or not 0 < args.context_lr_scale <= 1:
        parser.error("Adam epsilon must be positive and context LR scale must be in (0, 1]")
    if args.context_lr_scale != 1 and args.model not in ("dcn", "active-dendrites"):
        parser.error("Context learning-rate groups require DCN or Active Dendrites")
    if args.sharp_preferences and args.preferred_tasks is None:
        parser.error("--sharp-preferences requires --preferred-tasks")

    seed_all(args.seed)
    train_raw = MNIST(args.data, train=True, download=True)
    train = TensorDataset(train_raw.data.flatten(1).float().div(255), train_raw.targets)
    if args.validation_images is None:
        test_raw = MNIST(args.data, train=False, download=True)
        test = TensorDataset(test_raw.data.flatten(1).float().div(255), test_raw.targets)
        split = "test"
    else:
        if args.validation_images >= len(train):
            parser.error("Validation holdout must leave training images")
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(271828)).tolist()
        test = Subset(train, order[: args.validation_images])
        train = Subset(train, order[args.validation_images :])
        split = "validation"
    generator = torch.Generator().manual_seed(args.seed)
    if args.train_limit:
        train = Subset(train, torch.randperm(len(train), generator=generator)[: args.train_limit].tolist())
    if args.test_limit:
        test = Subset(test, torch.randperm(len(test), generator=generator)[: args.test_limit].tolist())
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=generator)
    test_loader = DataLoader(test, batch_size=args.batch_size)
    if args.parameter_budget:
        args.hidden = matched_hidden(
            args.model, 784, args.tasks, 10, len(args.hidden), args.parameter_budget
        )
        seed_all(args.seed)
    model = ImagePresentation(args.model, args.tasks, args.hidden, args.presentation_steps)
    if args.preferred_tasks is not None:
        initialize_task_preferences(model, args.preferred_tasks, args.sharp_preferences)
    model.to(args.device)
    parameters = model.parameters()
    if args.context_lr_scale != 1:
        if args.model == "dcn":
            gains = [
                p
                for layer in model.encoder.layers
                for p in (
                    *layer.dendrite.parameters(),
                    layer.logit_lambda_d,
                    layer.alpha,
                    layer.beta,
                    layer.gamma,
                )
            ]
        else:
            gains = [p for layer in model.encoder.blocks for p in layer.segments.parameters()]
        gain_ids = {id(p) for p in gains}
        parameters = [
            {"params": [p for p in parameters if id(p) not in gain_ids]},
            {"params": gains, "lr": args.lr * args.context_lr_scale},
        ]
    if args.optimizer == "sgd":
        optimizer = torch.optim.SGD(parameters, lr=args.lr, momentum=0.9)
    else:
        optimizer = torch.optim.Adam(parameters, lr=args.lr, eps=args.adam_eps)
    perms = permutations(args.tasks, args.seed)
    path = prepare_run(args, "permuted-mnist")
    record(
        path,
        {
            "parameters": sum(p.numel() for p in model.parameters()),
            "train_images": len(train),
            f"{split}_images": len(test),
            "evaluation_split": split,
            "task_id_available_at_test": True,
        },
    )
    matrix = np.full((args.tasks, args.tasks), np.nan)
    started = time.perf_counter()
    for task in range(args.tasks):
        for epoch in range(args.epochs):
            model.train()
            total_loss = total = 0
            for x, y in train_loader:
                x, y = x.flatten(1)[:, perms[task]].to(args.device), y.to(args.device)
                context = F.one_hot(torch.full_like(y, task), args.tasks).float()
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(x, context), y)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * len(y)
                total += len(y)
            record(
                path,
                {
                    "task": task,
                    "epoch": epoch + 1,
                    "loss": total_loss / total,
                    "elapsed_seconds": time.perf_counter() - started,
                },
            )
        for previous in range(task + 1):
            matrix[task, previous] = accuracy(
                model, test_loader, perms[previous], previous, args.tasks, args.device
            )
        record(path, {"after_task": task, "seen_task_accuracies": matrix[task, : task + 1].tolist()})
    serial = [[None if np.isnan(v) else float(v) for v in row] for row in matrix]
    (path / "accuracy_matrix.json").write_text(json.dumps(serial, indent=2))
    record(
        path,
        {
            "evaluation_split": split,
            **continual_metrics(matrix),
            "elapsed_seconds": time.perf_counter() - started,
        },
    )
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "permutations": perms,
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        },
        path / "checkpoint.pt",
    )
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()
