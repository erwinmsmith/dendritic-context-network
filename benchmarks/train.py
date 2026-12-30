"""Train a DCN, SwiGLU or Spline KAN Transformer on a prepared dataset or the synthetic rule task."""

import argparse
import json
import math
from itertools import count as step_counter
from pathlib import Path, PosixPath

import torch
from torch.nn import functional as F

from dcn import TinyDiffusionTransformer, TinyLanguageModel, add_noise, cosine_schedule

from .common import positive, prepare_run, record, seed_all
from .datasets import IMAGES, LANGUAGES, build_loaders
from .neuron_baselines import SwiGLU
from .standard_kan import KANLayer, spline_ffn


def swiglu_ffn(width, hidden):
    return SwiGLU(width, hidden, output_size=width)


# Widths chosen to match the four-block, width-128 DCN parameter budget.
FFNS = {"dcn": (512, None), "swiglu": (523, swiglu_ffn), "spline-kan": (87, spline_ffn)}


class EarlyStopping:
    """Relative improvement against an anchor. Count patience only after the floor."""

    def __init__(self, patience, min_steps, min_delta):
        self.patience = patience
        self.min_steps = min_steps
        self.min_delta = min_delta
        self.anchor = float("inf")
        self.bad_checks = 0

    def update(self, loss, step, *, eligible=True):
        if not math.isfinite(loss):
            raise RuntimeError("Nonfinite validation loss")
        if loss < self.anchor * (1 - self.min_delta):
            self.anchor = loss
            self.bad_checks = 0
        elif step >= self.min_steps:
            self.bad_checks += 1
        if step < self.min_steps or not eligible:
            self.bad_checks = 0
        return bool(self.patience and self.bad_checks >= self.patience)


def loss_for_batch(model, batch, args, generator, alpha_bar):
    if args.task == "language":
        if isinstance(batch, dict):
            logits = model(batch["tokens"].to(args.device))
            targets = batch["targets"].to(args.device)
        else:
            tokens = batch.to(args.device)
            logits = model(tokens[:, :-1])
            targets = tokens[:, 1:]
        total = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(),
            targets.reshape(-1),
            ignore_index=0,
            reduction="sum",
        )
        count = targets.ne(0).sum()
    else:
        clean, labels = (v.to(args.device) for v in batch)
        times = torch.randint(len(alpha_bar), (len(clean),), device=args.device, generator=generator)
        noise = torch.randn(clean.shape, device=args.device, generator=generator)
        prediction = model(add_noise(clean, noise, times, alpha_bar), times, labels)
        total = F.mse_loss(prediction.float(), noise, reduction="sum")
        count = clean.numel()
    return total, count


@torch.no_grad()
def evaluate(model, loader, args, alpha_bar, *, limit, seed):
    model.eval()
    generator = torch.Generator(device=args.device).manual_seed(seed)
    total, count, batches = 0.0, 0, 0
    for batch in loader:
        if limit and batches >= limit:
            break
        value, n = loss_for_batch(model, batch, args, generator, alpha_bar)
        total += value.item()
        count += int(n)
        batches += 1
    result = {"loss": total / count, "scored_elements": count, "batches": batches}
    if args.task == "language":
        result["perplexity"] = math.exp(result["loss"])
    model.train()
    return result


def build_model(dataset, manifest, ffn_type="dcn"):
    """Build the paper configuration. Single-input controls have no DCN adapters."""
    if ffn_type not in FFNS:
        raise ValueError(f"Unknown Transformer FFN: {ffn_type}")
    hidden, factory = FFNS[ffn_type]
    if dataset in IMAGES:
        return TinyDiffusionTransformer(
            classes=manifest["classes"], channels=manifest["channels"], hidden=hidden, ffn_factory=factory
        )
    return TinyLanguageModel(
        manifest["vocab_size"],
        length=manifest["length"],
        hidden=hidden,
        embedding_dropout=0.2 if ffn_type == "dcn" else 0.0,
        ffn_factory=factory,
    )


def read_checkpoint(run):
    """Read a benchmark best.pt, including the original six-seed single-input runs."""
    # The experiment archive stored the data root as a PosixPath in config.
    with torch.serialization.safe_globals([PosixPath]):
        checkpoint = torch.load(Path(run) / "best.pt", map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    # Before --model was added, this trainer only produced DCN checkpoints.
    kind = config.setdefault("ffn_type", "dcn")
    if kind not in FFNS or config.get("ffn_hidden", FFNS[kind][0]) != FFNS[kind][0]:
        raise ValueError("Checkpoint does not match a supported benchmark FFN and width")
    if config["dataset"] == "standard" and config["task"] == "image":
        config["dataset"] = "cifar10"
    return checkpoint


def restore_model(checkpoint, manifest):
    config = checkpoint["config"]
    model = build_model(config["dataset"], manifest, config["ffn_type"])
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval()


def grid_update_due(step):
    return 0 < step <= 2000 and step % 200 == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=(*IMAGES, *LANGUAGES, "rule_bridge"))
    parser.add_argument("--model", "--ffn-type", dest="ffn_type", choices=FFNS, default="dcn")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", help="New directory for best.pt and metrics")
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=positive, default=16)
    parser.add_argument(
        "--steps", type=int, default=0, help="Optional step cap. Zero trains until early stopping"
    )
    parser.add_argument("--eval-batches", type=positive, help="Limit evaluation for smoke tests only")
    args = parser.parse_args()
    if args.steps < 0 or (args.eval_batches and not args.steps):
        parser.error("Use a nonnegative step cap. Limited evaluation requires --steps above zero")
    image = args.dataset in IMAGES
    args.task = "image" if image else "language"
    args.eval_every = 1000 if image else 500
    args.diffusion_steps = 100
    args.lr, args.min_lr, args.weight_decay = 0.0003, 0.000003, 0.01
    args.early_stop_min_steps = 20000 if image else 10000
    args.early_stop_patience, args.early_stop_min_delta = 12, 0.001
    seed_all(args.seed, threads=2)
    train, validation, test, manifest = build_loaders(args.data, args.dataset, args.batch_size, args.seed)
    model = build_model(args.dataset, manifest, args.ffn_type).to(args.device)
    args.ffn_hidden = FFNS[args.ffn_type][0]
    args.embedding_dropout = getattr(model, "embedding_dropout", 0.0)
    args.image_precondition = "patch" if image and model.prior is not None else "none"
    spline_layers = [m for m in model.modules() if isinstance(m, KANLayer)]
    path = prepare_run(args, f"{args.dataset}-{args.ffn_type}")
    print(f"Output directory: {path}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        threshold=args.early_stop_min_delta,
        threshold_mode="rel",
        min_lr=args.min_lr,
    )
    stopper = EarlyStopping(args.early_stop_patience, args.early_stop_min_steps, args.early_stop_min_delta)
    warmup = min(100, max(1, args.steps // 10)) if args.steps else 100
    alpha_bar = cosine_schedule(args.diffusion_steps, args.device)[1] if image else None
    generator = torch.Generator(device=args.device).manual_seed(args.seed + 200)
    best = float("inf")
    initial = evaluate(model, validation, args, alpha_bar, limit=args.eval_batches, seed=9001)
    record(
        path,
        {
            "stage": "validation",
            "step": 0,
            "parameters": sum(p.numel() for p in model.parameters()),
            **initial,
        },
    )
    iterator = iter(train)
    for step in step_counter(1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train)
            batch = next(iterator)
        optimizer.zero_grad(set_to_none=True)
        if step <= warmup:
            for group in optimizer.param_groups:
                group["lr"] = args.lr * step / warmup
        regrid = bool(spline_layers) and grid_update_due(step)
        if regrid:
            for layer in spline_layers:
                layer.capture = True
        total, n = loss_for_batch(model, batch, args, generator, alpha_bar)
        loss = total / n
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if regrid:
            for layer in spline_layers:
                layer.update_grid(optimizer)
            record(path, {"stage": "grid", "step": step, "source": "train"})
        lr = optimizer.param_groups[0]["lr"]
        if step == 1 or step % 100 == 0:
            record(path, {"stage": "train", "step": step, "loss": loss.item(), "lr": lr})
        if step % args.eval_every and step != args.steps:
            continue
        metrics = evaluate(model, validation, args, alpha_bar, limit=args.eval_batches, seed=9001)
        score = metrics["loss"]
        stop = stopper.update(score, step, eligible=lr <= args.min_lr * (1 + 1e-9))
        if step >= warmup:
            scheduler.step(score)
        record(path, {"stage": "validation", "step": step, "lr": lr, **metrics})
        if score < best:
            best = score
            torch.save(
                {
                    "model": model.state_dict(),
                    "step": step,
                    "config": vars(args),
                    "validation_loss": best,
                    "data_files": manifest.get("files", {}),
                },
                path / "best.pt",
            )
        if stop or step == args.steps:
            break
    checkpoint = torch.load(path / "best.pt", map_location=args.device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    metrics = evaluate(model, test, args, alpha_bar, limit=args.eval_batches, seed=9002)
    result = {
        "dataset": args.dataset,
        "ffn_type": args.ffn_type,
        "ffn_hidden": args.ffn_hidden,
        "step": step,
        "best_step": checkpoint["step"],
        "stop_reason": "validation_plateau" if stop else "step_cap",
        "stage": "smoke" if args.eval_batches else "test",
        "metric": "mse" if image else "cross_entropy",
        **metrics,
    }
    record(path, result)
    (path / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
