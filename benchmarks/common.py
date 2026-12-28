import argparse
import importlib.metadata
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def parse_config(parser):
    parser.add_argument("--config", type=Path)
    preliminary, _ = parser.parse_known_args()
    if preliminary.config:
        values = json.loads(preliminary.config.read_text())
        if not isinstance(values, dict):
            parser.error("Config must be a JSON object")
        valid = {action.dest for action in parser._actions}
        unknown = values.keys() - valid
        if unknown:
            parser.error(f"Unknown config keys: {sorted(unknown)}")
        parser.set_defaults(**values)
    args = parser.parse_args()
    # argparse does not validate numeric/list defaults supplied by JSON.
    for action in parser._actions:
        value = getattr(args, action.dest, None)
        if value is None:
            continue
        items = value if action.nargs in ("+", "*") else [value]
        if action.nargs == "+" and (not isinstance(value, list) or not value):
            parser.error(f"{action.dest} must be a nonempty list")
        converted = []
        for item in items:
            try:
                if action.type is not None:
                    item = action.type(item)
            except (TypeError, ValueError, argparse.ArgumentTypeError) as error:
                parser.error(f"Invalid {action.dest}: {error}")
            if action.choices is not None and item not in action.choices:
                parser.error(f"Invalid {action.dest}: {item}")
            converted.append(item)
        setattr(args, action.dest, converted if action.nargs in ("+", "*") else converted[0])
    return args


def seed_all(seed, threads=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)


def prepare_run(args, name):
    path = Path(args.out) if args.out else Path("runs") / f"{name}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    path.mkdir(parents=True, exist_ok=False)
    versions = {}
    for package in (
        "torch",
        "numpy",
        "torchvision",
        "neurogym",
        "gymnasium",
        "metaworld",
        "stable-baselines3",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    (path / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    (path / "versions.json").write_text(json.dumps(versions, indent=2))
    return path


def record(path, values):
    line = json.dumps(values, allow_nan=False)
    with (path / "metrics.jsonl").open("a") as stream:
        stream.write(line + "\n")
    print(line, flush=True)
