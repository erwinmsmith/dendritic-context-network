"""NeuroGym supervised trials: context, go/anti, matching, and all 20 Yang19 tasks."""

import argparse
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dcn import DCNSequence, detach_state

from .common import parse_config, positive, prepare_run, record, seed_all
from .models import MODEL_NAMES, make_model, matched_hidden

YANG19 = [
    "go",
    "anti",
    "rtgo",
    "rtanti",
    "dlygo",
    "dlyanti",
    "dm1",
    "dm2",
    "ctxdm1",
    "ctxdm2",
    "multidm",
    "dlydm1",
    "dlydm2",
    "ctxdlydm1",
    "ctxdlydm2",
    "multidlydm",
    "dms",
    "dnms",
    "dmc",
    "dnmc",
]
SUITES = {
    "context": ["context"],
    "go-anti": ["go", "anti", "dlygo", "dlyanti"],
    "matching": ["dms", "dnms"],
    "yang19": YANG19,
}


@dataclass
class Trial:
    x: np.ndarray
    context: np.ndarray
    target: np.ndarray
    decision: np.ndarray
    task: int


class TrialSource:
    def __init__(self, suite, seed=0, dt=100, cue="full", delay_scale=1):
        from neurogym.envs.collections import yang19
        from neurogym.envs.native.contextdecisionmaking import ContextDecisionMaking

        self.names = SUITES[suite]
        self.rng = np.random.default_rng(seed)
        self.cue = cue
        self.envs = []
        for i, name in enumerate(self.names):
            env = (
                ContextDecisionMaking(dt=dt, use_expl_context=True)
                if name == "context"
                else getattr(yang19, name)(dt=dt)
            )
            env.seed(seed + 101 * i)
            if delay_scale != 1:
                members = env.envs if hasattr(env, "envs") else [env]
                for member in members:
                    for key, value in list(member.unwrapped.timing.items()):
                        if key.startswith("delay"):
                            if callable(value):
                                member.unwrapped.timing[key] = lambda value=value: value() * delay_scale
                            elif isinstance(value, (int, float)):
                                member.unwrapped.timing[key] = value * delay_scale
                            else:
                                raise ValueError(f"Unsupported delay timing {value}")
            self.envs.append(env)
        self.input_size = 5 if suite == "context" else 33
        self.context_size = 2 if suite == "context" else len(self.names)
        self.output_size = int(self.envs[0].action_space.n)

    def trial(self, task=None):
        task = int(self.rng.integers(len(self.envs))) if task is None else task
        env = self.envs[task]
        env.new_trial()
        base = env.unwrapped
        x, target = base.ob.copy(), base.gt.copy().astype(np.int64)
        context = np.zeros((len(x), self.context_size), np.float32)
        if self.names[task] == "context":
            # Extract the observable cue, never infer it from the target label.
            indices = [env.observation_space.name["context1"], env.observation_space.name["context2"]]
            context[:] = x[:, indices]
            x = np.delete(x, indices, axis=-1)
        else:
            context[:, task] = 1
        if self.cue == "initial":
            context[1:] = 0
        decision = np.zeros(len(x), dtype=bool)
        decision[base.start_ind["decision"] : base.end_ind["decision"]] = True
        if not decision.any():
            raise ValueError("No decision bins: reduce dt")
        return Trial(x, context, target, decision, task)

    def close(self):
        for env in self.envs:
            if hasattr(env, "envs"):
                for child in env.envs:
                    child.close()
            else:
                env.close()


def collate(trials, device="cpu"):
    time, batch = max(len(t.x) for t in trials), len(trials)
    x = np.zeros((time, batch, trials[0].x.shape[-1]), np.float32)
    c = np.zeros((time, batch, trials[0].context.shape[-1]), np.float32)
    y = np.zeros((time, batch), np.int64)
    valid, decision = np.zeros_like(y, dtype=bool), np.zeros_like(y, dtype=bool)
    for b, trial in enumerate(trials):
        n = len(trial.x)
        x[:n, b], c[:n, b], y[:n, b] = trial.x, trial.context, trial.target
        valid[:n, b], decision[:n, b] = True, trial.decision
    return tuple(torch.as_tensor(v, device=device) for v in (x, c, y, valid, decision))


def event_masks(time, batch, layers, period_s, period_d, device, offset=0):
    def build(periods):
        if len(periods) == 1:
            periods = periods * layers
        if len(periods) != layers or min(periods) < 1:
            raise ValueError("Specify one positive period or one per layer")
        return (
            (
                torch.arange(offset, offset + time, device=device)[:, None, None]
                % torch.tensor(periods, device=device)[None, None, :]
            )
            == 0
        ).expand(time, batch, layers)

    return build(period_s), build(period_d)


def forward(model, x, c, args, state=None, offset=0):
    if isinstance(model, DCNSequence):
        if all(p == 1 for p in args.soma_period + args.dendrite_period):
            return model(x, c, state)
        sm, dm = event_masks(
            *x.shape[:2], len(args.hidden), args.soma_period, args.dendrite_period, x.device, offset
        )
        return model(x, c, state, soma_mask=sm, dendrite_mask=dm)
    return model(x, c, state)


def loss_weights(valid, decision):
    # Give equal aggregate weight to decision and pre-decision bins, including no-go trials.
    groups = [valid & decision, valid & ~decision]
    weights = torch.zeros_like(valid, dtype=torch.float32)
    present = sum(bool(g.any()) for g in groups)
    for group in groups:
        if group.any():
            weights[group] = 1.0 / (present * group.sum())
    return weights


def score_choice(prediction, target):
    """First nonzero response commits a choice; no response is a no-go."""
    nonzero = prediction[prediction != 0]
    return (int(nonzero[0]) if len(nonzero) else 0) == target


@torch.no_grad()
def evaluate(model, source, args):
    model.eval()
    results = {}
    for task, name in enumerate(source.names):
        correct, choices, response_correct, response_bins = 0, 0, 0, 0
        pre_correct = pre_bins = 0
        for start in range(0, args.eval_trials, args.batch_size):
            trials = [source.trial(task) for _ in range(min(args.batch_size, args.eval_trials - start))]
            x, c, y, valid, decision = collate(trials, args.device)
            prediction = forward(model, x, c, args)[0].argmax(-1)
            response_correct += int(((prediction == y) & decision).sum())
            response_bins += int(decision.sum())
            pre = valid & ~decision
            pre_correct += int(((prediction == y) & pre).sum())
            pre_bins += int(pre.sum())
            # First nonzero response is the choice; no-go requires withholding throughout.
            for b, trial in enumerate(trials):
                decisions = prediction[:, b][decision[:, b]]
                target = int(trial.target[trial.decision][0])
                choice_ok = score_choice(decisions, target)
                fixation_ok = bool((prediction[:, b][valid[:, b] & ~decision[:, b]] == 0).all())
                choices += int(choice_ok)
                correct += int(choice_ok and fixation_ok)
        results[name] = {
            "choice_accuracy": choices / args.eval_trials,
            "strict_trial_accuracy": correct / args.eval_trials,
            "predecision_bin_accuracy": pre_correct / pre_bins if pre_bins else None,
            "decision_bin_accuracy": response_correct / response_bins,
        }
    return results


@torch.no_grad()
def initialize_soma_rates(model, center, halfspan):
    """Spread the existing trainable rates around the requested arithmetic mean."""
    for layer in model.layers:
        logits = layer.logit_lambda_s
        rates = (
            torch.linspace(
                center - halfspan,
                center + halfspan,
                logits.numel(),
                device=logits.device,
                dtype=logits.dtype,
            )
            if logits.numel() > 1
            else logits.new_tensor([center])
        )
        logits.copy_(torch.logit(rates))


class ValidationStop:
    """Save the highest scoring epoch, with a separate margin for patience resets."""

    def __init__(self, patience, delta):
        self.patience = patience
        self.delta = delta
        self.anchor = self.best = float("-inf")
        self.stale = self.best_step = 0
        self.weights = self.optimizer_state = None

    def observe(self, score, step, model, optimizer):
        if score > self.best:
            self.best, self.best_step = score, step
            self.weights = deepcopy(model.state_dict())
            self.optimizer_state = deepcopy(optimizer.state_dict())
        if score > self.anchor and score >= self.anchor + self.delta:
            self.anchor, self.stale = score, 0
        else:
            self.stale += 1
        return self.stale >= self.patience


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES, default="context")
    parser.add_argument("--model", choices=MODEL_NAMES, default="dcn")
    parser.add_argument("--parameter-budget", type=positive, default=None)
    parser.add_argument("--test-trials", type=positive, default=500)
    parser.add_argument("--stress-tests", action="store_true")
    parser.add_argument("--hidden", type=positive, nargs="+", default=[64, 64])
    parser.add_argument("--steps", type=positive, default=1000)
    parser.add_argument("--batch-size", type=positive, default=32)
    parser.add_argument("--eval-trials", type=positive, default=100)
    parser.add_argument("--eval-every", type=positive, default=100)
    parser.add_argument("--dt", type=positive, default=100)
    parser.add_argument("--lambda-s", type=float, default=0.5, help="Initial trainable soma mixing rate")
    parser.add_argument(
        "--lambda-d", type=float, default=0.2, help="Initial trainable dendrite mixing rate"
    )
    parser.add_argument("--cue", choices=["full", "initial"], default="full")
    parser.add_argument("--soma-period", type=positive, nargs="+", default=[1])
    parser.add_argument("--dendrite-period", type=positive, nargs="+", default=[1])
    parser.add_argument(
        "--tbptt", type=int, default=0, help="0 = full trials; otherwise truncate every N bins"
    )
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--soma-init-halfspan",
        type=float,
        default=0.0,
        help="Initialize soma rates linearly from lambda_s minus to plus halfspan",
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=0,
        help="Validation checks without sufficient improvement; zero disables",
    )
    parser.add_argument(
        "--early-stop-delta",
        type=float,
        default=0.002,
        help="Absolute validation choice accuracy needed to reset patience",
    )
    parser.add_argument("--validation-only", action="store_true", help="End after development validation")
    parser.add_argument("--refine-from", type=Path, help="Continue from a validation-selected checkpoint")
    args = parse_config(parser)
    if args.tbptt < 0 or args.lr <= 0 or not (0 < args.lambda_s < 1 and 0 < args.lambda_d < 1):
        parser.error("tbptt must be nonnegative, lr positive, and lambda values in (0,1)")
    if not 0 <= args.soma_init_halfspan < min(args.lambda_s, 1 - args.lambda_s):
        parser.error("Soma initialization endpoints must be strictly between zero and one")
    if args.soma_init_halfspan and args.model not in ("dcn", "no-interaction"):
        parser.error("Soma initialization requires a temporal DCN")
    if args.early_stop_patience < 0 or not 0 <= args.early_stop_delta < 1:
        parser.error("Invalid early stopping parameters")
    seed_all(args.seed)
    if args.refine_from and not args.early_stop_patience:
        parser.error("Refinement needs validation stopping to compare against the starting weights")
    training_seed = args.seed + (2_000_000 if args.refine_from else 0)
    source = TrialSource(args.suite, training_seed, args.dt, args.cue)
    if args.parameter_budget:
        args.hidden = matched_hidden(
            args.model,
            source.input_size,
            source.context_size,
            source.output_size,
            len(args.hidden),
            args.parameter_budget,
        )
        seed_all(args.seed)
    dimensions = (source.input_size, source.context_size, args.hidden, source.output_size)
    model = make_model(args.model, *dimensions, lambda_s=args.lambda_s, lambda_d=args.lambda_d)
    if args.soma_init_halfspan:
        initialize_soma_rates(model, args.lambda_s, args.soma_init_halfspan)
    model.to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    if args.refine_from:
        parent = torch.load(args.refine_from, map_location=args.device, weights_only=True)
        paired = ("model", "suite", "seed", "dt", "cue", "hidden", "soma_period", "dendrite_period")
        if any(parent["config"][key] != getattr(args, key) for key in paired):
            parser.error("Checkpoint architecture, seed or task mismatch")
        if parent["config"].get("refine_from"):
            parser.error("Refinement expects a first-stage checkpoint")
        model.load_state_dict(parent["model"])
        optimizer.load_state_dict(parent["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = args.lr
    output = prepare_run(args, args.suite)
    record(output, {"parameters": sum(p.numel() for p in model.parameters()), "task_names": source.names})
    stopping = (
        ValidationStop(args.early_stop_patience, args.early_stop_delta)
        if args.early_stop_patience
        else None
    )
    started = time.perf_counter()
    try:
        if args.refine_from:
            validation = TrialSource(args.suite, args.seed + 100_000, args.dt, args.cue)
            try:
                initial = evaluate(model, validation, args)
            finally:
                validation.close()
            stopping.observe(
                sum(v["choice_accuracy"] for v in initial.values()) / len(initial), 0, model, optimizer
            )
            record(
                output,
                {
                    "step": 0,
                    "evaluation": initial,
                    "training_seed": training_seed,
                    "elapsed_seconds": time.perf_counter() - started,
                },
            )
        for step in range(1, args.steps + 1):
            model.train()
            x, c, y, valid, decision = collate(
                [source.trial() for _ in range(args.batch_size)], args.device
            )
            weights = loss_weights(valid, decision)
            state, total = None, 0.0
            optimizer.zero_grad(set_to_none=True)
            chunk_size = args.tbptt or len(x)
            for start in range(0, len(x), chunk_size):
                sl = slice(start, start + chunk_size)
                logits, state = forward(model, x[sl], c[sl], args, state, start)
                losses = F.cross_entropy(logits.flatten(0, 1), y[sl].flatten(), reduction="none").reshape(
                    y[sl].shape
                )
                loss = (losses * weights[sl]).sum()
                loss.backward()
                total += float(loss.detach())
                state = (
                    detach_state(state) if isinstance(model, DCNSequence) else [s.detach() for s in state]
                )
            # Accumulate chunk gradients, then update once per batch.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step == 1 or step % args.eval_every == 0 or step == args.steps:
                test = TrialSource(args.suite, args.seed + 100_000, args.dt, args.cue)
                try:
                    scores = evaluate(model, test, args)
                finally:
                    test.close()
                record(
                    output,
                    {
                        "step": step,
                        "loss": total,
                        "evaluation": scores,
                        "elapsed_seconds": time.perf_counter() - started,
                    },
                )
                if stopping is not None:
                    score = sum(v["choice_accuracy"] for v in scores.values()) / len(scores)
                    if stopping.observe(score, step, model, optimizer):
                        break
        if stopping is not None:
            model.load_state_dict(stopping.weights)
            optimizer.load_state_dict(stopping.optimizer_state)
            record(
                output,
                {
                    "stop_step": step,
                    "best_step": stopping.best_step,
                    "best_validation_choice": stopping.best,
                    "stop_reason": "patience" if stopping.stale >= stopping.patience else "step_cap",
                },
            )
        if args.validation_only:
            return
        test = TrialSource(args.suite, args.seed + 900_000, args.dt, args.cue)
        validation_trials = args.eval_trials
        args.eval_trials = args.test_trials
        try:
            final_scores = evaluate(model, test, args)
        finally:
            test.close()
            args.eval_trials = validation_trials
        record(output, {"final_test": final_scores, "elapsed_seconds": time.perf_counter() - started})
        if args.stress_tests:
            args.eval_trials = args.test_trials
            for label, cue, scale in (("double_delay", args.cue, 2), ("brief_rule_cue", "initial", 1)):
                stress = TrialSource(args.suite, args.seed + 900_000, args.dt, cue, delay_scale=scale)
                try:
                    scores = evaluate(model, stress, args)
                    record(output, {"stress_test": label, "evaluation": scores})
                finally:
                    stress.close()
            args.eval_trials = validation_trials
        if isinstance(model, DCNSequence):
            record(
                output,
                {
                    "learned_lambda": [
                        {
                            "soma": layer.lambda_s.detach().cpu().tolist(),
                            "dendrite": layer.lambda_d.detach().cpu().tolist(),
                        }
                        for layer in model.layers
                    ]
                },
            )
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "dimensions": dimensions,
            },
            output / "checkpoint.pt",
        )
    finally:
        source.close()
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
