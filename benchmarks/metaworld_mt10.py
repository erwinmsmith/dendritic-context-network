"""Official Meta-World v3 MT10 with a static DCN feature extractor and SB3 PPO."""

import argparse
import itertools

import gymnasium as gym
import metaworld
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv

from dcn import DCNLayer

from .common import parse_config, positive, prepare_run, record, seed_all


class TaskObservation(gym.ObservationWrapper):
    def __init__(self, env, task_id):
        super().__init__(env)
        self.context = np.eye(10, dtype=np.float32)[task_id]
        self.observation_space = gym.spaces.Box(
            np.concatenate([env.observation_space.low, np.zeros(10)]).astype(np.float32),
            np.concatenate([env.observation_space.high, np.ones(10)]).astype(np.float32),
            dtype=np.float32,
        )

    def observation(self, observation):
        return np.concatenate([observation, self.context]).astype(np.float32)


def make_env(benchmark, name, task_id, seed):
    from metaworld.wrappers import RandomTaskSelectWrapper

    env = benchmark.train_classes[name]()
    env.seed(seed)
    tasks = [task for task in benchmark.train_tasks if task.env_name == name]
    env = RandomTaskSelectWrapper(env, tasks)
    env = gym.wrappers.TimeLimit(env, max_episode_steps=500)
    env = TaskObservation(env, task_id)
    env.action_space.seed(seed)
    return Monitor(env)


class DCNExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, hidden_sizes=(64, 64), interaction=True):
        super().__init__(observation_space, features_dim=hidden_sizes[-1])
        dimensions = [observation_space.shape[0] - 10, *hidden_sizes]
        self.layers = torch.nn.ModuleList(
            [DCNLayer(a, 10, b, interaction) for a, b in itertools.pairwise(dimensions)]
        )

    def forward(self, observations):
        h, context = observations[..., :-10], observations[..., -10:]
        for layer in self.layers:
            h = layer(h, context)
        return h


def evaluate(model, benchmark, seed, episodes):
    scores = {}
    for task, name in enumerate(benchmark.train_classes):
        env = make_env(benchmark, name, task, seed + task)
        successes, returns = [], []
        try:
            for episode in range(episodes):
                observation, _ = env.reset(seed=seed + task * 1000 + episode)
                done, success, total = False, False, 0.0
                while not done:
                    action, _ = model.predict(observation, deterministic=True)
                    observation, reward, terminated, truncated, info = env.step(action)
                    success |= bool(info.get("success", False))
                    total += float(reward)
                    done = terminated or truncated
                successes.append(success)
                returns.append(total)
            scores[name] = {
                "success_rate": float(np.mean(successes)),
                "mean_return": float(np.mean(returns)),
            }
        finally:
            env.close()
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=positive, default=1_000_000)
    parser.add_argument("--rollout-steps", type=positive, default=128)
    parser.add_argument("--batch-size", type=positive, default=256)
    parser.add_argument("--ppo-epochs", type=positive, default=10)
    parser.add_argument("--hidden", type=positive, nargs="+", default=[64, 64])
    parser.add_argument("--model", choices=["dcn", "no-interaction", "mlp"], default="dcn")
    parser.add_argument("--eval-episodes", type=positive, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default=None)
    args = parse_config(parser)
    if args.batch_size < 2 or (10 * args.rollout_steps) % args.batch_size:
        parser.error("batch-size must be >=2 and divide 10 * rollout-steps")
    seed_all(args.seed)
    benchmark = metaworld.MT10(seed=args.seed)
    env = DummyVecEnv(
        [
            lambda name=name, i=i: make_env(benchmark, name, i, args.seed + i)
            for i, name in enumerate(benchmark.train_classes)
        ]
    )
    path = prepare_run(args, "mt10")
    policy_kwargs = {"net_arch": {"pi": args.hidden, "vf": args.hidden}}
    if args.model != "mlp":
        policy_kwargs = {
            "features_extractor_class": DCNExtractor,
            "features_extractor_kwargs": {
                "hidden_sizes": args.hidden,
                "interaction": args.model != "no-interaction",
            },
            "net_arch": {"pi": [], "vf": []},
            "ortho_init": False,
        }
    try:
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=args.rollout_steps,
            batch_size=args.batch_size,
            n_epochs=args.ppo_epochs,
            policy_kwargs=policy_kwargs,
            seed=args.seed,
            device=args.device,
            verbose=1,
        )
        record(
            path,
            {
                "parameters": sum(p.numel() for p in model.policy.parameters()),
                "tasks": list(benchmark.train_classes),
                "temporal_state": False,
                "protocol": "MT10 v3, explicit task IDs, shared policy, PPO, 500-step episodes",
            },
        )
        model.learn(total_timesteps=args.steps)
        model.save(path / "policy")
        # New goal samples in the same ten task families; this is multi-task, not ML10.
        evaluation_benchmark = metaworld.MT10(seed=args.seed + 100_000)
        scores = evaluate(model, evaluation_benchmark, args.seed + 200_000, args.eval_episodes)
        record(
            path,
            {
                "timesteps": model.num_timesteps,
                "evaluation": scores,
                "mean_success": float(np.mean([v["success_rate"] for v in scores.values()])),
            },
        )
    finally:
        env.close()
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()
