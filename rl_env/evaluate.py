"""task-level evaluation, shared by the PPO callback, train.py --test and baselines.py"""
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from env import RoverEnv

EVAL_SEED = 10_000 # episode i of every layout starts from reset(seed=EVAL_SEED + i)
METRICS = ("fill", "complete", "picks", "failed_picks", "drops", "failed_drops", "length", "max_steps", "return")

# policy(observations, envs) -> one action per env
Policy = Callable[[list[dict], list[RoverEnv]], Sequence[int]]


def model_policy(model) -> Policy:
    """deterministic SB3 policy, batched over the envs"""
    def policy(observations, envs):
        batch = {key: np.stack([obs[key] for obs in observations]) for key in observations[0]}
        return model.predict(batch, deterministic = True)[0]
    return policy


def evaluate(policy: Policy, layouts, n_episodes: int, seed: int = EVAL_SEED) -> dict[str, dict[str, float]]:
    """
    run n_episodes fixed-seed episodes per layout, all layouts at once (one batched policy call per step),
    return the mean metrics per layout and "all" (the mean over layouts, so big layouts don't dominate)
    """
    jobs = [(Path(layout).stem, i) for layout in layouts for i in range(n_episodes)]
    envs = [RoverEnv(layout = layout) for layout in layouts for _ in range(n_episodes)]
    observations = [env.reset(seed = seed + i)[0] for env, (_, i) in zip(envs, jobs)]
    returns, finals = [0.0] * len(envs), [None] * len(envs)
    while None in finals:
        active = [k for k in range(len(envs)) if finals[k] is None]
        actions = policy([observations[k] for k in active], [envs[k] for k in active])
        for k, action in zip(active, actions):
            observations[k], reward, terminated, truncated, info = envs[k].step(int(action))
            returns[k] += float(reward)
            if terminated or truncated:
                finals[k] = info | {"return": returns[k]}

    results = {}
    for name in dict.fromkeys(name for name, _ in jobs):
        episodes = [f for f, (n, _) in zip(finals, jobs) if n == name]
        results[name] = {
            "fill": np.mean([f["filled"] / f["total_cells"] for f in episodes]),
            "complete": np.mean([f["filled"] == f["total_cells"] for f in episodes]),
            "length": np.mean([f["steps"] for f in episodes]),
            **{key: np.mean([f[key] for f in episodes])
               for key in ("picks", "failed_picks", "drops", "failed_drops", "max_steps", "return")},
        }
    results["all"] = {key: float(np.mean([r[key] for r in results.values()])) for key in METRICS}
    return results


def score(results) -> tuple[float, float, float]:
    """checkpoint ranking: completion rate first, then fill, then shorter episodes"""
    overall = results["all"]
    return overall["complete"], overall["fill"], -overall["length"]


def print_results(results):
    print(f"{'layout':20s} {'fill':>6s} {'done':>6s} {'picks':>6s} {'p.fail':>7s} {'drops':>6s} {'d.fail':>7s} "
          f"{'length':>7s} {'budget':>7s} {'return':>8s}")
    for name, r in results.items():
        print(f"{name:20s} {r['fill']:6.1%} {r['complete']:6.0%} {r['picks']:6.1f} {r['failed_picks']:7.1f} {r['drops']:6.1f} "
              f"{r['failed_drops']:7.1f} {r['length']:7.0f} {r['max_steps']:7.0f} {r['return']:8.2f}")
