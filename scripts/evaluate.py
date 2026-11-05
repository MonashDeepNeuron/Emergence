import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs.env import EmergenceEnv
from simulation.material import MaterialConfig


def load_policy(run, checkpoint=None):
    run = Path(run)
    model_path = run / "model"
    stats_path = run / "vecnormalize.pkl"
    if checkpoint is not None:
        model_path = run / "checkpoints" / f"rl_model_{checkpoint}_steps"
        stats_path = run / "checkpoints" / f"rl_model_vecnormalize_{checkpoint}_steps.pkl"
    # same pile size as in training
    settings = json.loads((run / "settings.json").read_text())
    make_env = partial(EmergenceEnv, material_config=MaterialConfig(count=settings["materials"]))
    venv = VecNormalize.load(str(stats_path), DummyVecEnv([make_env]))
    # don't update the stats here
    venv.training = False
    venv.norm_reward = False
    return PPO.load(model_path, device="cpu"), venv


def main():
    p = argparse.ArgumentParser(description="Run a trained policy on seeded episodes.")
    p.add_argument("run", help="Folder written by scripts.train")
    p.add_argument("--checkpoint", type=int,
                   help="Timesteps of a checkpoint to load instead of the final model")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stochastic", action="store_true",
                   help="Sample actions instead of taking the mean")
    args = p.parse_args()
    model, venv = load_policy(args.run, args.checkpoint)
    results = []
    for seed in range(args.seed, args.seed + args.episodes):
        venv.seed(seed)
        obs = venv.reset()
        total_return = 0.0
        steps = 0
        largest_load = 0
        closest_to_pile = np.inf
        while True:
            action, _ = model.predict(obs, deterministic=not args.stochastic)
            obs, reward, done, infos = venv.step(action)
            info = infos[0]
            total_return += reward[0]
            steps += 1
            largest_load = max(largest_load, info["carried"])
            closest_to_pile = min(closest_to_pile, info["distance_to_pile"])
            if done[0]:
                break
        results.append((info["outcome"], info["progress"]))
        print(f"seed {seed}: {info['outcome']}, steps={steps}, return={total_return:.3f}, deposited={info['deposited']}, largest load={largest_load}, closest to pile={closest_to_pile:.2f} m, task={info['task']}")
    outcomes = [outcome for outcome, _ in results]
    counts = []
    for outcome in sorted(set(outcomes)):
        counts.append(f"{outcome} {outcomes.count(outcome)}")
    mean_share = np.mean([progress for _, progress in results])
    print(f"{', '.join(counts)}; mean deposited share {mean_share:.3f}")
    venv.close()


if __name__ == "__main__":
    main()
