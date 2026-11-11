import argparse
import json
import threading
from collections import deque
from functools import partial
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from envs.env import EmergenceEnv
from simulation.material import MaterialConfig

OUTCOMES = ("success", "timeout", "out_of_bounds", "tipped")
GAMMA = 0.999  # Long episodes (1800 steps)
N_STEPS = 512  # 2048 gave no deposits in 1M steps
BATCH_SIZE = 256
EPISODE_WINDOW = 100  # episodes averaged for logging


def new_episode():
    return {"largest_load": 0, "best_progress": 0.0, "closest_to_pile": np.inf,
            "steps_loaded": 0, "terms": {}}


def track_episode(ep, info):
    for name, value in info["reward_terms"].items():
        ep["terms"][name] = ep["terms"].get(name, 0.0) + value
    ep["largest_load"] = max(ep["largest_load"], info["carried"])
    ep["best_progress"] = max(ep["best_progress"], info["progress"])
    ep["closest_to_pile"] = min(ep["closest_to_pile"], info["distance_to_pile"])
    if info["carried"] > 0:
        ep["steps_loaded"] += 1


def mean_of(episodes, key):
    return np.mean([ep[key] for ep in episodes])


def log_episodes(logger, episodes):
    for outcome in OUTCOMES:
        count = 0
        for ep in episodes:
            if ep["outcome"] == outcome:
                count += 1
        logger.record(f"task/{outcome}", count / len(episodes))
    with_a_load = 0
    for ep in episodes:
        if ep["largest_load"] > 0:
            with_a_load += 1
    logger.record("task/deposited_share", mean_of(episodes, "progress"))
    logger.record("task/best_deposited_share", mean_of(episodes, "best_progress"))
    logger.record("task/largest_load", mean_of(episodes, "largest_load"))
    logger.record("task/episodes_with_a_load", with_a_load / len(episodes))
    logger.record("task/closest_to_pile", mean_of(episodes, "closest_to_pile"))
    logger.record("task/steps_loaded", mean_of(episodes, "steps_loaded"))
    for name in episodes[-1]["terms"]:
        logger.record(f"terms/{name}", np.mean([e["terms"][name] for e in episodes]))


class BackgroundReset(gym.Wrapper):
    def __init__(self, make_env):
        super().__init__(make_env())
        self.spare = make_env()
        self.thread = None

    def _reset_spare(self):
        self.next_reset = self.spare.reset()

    def _start_next_reset(self):
        self.next_reset = None
        self.thread = threading.Thread(target=self._reset_spare, daemon=True)
        self.thread.start()

    def reset(self, *, seed=None, options=None):
        if self.thread is not None:
            self.thread.join()
        if seed is not None or options is not None or self.thread is None:
            result = self.env.reset(seed=seed, options=options)
            self.spare.np_random = self.env.np_random.spawn(1)[0]  # separate rng for the spare env
        else:
            self.env, self.spare = self.spare, self.env
            result = self.next_reset
            if result is None:
                result = self.env.reset()
        self._start_next_reset()
        return result


class TaskLog(BaseCallback):
    def __init__(self):
        super().__init__()
        self.episodes = deque(maxlen=EPISODE_WINDOW)

    def _on_training_start(self):
        self.running = [new_episode() for _ in range(self.training_env.num_envs)]

    def _on_step(self):
        for i, (info, done) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
            track_episode(self.running[i], info)
            if done:
                ep = self.running[i]
                ep["outcome"] = info["outcome"]
                ep["progress"] = info["progress"]
                self.episodes.append(ep)
                self.running[i] = new_episode()
        return True

    def _on_rollout_end(self):
        if self.episodes:
            log_episodes(self.logger, self.episodes)


def main():
    p = argparse.ArgumentParser(description="Train PPO on the regolith deposit task.")
    p.add_argument("--run", default="runs/ppo",
                   help="Folder for logs, checkpoints and the final model")
    p.add_argument("--timesteps", type=int, default=5_000_000)
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint", type=int, default=1_000_000,
                   help="Timesteps between checkpoints")
    p.add_argument("--materials", type=int, default=MaterialConfig().count)
    args = p.parse_args()
    run = Path(args.run)
    make_env = partial(BackgroundReset,
                       partial(EmergenceEnv, material_config=MaterialConfig(count=args.materials)))
    venv = VecMonitor(SubprocVecEnv([make_env for _ in range(args.envs)]))
    venv = VecNormalize(venv, gamma=GAMMA)
    venv.seed(args.seed)
    model = PPO("MlpPolicy", venv, gamma=GAMMA, n_steps=N_STEPS, batch_size=BATCH_SIZE,
                seed=args.seed, device="cpu")
    model.set_logger(configure(str(run), ["stdout", "csv"]))
    (run / "settings.json").write_text(json.dumps(vars(args), indent=1))
    # save_freq counts vec env steps
    checkpoints = CheckpointCallback(save_freq=max(args.checkpoint // args.envs, 1),
                                     save_path=str(run / "checkpoints"), save_vecnormalize=True)
    model.learn(args.timesteps, callback=[TaskLog(), checkpoints])
    model.save(run / "model")
    venv.save(str(run / "vecnormalize.pkl"))
    venv.close()


if __name__ == "__main__":
    main()
