"""
run from rl_env/:
  python train.py --run multi --steps 5000000                       # train on TRAIN_LAYOUTS -> runs/multi/
  python train.py --run one --layouts assets/layout_train_1.xml     # train on chosen layouts
  python train.py --run multi --test --episodes 10                  # task metrics per layout (the run's layouts by default)
  python train.py --run multi --test --layouts assets/layout_train_EMERGENCE.xml
  ../.venv/bin/mjpython train.py --run multi --watch                # watch it in the viewer (macOS needs mjpython)
"""
import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch as th
from env import GAMMA, REWARD_PARTS, TRAIN_LAYOUTS, RoverEnv
from evaluate import evaluate, model_policy, print_results, score
from features import RoverFeaturesExtractor
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

RUNS_ROOT = Path(__file__).parent / "runs"
N_ENVS = 16
EVAL_FREQ = 250_000 # env steps between evaluations
EVAL_EPISODES = 3 # per layout, fixed seeds
PPO_CONFIG: dict[str, Any] = {
    "n_steps": 512, # x 16 envs = 8192 steps per update
    "batch_size": 512,
    "n_epochs": 5,
    "gamma": GAMMA, # must match the reward shaping in env.py
    "gae_lambda": 0.95,
    "learning_rate": 3e-4, # decays linearly to 0, see train()
    "ent_coef": 0.01,
    "clip_range": 0.2,
    "target_kl": 0.03,
}


def run_dir(name: str) -> Path:
    """--run NAME -> runs/NAME. plain names only, so a run can't end up outside runs/"""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise SystemExit(f"invalid --run name {name!r}: use letters, digits, '_', '-', '.' (no slashes)")
    return RUNS_ROOT / name


def default_device() -> str:
    # the map CNN trains ~9x faster on Apple's GPU than on the CPU (see readme), SB3's "auto" never picks it
    return "mps" if th.backends.mps.is_available() else "auto"


def make_vec_env(layouts, n_envs: int, seed: int, monitor_dir: Path | None = None) -> DummyVecEnv:
    """env i uses layouts[i % len(layouts)]"""
    def make_env(i):
        filename = None if monitor_dir is None else str(monitor_dir / f"env_{i}")
        return lambda: Monitor(RoverEnv(layout = layouts[i % len(layouts)]), filename = filename)
    vec_env = DummyVecEnv([make_env(i) for i in range(n_envs)])
    vec_env.seed(seed) # env i gets seed + i
    return vec_env


class EpisodeStatsCallback(BaseCallback):
    """logs, per rollout, the mean per-episode total of every reward term and the task metrics of finished training episodes"""

    def __init__(self):
        super().__init__()
        self.episodes = []

    def _on_step(self) -> bool:
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done:
                self.episodes.append(info)
        return True

    def _on_rollout_end(self):
        if not self.episodes:
            return
        for part in REWARD_PARTS:
            self.logger.record(f"reward/{part}", np.mean([info["reward_parts"][part] for info in self.episodes]))
        self.logger.record("task/fill", np.mean([info["filled"] / info["total_cells"] for info in self.episodes]))
        self.logger.record("task/complete", np.mean([info["filled"] == info["total_cells"] for info in self.episodes]))
        for key in ("failed_picks", "failed_drops"):
            self.logger.record(f"task/{key}", np.mean([info[key] for info in self.episodes]))
        self.episodes = []


class TaskEvalCallback(BaseCallback):
    """every eval_freq env steps: fixed-seed task evaluation on every layout, keeps the best model by score()"""

    def __init__(self, layouts, run: Path, eval_freq: int, n_episodes: int):
        super().__init__()
        self.layouts, self.run, self.eval_freq, self.n_episodes = layouts, run, eval_freq, n_episodes
        self.best, self.next_eval, self.history = None, eval_freq, []

    def _on_step(self) -> bool:
        if self.num_timesteps < self.next_eval:
            return True
        self.next_eval += self.eval_freq
        start = time.perf_counter()
        results = evaluate(model_policy(self.model), self.layouts, self.n_episodes)
        for key, value in results["all"].items():
            self.logger.record(f"eval/{key}", value)
        for name, r in results.items():
            if name != "all":
                self.logger.record(f"eval_fill/{name}", r["fill"])
        self.history.append({"timesteps": self.num_timesteps, "results": results})
        (self.run / "eval_history.json").write_text(json.dumps(self.history, indent = 1, default = float))
        if self.best is None or score(results) > self.best:
            self.best = score(results)
            self.model.save(self.run / "best_model")
        print(f"\neval at {self.num_timesteps} steps ({time.perf_counter() - start:.0f} s), best score {self.best}")
        print_results(results)
        return True


def train(run: Path, layouts, timesteps: int, device: str, overwrite: bool = False):
    if run.exists() and any(run.iterdir()) and not overwrite: # never silently mix a new run into an old one
        raise SystemExit(f"{run} already has files in it. pick another --run name, or pass --overwrite")
    run.mkdir(parents = True, exist_ok = True)
    for layout in layouts:
        check_env(RoverEnv(layout = layout)) # catches obs / action space mistakes before you waste a run

    env = make_vec_env(layouts, N_ENVS, seed = 0, monitor_dir = run)
    lr = PPO_CONFIG["learning_rate"]
    model = PPO("MultiInputPolicy", env, policy_kwargs = {"features_extractor_class": RoverFeaturesExtractor},
                **(PPO_CONFIG | {"learning_rate": lambda progress_left: lr * progress_left}),
                verbose = 1, seed = 0, device = device)
    model.set_logger(configure(str(run / "logs"), ["stdout", "csv"]))
    (run / "config.json").write_text(json.dumps({
        "started": datetime.now().isoformat(timespec = "seconds"), "timesteps": timesteps, "device": device,
        "train_layouts": [str(Path(layout)) for layout in layouts], "n_envs": N_ENVS, "ppo": PPO_CONFIG,
        "extractor_params": sum(p.numel() for p in model.policy.features_extractor.parameters()),
    }, indent = 2))

    start = time.perf_counter()
    model.learn(timesteps, callback = CallbackList([EpisodeStatsCallback(),
                                                    TaskEvalCallback(layouts, run, EVAL_FREQ, EVAL_EPISODES)]))
    model.save(run / "final_model")
    print(f"done: {timesteps} steps in {time.perf_counter() - start:.0f} s")


def load_model(run: Path, device: str = "auto") -> PPO:
    """the best model of a run, or its final model if there was no evaluation yet"""
    path = run / "best_model.zip"
    if not path.exists():
        path = run / "final_model.zip"
        if not path.exists():
            raise SystemExit(f"no best_model.zip or final_model.zip in {run}: has this run been trained?")
        print(f"note: no best_model.zip in {run}, using {path.name}")
    print(f"loaded {path}")
    return PPO.load(path, device = device)


def run_layouts(run: Path):
    """the layouts a run was trained on"""
    return [Path(layout) for layout in json.loads((run / "config.json").read_text())["train_layouts"]]


def watch(model: PPO, layout):
    import mujoco.viewer
    env = RoverEnv(layout = layout)
    obs, _ = env.reset()
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            action, _ = model.predict(obs, deterministic = True)
            obs, _, terminated, truncated, info = env.step(int(action))
            env.sync_mujoco()
            viewer.sync()
            time.sleep(0.02)
            if terminated or truncated:
                print(f"episode over: {info['filled']}/{info['total_cells']} cells filled in {info['steps']} steps")
                obs, _ = env.reset()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required = True, help = "run name: train into / load from runs/<RUN>/")
    p.add_argument("--layouts", nargs = "+", help = "train: default TRAIN_LAYOUTS. test / watch: default the run's layouts")
    p.add_argument("--steps", type = int, default = 5_000_000)
    p.add_argument("--test", action = "store_true")
    p.add_argument("--watch", action = "store_true")
    p.add_argument("--episodes", type = int, default = 10)
    p.add_argument("--device", default = default_device())
    p.add_argument("--overwrite", action = "store_true", help = "allow training into a run dir that already has files")
    args = p.parse_args()

    run = run_dir(args.run)
    if args.test:
        model = load_model(run, args.device)
        print_results(evaluate(model_policy(model), args.layouts or run_layouts(run), args.episodes))
    elif args.watch:
        watch(load_model(run), (args.layouts or run_layouts(run))[0])
    else:
        train(run, args.layouts or TRAIN_LAYOUTS, args.steps, args.device, args.overwrite)
