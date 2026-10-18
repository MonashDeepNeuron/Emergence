import argparse
import json
from functools import partial
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from envs.env import EmergenceEnv
from simulation.material import MaterialConfig

GAMMA = 0.999  # Long episodes (1800 steps)
N_STEPS = 2048
BATCH_SIZE = 64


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
    make_env = partial(EmergenceEnv, material_config=MaterialConfig(count=args.materials))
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
    model.learn(args.timesteps, callback=checkpoints)
    model.save(run / "model")
    venv.save(str(run / "vecnormalize.pkl"))
    venv.close()


if __name__ == "__main__":
    main()
