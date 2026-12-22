import argparse
import json
import multiprocessing
import threading
from collections import deque
from functools import partial
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import VecEnv, VecNormalize

from envs.env import EmergenceEnv
from simulation.material import MaterialConfig

OUTCOMES = ("success", "timeout", "out_of_bounds", "tipped")
GAMMA = 0.999  # Long episodes (1800 steps)
N_STEPS = 512  # 2048 gave no deposits in 1M steps
BATCH_SIZE = 256
LEARNING_RATE = 1e-4  # 3e-4 failed on some seeds
ENT_COEF = 0.01  # 0 failed on some seeds
EPISODE_WINDOW = 100  # episodes averaged for logging
ROLLOUT_FIELDS = ("observations", "actions", "rewards", "starts", "values", "log_probs",
                  "bootstraps", "dones")


def new_episode():
    return {"return": 0.0, "length": 0, "largest_load": 0, "best_progress": 0.0,
            "closest_to_pile": np.inf, "steps_loaded": 0, "terms": {}}


def track_episode(ep, reward, info):
    """add one step to the episode stats"""
    ep["return"] += reward
    ep["length"] += 1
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
    """log the averages over the last episodes"""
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


# gets the next episode ready in the background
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
        # wait for the spare env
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


def policy_input(normalizer, obs):
    normalized = normalizer.normalize_obs(obs)
    return torch.as_tensor(normalized.reshape(1, -1))


def rollout_worker(make_env, seed, pipe):
    """run an env in its own process"""
    # one thread per worker
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    env = make_env()
    policy = ActorCriticPolicy(env.observation_space, env.action_space, lambda _: 0.0)
    obs, _ = env.reset(seed=seed)
    episode_start = True
    ep = None
    pipe.send((env.observation_space, env.action_space, obs))
    while True:
        # wait for new weights
        job = pipe.recv()
        if job is None:
            break
        weights, normalizer, steps = job
        policy.load_state_dict({name: torch.as_tensor(value) for name, value in weights.items()})
        rollout = {name: [] for name in ROLLOUT_FIELDS}
        episodes = []
        with torch.no_grad():
            for step in range(steps):
                action, value, log_prob = policy(policy_input(normalizer, obs))
                action = action[0].numpy()
                clipped = np.clip(action, env.action_space.low, env.action_space.high)
                next_obs, reward, terminated, truncated, info = env.step(clipped)
                done = terminated or truncated
                # Bootstrap from the value at a timeout
                bootstrap = 0.0
                if truncated:
                    cut_off = policy_input(normalizer, next_obs)
                    bootstrap = policy.predict_values(cut_off).item()
                record = (obs, action, reward, episode_start, value.item(),
                          log_prob.item(), bootstrap, done)
                for name, item in zip(ROLLOUT_FIELDS, record):
                    rollout[name].append(item)
                if ep is None:
                    ep = new_episode()
                track_episode(ep, reward, info)
                episode_start = done
                if done:
                    ep["outcome"] = info["outcome"]
                    ep["progress"] = info["progress"]
                    ep["step"] = step
                    episodes.append(ep)
                    ep = None
                    next_obs, _ = env.reset()
                obs = next_obs
            last_value = policy.predict_values(policy_input(normalizer, obs)).item()
        arrays = {name: np.array(items) for name, items in rollout.items()}
        pipe.send((arrays, last_value, episodes))


class RolloutWorkers(VecEnv):  # Only works with WorkerPPO
    def __init__(self, make_env, count, seed):
        self.pipes = []
        self.processes = []
        for i in range(count):
            pipe, worker_pipe = multiprocessing.Pipe()
            process = multiprocessing.Process(target=rollout_worker,
                                              args=(make_env, seed + i, worker_pipe),
                                              daemon=True)
            process.start()
            self.processes.append(process)
            self.pipes.append(pipe)
        # wait for every worker to be ready
        greetings = [pipe.recv() for pipe in self.pipes]
        observation_space, action_space, _ = greetings[0]
        self.first_observations = [greeting[2] for greeting in greetings]
        super().__init__(count, observation_space, action_space)

    def reset(self):
        return np.stack(self.first_observations)

    def rollout(self, weights, normalizer, steps):
        for pipe in self.pipes:
            pipe.send((weights, normalizer, steps))
        return [pipe.recv() for pipe in self.pipes]

    def close(self):
        for pipe in self.pipes:
            pipe.send(None)
        for process in self.processes:
            process.join()

    # sb3 asks for these
    def get_attr(self, attr_name, indices=None):
        return [None] * len(self.pipes)

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self.pipes)

    def step_async(self, actions):
        raise NotImplementedError("the workers step their own envs")

    def step_wait(self):
        raise NotImplementedError("the workers step their own envs")

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        raise NotImplementedError


# Implemented with Claude. Cuts training time by collecting training results from multiple workers in parallel
class WorkerPPO(PPO):
    def _setup_model(self):
        super()._setup_model()
        self.episodes = deque(maxlen=EPISODE_WINDOW)

    # adapted from collect_rollouts in sb3
    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        """get one rollout from every worker"""
        self.policy.set_training_mode(False)
        rollout_buffer.reset()
        callback.on_rollout_start()
        weights = {name: value.numpy() for name, value in self.policy.state_dict().items()}
        if self.num_timesteps == 0:
            # warm up the obs normalisation before the first real rollout
            warm_up = env.venv.rollout(weights, env, n_rollout_steps)
            warm_up_observations = [rollout["observations"] for rollout, _, _ in warm_up]
            env.obs_rms.update(np.concatenate(warm_up_observations))
        rollouts, last_values, episodes = zip(*env.venv.rollout(weights, env, n_rollout_steps))
        # stack the workers side by side
        data = {}
        for name in ROLLOUT_FIELDS:
            data[name] = np.stack([rollout[name] for rollout in rollouts], axis=1)
        observations = env.normalize_obs(data["observations"])
        for step in range(n_rollout_steps):
            # reward normalisation as in VecNormalize
            env.returns = env.returns * env.gamma + data["rewards"][step]
            env.ret_rms.update(env.returns)
            env.returns[data["dones"][step]] = 0
            reward = env.normalize_reward(data["rewards"][step]) + self.gamma * data["bootstraps"][step]
            rollout_buffer.add(observations[step], data["actions"][step], reward,
                               data["starts"][step], torch.as_tensor(data["values"][step]),
                               torch.as_tensor(data["log_probs"][step]))
            self.num_timesteps += env.num_envs
            callback.on_step()
        env.obs_rms.update(data["observations"].reshape(-1, data["observations"].shape[-1]))
        rollout_buffer.compute_returns_and_advantage(torch.as_tensor(np.array(last_values)),
                                                     data["dones"][-1])
        # log the finished episodes in order
        finished = []
        for worker_episodes in episodes:
            finished.extend(worker_episodes)
        for episode in sorted(finished, key=lambda episode: episode["step"]):
            self.episodes.append(episode)
            self.ep_info_buffer.append({"r": episode["return"], "l": episode["length"]})
            self.ep_success_buffer.append(episode["outcome"] == "success")
        if self.episodes:
            log_episodes(self.logger, self.episodes)
        callback.on_rollout_end()
        return True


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
    venv = VecNormalize(RolloutWorkers(make_env, args.envs, args.seed), gamma=GAMMA)
    model = WorkerPPO("MlpPolicy", venv, gamma=GAMMA, n_steps=N_STEPS, batch_size=BATCH_SIZE,
                      learning_rate=LEARNING_RATE, ent_coef=ENT_COEF, seed=args.seed,
                      device="cpu")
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
