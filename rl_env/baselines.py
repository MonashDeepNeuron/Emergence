"""
non-learning baselines, to check the env mechanics and get reference numbers. run from rl_env/:
  ../.venv/bin/python baselines.py --episodes 10
"""
import argparse

import numpy as np
from env import DROP, FORWARD, HEADINGS, LEFT, PICK, RIGHT, TRAIN_LAYOUTS, RoverEnv, drive_steps
from evaluate import evaluate, print_results


def scripted_action(env: RoverEnv) -> int:
    """
    drive to the cheapest next block (or empty cell when carrying) and pick (drop) it from 0.4 m.
    every action lowers the exact cost-to-go (drive_steps) by one, so it never dithers between targets
    """
    roby, carrying = env.roby, env.carried is not None
    cost, _, (tx, ty, tk) = env.nearest_target(roby.ix, roby.iy, roby.heading, carrying, env.block_free, env.cell_empty)
    if cost == 1: # standing on the approach pose
        return DROP if carrying else PICK
    dx, dy = HEADINGS[roby.heading]
    for action, (ix, iy, heading) in ((FORWARD, (roby.ix + dx, roby.iy + dy, roby.heading)),
                                      (LEFT, (roby.ix, roby.iy, roby.heading + 1)),
                                      (RIGHT, (roby.ix, roby.iy, roby.heading - 1))):
        if drive_steps(ix, iy, heading % 4, tx, ty, tk) == cost - 2:
            return action
    raise RuntimeError("no action lowers the cost-to-go") # can't happen: an L-shaped path always has a next move


def scripted_policy(observations, envs):
    return [scripted_action(env) for env in envs]


def random_policy(seed: int = 0):
    rng = np.random.default_rng(seed)
    return lambda observations, envs: rng.integers(0, 5, len(envs))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--layouts", nargs = "+", default = TRAIN_LAYOUTS)
    p.add_argument("--episodes", type = int, default = 10)
    args = p.parse_args()
    for name, policy in (("scripted", scripted_policy), ("random", random_policy())):
        print(f"\n== {name} ({args.episodes} episodes per layout, random start pose)")
        print_results(evaluate(policy, args.layouts, args.episodes))
