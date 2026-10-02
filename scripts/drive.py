import argparse
import time
from queue import SimpleQueue

import glfw
import mujoco.viewer

from envs.env import EmergenceEnv
from scripts.view_layout import follow_robot

COMMAND_STEP = 0.1


def reset(env, seed):
    _, info = env.reset(seed=seed)
    term_totals = {}
    for term in info["reward_terms"]:
        term_totals[term] = 0.0
    print(f"Seed {seed}: {info}")
    return term_totals


def main():
    p = argparse.ArgumentParser(description="Drive the stand-in with the arrow keys.")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    seed = args.seed
    env = EmergenceEnv()
    sim = env.sim
    keys = SimpleQueue()
    forward = 0.0
    turn = 0.0
    paused = False
    ended = False
    total_return = 0.0
    term_totals = reset(env, seed)
    print("Arrows: throttle/steering; Enter: stop; Space: pause; Backspace: replay; Insert: next seed")
    with env, mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=keys.put) as viewer:
        follow_robot(viewer, sim.robot)
        while viewer.is_running():
            started = time.perf_counter()
            with viewer.lock():
                while not keys.empty():
                    key = keys.get()
                    if key == glfw.KEY_UP:
                        forward = min(1.0, forward + COMMAND_STEP)
                    elif key == glfw.KEY_DOWN:
                        forward = max(-1.0, forward - COMMAND_STEP)
                    elif key == glfw.KEY_LEFT:
                        turn = min(1.0, turn + COMMAND_STEP)
                    elif key == glfw.KEY_RIGHT:
                        turn = max(-1.0, turn - COMMAND_STEP)
                    elif key == glfw.KEY_ENTER:
                        forward = 0.0
                        turn = 0.0
                        sim.robot.drive([0, 0])
                    elif key == glfw.KEY_SPACE:
                        paused = not paused
                    elif key in (glfw.KEY_BACKSPACE, glfw.KEY_INSERT):
                        if key == glfw.KEY_INSERT:
                            seed += 1
                        term_totals = reset(env, seed)
                        total_return = 0.0
                        ended = False
                        forward = 0.0
                        turn = 0.0
                        paused = False
                if not paused and not ended:
                    action = [forward - turn, forward + turn]
                    _, reward, terminated, truncated, info = env.step(action)
                    total_return += reward
                    for term, value in info["reward_terms"].items():
                        term_totals[term] += value
                    ended = terminated or truncated
                    if ended:
                        print(f"{info['outcome']}: steps={env.steps}, return={total_return}, terms={term_totals}")
                        paused = True
            viewer.sync()
            time.sleep(max(0, sim.control_dt - (time.perf_counter() - started)))


if __name__ == "__main__":
    main()
