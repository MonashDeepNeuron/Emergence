import argparse
import math
import time
from queue import SimpleQueue

import glfw
import mujoco.viewer

from envs.env import EmergenceEnv
from scripts.view_layout import follow_robot

COMMAND_STEP = 0.1
AUTO_TURN_GAIN = 1.5
AUTO_TURN_LIMIT = 0.7
AUTO_FORWARD = 0.8
AUTO_HEADING_WINDOW = 0.5  # rad


def auto_action(env):
    robot = env.sim.robot
    x, y, _ = robot.position()
    bearing = math.atan2(env.scenario.pile_y - y, env.scenario.pile_x - x)
    error = (bearing - robot.yaw() + math.pi) % (2 * math.pi) - math.pi  # wrap to [-pi, pi)
    turn = max(-AUTO_TURN_LIMIT, min(AUTO_TURN_LIMIT, AUTO_TURN_GAIN * error))
    # only drive when roughly facing the goal
    forward = 0.0
    if abs(error) < AUTO_HEADING_WINDOW:
        forward = AUTO_FORWARD * math.cos(error)
    return [forward - turn, forward + turn, 1.0]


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
    p.add_argument("--auto", action="store_true",
                   help="Drive to the pile with a scripted controller")
    args = p.parse_args()
    seed = args.seed
    env = EmergenceEnv()
    sim = env.sim
    keys = SimpleQueue()
    forward = 0.0
    turn = 0.0
    carry = False
    paused = False
    ended = False
    total_return = 0.0
    term_totals = reset(env, seed)
    print("Arrows: throttle/steering; Enter: stop; Space: pause; Backspace: replay; Insert: next seed; Delete: carry")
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
                    elif key == glfw.KEY_DELETE:
                        carry = True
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
                    action = [forward - turn, forward + turn, float(carry)]
                    if args.auto:
                        action = auto_action(env)
                    carry = False
                    _, reward, terminated, truncated, info = env.step(action)
                    total_return += reward
                    for term, value in info["reward_terms"].items():
                        term_totals[term] += value
                    ended = terminated or truncated
                    if ended:
                        print(f"{info['outcome']}: steps={env.steps}, return={total_return}, terms={term_totals}, carried={info['carried']}")
                        paused = True
            viewer.sync()
            time.sleep(max(0, sim.control_dt - (time.perf_counter() - started)))


if __name__ == "__main__":
    main()
