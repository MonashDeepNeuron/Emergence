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
    pile_x = env.scenario.pile_x
    pile_y = env.scenario.pile_y
    targets = env.scenario.targets.values()
    carrying = env.sim.material.carried().any()
    goal_x = pile_x
    goal_y = pile_y
    if carrying:
        # target closest to the pile
        nearest_gap = None
        for rect in targets:
            gap = math.hypot(max(abs(pile_x - rect[0]) - rect[2], 0),
                             max(abs(pile_y - rect[1]) - rect[3], 0))
            if nearest_gap is None or gap < nearest_gap:
                nearest_gap = gap
                goal_x = rect[0]
                goal_y = rect[1]
    bearing = math.atan2(goal_y - y, goal_x - x)
    error = (bearing - robot.yaw() + math.pi) % (2 * math.pi) - math.pi  # wrap to [-pi, pi)
    turn = max(-AUTO_TURN_LIMIT, min(AUTO_TURN_LIMIT, AUTO_TURN_GAIN * error))
    # only drive when roughly facing the goal
    forward = 0.0
    if abs(error) < AUTO_HEADING_WINDOW:
        forward = AUTO_FORWARD * math.cos(error)
    carry = not carrying and math.hypot(goal_x - x, goal_y - y) <= env.config.carry_distance
    dump_x, dump_y = env.sim.dump_point()
    margin = env.sim.material.config.column_radius  # column must fit on the target
    over_target = False
    for rect in targets:
        if abs(dump_x - rect[0]) <= rect[2] - margin and abs(dump_y - rect[1]) <= rect[3] - margin:
            over_target = True
    return [forward - turn, forward + turn, float(carry), float(carrying and over_target)]


def reset(env, seed, auto):
    while True:
        try:
            _, info = env.reset(seed=seed)
            break
        except RuntimeError as error:
            if not auto:
                raise
            print(f"Seed {seed}: {error}")
            seed += 1
    term_totals = {}
    for term in info["reward_terms"]:
        term_totals[term] = 0.0
    print(f"Seed {seed}: {info}")
    return seed, term_totals


def main():
    p = argparse.ArgumentParser(description="Drive the stand-in with the arrow keys.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--auto", action="store_true",
                   help="Carry the pile to the build targets with a scripted controller, moving to the next seed when each episode ends")
    p.add_argument("--frame-skip", type=int,
                   help="Physics steps per env step (default: the env's); fewer gives the viewer more frames")
    p.add_argument("--sleep-tolerance", type=float,
                   help="Let resting material sleep below this velocity (m/s)")
    args = p.parse_args()
    seed = args.seed
    if args.frame_skip is None:
        env = EmergenceEnv()
    else:
        env = EmergenceEnv(frame_skip=args.frame_skip)
    sim = env.sim
    if args.sleep_tolerance is not None:
        sim.model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
        sim.model.opt.sleep_tolerance = args.sleep_tolerance
    keys = SimpleQueue()
    forward = 0.0
    turn = 0.0
    carry = False
    deposit = False
    paused = False
    ended = False
    total_return = 0.0
    seed, term_totals = reset(env, seed, args.auto)
    print("Arrows: throttle/steering; Home: stop; Space: pause; Backspace: replay; Enter: next seed; Delete: carry; End: deposit")
    with env, mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=keys.put) as viewer:
        follow_robot(viewer, sim.robot)
        deadline = time.perf_counter()
        while viewer.is_running():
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
                elif key == glfw.KEY_HOME:
                    forward = 0.0
                    turn = 0.0
                    sim.robot.drive([0, 0])
                elif key == glfw.KEY_DELETE:
                    carry = True
                elif key == glfw.KEY_END:
                    deposit = True
                elif key == glfw.KEY_SPACE:
                    paused = not paused
                elif key in (glfw.KEY_BACKSPACE, glfw.KEY_ENTER):
                    if key == glfw.KEY_ENTER:
                        seed += 1
                    seed, term_totals = reset(env, seed, args.auto)
                    total_return = 0.0
                    ended = False
                    forward = 0.0
                    turn = 0.0
                    paused = False
            if not paused and not ended:
                action = [forward - turn, forward + turn, float(carry), float(deposit)]
                if args.auto:
                    action = auto_action(env)
                carry = False
                deposit = False
                _, reward, terminated, truncated, info = env.step(action)
                total_return += reward
                for term, value in info["reward_terms"].items():
                    term_totals[term] += value
                ended = terminated or truncated
                if ended:
                    print(f"{info['outcome']}: steps={env.steps}, return={total_return}, terms={term_totals}, carried={info['carried']}, deposited={info['deposited']}")
                    if args.auto:
                        seed += 1
                        seed, term_totals = reset(env, seed, args.auto)
                        total_return = 0.0
                        ended = False
                    else:
                        paused = True
            # don't try to catch up after a slow step
            deadline = max(deadline + sim.control_dt, time.perf_counter())
            time.sleep(max(0.0, deadline - time.perf_counter()))
            viewer.sync()


if __name__ == "__main__":
    main()
