import argparse
import math
import time
from queue import SimpleQueue

import glfw
import mujoco.viewer
import numpy as np

from envs.env import EmergenceEnv
from scripts.view_layout import follow_robot

COMMAND_STEP = 0.1  # change per key press
AUTO_TURN_GAIN = 1.5
AUTO_TURN_LIMIT = 0.7
AUTO_FORWARD = 0.8
AUTO_HEADING_WINDOW = 0.5  # rad


def steer(robot, goal, reverse):
    """wheel speeds to drive towards a goal"""
    x, y, _ = robot.position()
    heading = robot.yaw()
    if reverse:
        heading += math.pi
    bearing = math.atan2(goal[1] - y, goal[0] - x)
    error = (bearing - heading + math.pi) % (2 * math.pi) - math.pi  # wrap to [-pi, pi)
    turn = max(-AUTO_TURN_LIMIT, min(AUTO_TURN_LIMIT, AUTO_TURN_GAIN * error))
    # only drive when roughly facing the goal
    forward = 0.0
    if abs(error) < AUTO_HEADING_WINDOW:
        forward = AUTO_FORWARD * math.cos(error)
    if reverse:
        forward = -forward
    return forward - turn, forward + turn


# scripted controller that carries the pile to a target
class Shuttle:
    def __init__(self, env, spread):
        self.env = env
        self.spread = spread
        self.targets = []
        for rect in env.scenario.targets.values():
            if min(rect[2:]) >= spread:
                self.targets.append(rect)
        self.spot = None
        self.target = None
        self.moved = np.zeros(env.sim.material.config.count, dtype=bool)

    def nearest_spot(self, target, x, y):
        """closest spot on a target that fits the load"""
        centre_x, centre_y, half_x, half_y = target
        inset_x = half_x - self.spread
        inset_y = half_y - self.spread
        return (min(max(x, centre_x - inset_x), centre_x + inset_x),
                min(max(y, centre_y - inset_y), centre_y + inset_y))

    def spot_reached(self, dump_point, yaw):
        centre_x, centre_y, half_x, half_y = self.target
        on_target = abs(dump_point[0] - centre_x) <= half_x and abs(dump_point[1] - centre_y) <= half_y
        ahead = (self.spot[0] - dump_point[0]) * math.cos(yaw) + (self.spot[1] - dump_point[1]) * math.sin(yaw)
        return on_target and ahead >= 0

    def action(self):
        env = self.env
        x, y, _ = env.sim.robot.position()
        carried = env.sim.material.carried()
        self.moved |= carried
        if not carried.any():
            unmoved = env.sim.material.positions()[~self.moved, :2]
            goal = (env.scenario.pile_x, env.scenario.pile_y)
            if len(unmoved):
                goal = unmoved.mean(axis=0)
            left, right = steer(env.sim.robot, goal, reverse=False)
            carry = math.hypot(goal[0] - x, goal[1] - y) <= env.config.carry_distance
            return [left, right, float(carry), 0.0]
        if self.spot is None:
            nearest = None
            for target in self.targets:
                dist = math.dist((x, y), self.nearest_spot(target, x, y))
                if nearest is None or dist < nearest:
                    nearest = dist
                    self.target = target
            self.spot = self.nearest_spot(self.target, x, y)
        left, right = steer(env.sim.robot, self.spot, reverse=True)
        deposit = self.spot_reached(env.sim.dump_point(), env.sim.robot.yaw())
        return [left, right, 0.0, float(deposit)]


def reset(env, seed, auto):
    obs, info = env.reset(seed=seed)
    term_totals = {}
    for term in info["reward_terms"]:
        term_totals[term] = 0.0
    shuttle = None
    if auto:
        shuttle = Shuttle(env, info["pile"]["spread_radius"])
    print(f"Seed {seed}: {info}")
    return obs, term_totals, shuttle


def main():
    p = argparse.ArgumentParser(description="Drive the stand-in with the arrow keys.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--auto", action="store_true",
                   help="Carry the pile to the build targets with a scripted controller")
    p.add_argument("--policy", help="Run folder written by scripts.train; its policy drives")
    args = p.parse_args()
    seed = args.seed
    if args.policy:
        from scripts.evaluate import load_policy
        policy, normalizer = load_policy(args.policy)
        env = normalizer.envs[0]
    else:
        env = EmergenceEnv()
    sim = env.sim
    keys = SimpleQueue()
    forward = 0.0
    turn = 0.0
    carry = False
    deposit = False
    paused = False
    ended = False
    total_return = 0.0
    obs, term_totals, shuttle = reset(env, seed, args.auto)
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
                    obs, term_totals, shuttle = reset(env, seed, args.auto)
                    total_return = 0.0
                    ended = False
                    forward = 0.0
                    turn = 0.0
                    paused = False
            if not paused and not ended:
                action = [forward - turn, forward + turn, float(carry), float(deposit)]
                if args.auto:
                    action = shuttle.action()
                if args.policy:
                    normalized = normalizer.normalize_obs(obs)
                    action = policy.predict(normalized, deterministic=True)[0]
                carry = False
                deposit = False
                obs, reward, terminated, truncated, info = env.step(action)
                total_return += reward
                for term, value in info["reward_terms"].items():
                    term_totals[term] += value
                ended = terminated or truncated
                if ended:
                    print(f"{info['outcome']}: steps={env.steps}, return={total_return}, terms={term_totals}, carried={info['carried']}, deposited={info['deposited']}")
                    paused = True
            # don't try to catch up after a slow step
            deadline = max(deadline + sim.control_dt, time.perf_counter())
            time.sleep(max(0.0, deadline - time.perf_counter()))
            viewer.sync()


if __name__ == "__main__":
    main()
