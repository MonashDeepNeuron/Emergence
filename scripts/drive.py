import argparse
import time
from queue import SimpleQueue

import glfw
import mujoco.viewer
import numpy as np

from simulation.scenario import generate_scenario
from simulation.simulator import Simulator

COMMAND_STEP = 0.1
EDGE_MARGIN = 0.3
SPAWN_CLEARANCE = 0.5
MAX_ATTEMPTS = 1000


def reset(sim, seed):
    scenario = generate_scenario(np.random.default_rng(seed), EDGE_MARGIN, SPAWN_CLEARANCE,
                                 MAX_ATTEMPTS)
    sim.reset(scenario)
    print(f"Seed {seed}: {scenario}")


def main():
    p = argparse.ArgumentParser(description="Drive the stand-in with the arrow keys.")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    seed = args.seed
    sim = Simulator()
    keys = SimpleQueue()
    forward = 0.0
    turn = 0.0
    paused = False
    reset(sim, seed)
    print("Arrows: throttle/steering; Enter: stop; Space: pause; Backspace: replay; Insert: next seed")
    with mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=keys.put) as viewer:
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
                        reset(sim, seed)
                        forward = 0.0
                        turn = 0.0
                        paused = False
                if not paused:
                    sim.step([forward - turn, forward + turn])
            viewer.sync()
            time.sleep(max(0, sim.control_dt - (time.perf_counter() - started)))


if __name__ == "__main__":
    main()
