import argparse
import time

import mujoco.viewer
import numpy as np

from simulation.scenario import generate_scenario
from simulation.simulator import Simulator


def main():
    p = argparse.ArgumentParser(description="View a seeded arena layout.")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--edge-margin", type=float, required=True)
    p.add_argument("--spawn-clearance", type=float, required=True)
    p.add_argument("--max-attempts", type=int, required=True)
    args = p.parse_args()

    scenario = generate_scenario(np.random.default_rng(args.seed), args.edge_margin,
                                 args.spawn_clearance, args.max_attempts)
    print(scenario)
    sim = Simulator()
    sim.reset(scenario)
    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        while viewer.is_running():
            viewer.sync()
            time.sleep(sim.model.opt.timestep)


if __name__ == "__main__":
    main()
