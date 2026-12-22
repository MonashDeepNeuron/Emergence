import argparse
import time

import mujoco.viewer

from envs.env import EmergenceEnv, TaskConfig

CAMERA_DISTANCE = 3.0
CAMERA_ELEVATION = -45


def follow_robot(viewer, robot):
    with viewer.lock():
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = robot.body_id
        viewer.cam.distance = CAMERA_DISTANCE
        viewer.cam.elevation = CAMERA_ELEVATION


def main():
    p = argparse.ArgumentParser(description="View a seeded arena layout.")
    defaults = TaskConfig()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--edge-margin", type=float, default=defaults.edge_margin)
    p.add_argument("--spawn-clearance", type=float, default=defaults.spawn_clearance)
    p.add_argument("--max-attempts", type=int, default=defaults.max_attempts)
    p.add_argument("--no-settle", action="store_true",
                   help="Watch the initial material column fall")
    args = p.parse_args()

    config = TaskConfig(edge_margin=args.edge_margin, spawn_clearance=args.spawn_clearance,
                        max_attempts=args.max_attempts)
    with EmergenceEnv(task_config=config) as env:
        _, info = env.reset(seed=args.seed, options={"settle": not args.no_settle})
        print(info)
        view(env.sim, args.no_settle)


def view(sim, animate):
    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        follow_robot(viewer, sim.robot)
        while viewer.is_running():
            started = time.perf_counter()
            # keep stepping to show the pile fall
            if animate:
                with viewer.lock():
                    sim.step([0, 0])
            viewer.sync()
            time.sleep(max(0, sim.control_dt - (time.perf_counter() - started)))


if __name__ == "__main__":
    main()
