from pathlib import Path

import mujoco

from simulation.robot import Robot, RobotConfig, add_robot
from simulation.scenario import ARENA_SIZE

WORLD_XML = Path(__file__).resolve().parent.parent / "assets" / "world.xml"


class Simulator:
    def __init__(self, robot_config=None, frame_skip=25):
        self.frame_skip = frame_skip
        if robot_config is None:
            robot_config = RobotConfig()
        spec = mujoco.MjSpec.from_file(str(WORLD_XML))
        ground = spec.geom("ground")
        ground.size = [ARENA_SIZE / 2, ARENA_SIZE / 2, ground.size[2]]
        add_robot(spec, robot_config)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.robot = Robot(self.model, self.data, robot_config)

    @property
    def control_dt(self):
        return self.frame_skip * self.model.opt.timestep

    def reset(self, scenario):
        mujoco.mj_resetData(self.model, self.data)
        self.robot.place(scenario.agent_x, scenario.agent_y, scenario.agent_yaw)
        mujoco.mj_forward(self.model, self.data)

    def step(self, action):
        self.robot.drive(action)
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        # update positions after the last step
        mujoco.mj_forward(self.model, self.data)
