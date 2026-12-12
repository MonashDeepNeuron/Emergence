import math
from pathlib import Path

import mujoco
import numpy as np

from simulation.material import Material, MaterialConfig, add_material, carry_slots
from simulation.robot import Robot, RobotConfig, add_robot
from simulation.scenario import ARENA_SIZE, BASE_NAMES, PAD_NAME, ROAD_NAMES

WORLD_XML = Path(__file__).resolve().parent.parent / "assets" / "world.xml"
TARGET_NAMES = BASE_NAMES + [PAD_NAME] + ROAD_NAMES
DECAL_HEIGHT = 0.002  # Just above the floor
DECAL_HALF_THICKNESS = 0.001


class Simulator:
    def __init__(self, robot_config=None, material_config=None, frame_skip=25, sleep_tolerance=0.01):
        self.frame_skip = frame_skip
        if robot_config is None:
            robot_config = RobotConfig()
        if material_config is None:
            material_config = MaterialConfig()
        spec = mujoco.MjSpec.from_file(str(WORLD_XML))
        floor = spec.geom("floor")
        floor.size = [ARENA_SIZE / 2, ARENA_SIZE / 2, floor.size[2]]
        # stops the targets flickering in the viewer
        spec.stat.extent = ARENA_SIZE
        marker = spec.find_default("marker")
        road = spec.find_default("road")
        for name in TARGET_NAMES:
            default = marker
            if name in ROAD_NAMES:
                default = road
            spec.worldbody.add_geom(default, name=name, type=mujoco.mjtGeom.mjGEOM_BOX,
                                    pos=[0, 0, DECAL_HEIGHT],
                                    size=[DECAL_HALF_THICKNESS, DECAL_HALF_THICKNESS, DECAL_HALF_THICKNESS])
        add_robot(spec, robot_config)
        add_material(spec, material_config)
        # let resting regolith sleep
        if sleep_tolerance is not None:
            spec.option.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
            spec.option.sleep_tolerance = sleep_tolerance
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.target_geom_ids = {name: self.model.geom(name).id for name in TARGET_NAMES}
        self.robot = Robot(self.model, self.data, robot_config)
        self.material = Material(self.model, self.data, material_config)
        self.carry_slots = carry_slots(robot_config.chassis_size, material_config)
        # dump point is behind the caster
        behind = robot_config.chassis_size[0] / 2 + robot_config.caster_radius + material_config.column_radius + material_config.gap
        self.dump_offset = np.array([-behind, 0.0, 0.0])

    @property
    def control_dt(self):
        return self.frame_skip * self.model.opt.timestep

    def reset(self, scenario, rng, settle=True):
        # targets have to be placed before mj_resetData when sleeping is on
        for name, geom in self.target_geom_ids.items():
            if name in scenario.targets:
                x, y, half_x, half_y = scenario.targets[name]
                self.model.geom_pos[geom] = x, y, DECAL_HEIGHT
                self.model.geom_size[geom] = half_x, half_y, DECAL_HALF_THICKNESS
            else:
                # hide the unused ones
                self.model.geom_size[geom] = 0
        mujoco.mj_resetData(self.model, self.data)
        self.robot.place(scenario.agent_x, scenario.agent_y, scenario.agent_yaw)
        self.material.place(scenario.pile_x, scenario.pile_y, rng)
        mujoco.mj_forward(self.model, self.data)
        elapsed = 0.0
        calm_time = 0.0
        config = self.material.config
        if settle:
            for _ in range(math.ceil(config.settle_timeout / self.control_dt)):
                self.step([0, 0])
                elapsed += self.control_dt
                calm = self.material.residual_speed() < config.settle_speed
                if calm:
                    calm_time += self.control_dt
                else:
                    calm_time = 0.0
                if calm_time >= config.settle_hold:
                    break
        self.data.time = 0.0  # don't count the settling time
        return {"settled": calm_time >= config.settle_hold, "settle_time": elapsed,
                "residual_speed": self.material.residual_speed()}

    def carry(self, dist, allowed=None):
        """pick up the nearest loose regolith"""
        carried = self.material.carried()
        pos = self.robot.position()
        dists = np.linalg.norm(self.material.positions()[:, :2] - pos[:2], axis=1)
        can_load = ~carried & (dists <= dist)
        if allowed is not None:
            can_load = can_load & allowed
        reachable = list(np.flatnonzero(can_load))
        reachable.sort(key=lambda index: dists[index])  # nearest first
        free_slots = self.carry_slots[self.material.carried_count():]
        self.material.load(reachable[:len(free_slots)], pos, self.robot.rotation(),
                           free_slots)

    def dump_point(self):
        """spot behind the rover where the load drops"""
        return (self.robot.position() + self.robot.rotation() @ self.dump_offset)[:2]

    def deposit(self):
        self.material.unload(self.dump_point())

    def step(self, action):
        """drive for one control step"""
        self.robot.drive(action)
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        # update positions after the last step
        mujoco.mj_forward(self.model, self.data)
