import math
from dataclasses import dataclass

import mujoco
import numpy as np

PILE_HEIGHT_PERCENTILE = 95  # pile height ignores the top 5%


@dataclass(frozen=True)
class MaterialConfig:
    count: int = 125
    radius: float = 0.01  # metres
    density: float = 3000.0  # kg/m3
    friction: tuple = (1.2, 0.5, 0.5)  # sliding, torsional, rolling
    solref: tuple = (0.02, 1.0)  # time constant, damping ratio
    solimp: tuple = (0.9, 0.95, 0.001)
    column_radius: float = 0.06  # metres
    gap: float = 0.002  # Metres
    jitter: float = 0.00025
    settle_speed: float = 0.01  # Metres per second
    settle_hold: float = 0.25
    settle_timeout: float = 3.0  # seconds
    rgba: tuple = (1.0, 1.0, 0.0, 1.0)


def column_positions(config):
    spacing = 2 * config.radius + config.gap
    cells = math.ceil(config.column_radius / spacing)
    positions = []
    layer = 0
    while len(positions) < config.count:
        offset = (layer % 2) * spacing / 2  # shift every second layer
        points = []
        for x in range(-cells, cells + 1):
            for y in range(-cells, cells + 1):
                point = (x * spacing + offset, y * spacing + offset)
                if math.hypot(point[0], point[1]) <= config.column_radius - config.radius:
                    points.append(point)
        if not points:
            raise ValueError("column_radius leaves an empty layer")
        points.sort(key=lambda point: math.hypot(point[0], point[1]))  # centre first
        for x, y in points:
            positions.append((x, y, config.radius + config.gap + layer * spacing))
            if len(positions) == config.count:
                break
        layer += 1
    return np.asarray(positions)


def add_material(spec, config):
    for i, pos in enumerate(column_positions(config)):
        body = spec.worldbody.add_body(name=f"material_{i}", pos=pos)
        body.add_freejoint(name=f"material_{i}_free")
        geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[config.radius, 0, 0],
                             density=config.density, condim=6, friction=config.friction,
                             solref=config.solref, rgba=config.rgba)
        geom.solimp[:3] = config.solimp


class Material:
    def __init__(self, model, data, config):
        self.model = model
        self.data = data
        self.config = config
        self.column = column_positions(config)
        joints = [model.joint(f"material_{i}_free") for i in range(config.count)]
        self.qpos_starts = np.array([joint.qposadr[0] for joint in joints])
        self.dof_starts = np.array([joint.dofadr[0] for joint in joints])
        self.position_ids = np.array([[start, start + 1, start + 2] for start in self.qpos_starts])
        self.linear_ids = np.array([[start, start + 1, start + 2] for start in self.dof_starts])
        self.angular_ids = np.array([[start + 3, start + 4, start + 5] for start in self.dof_starts])

    def place(self, x, y, rng):
        jitter = rng.uniform(-self.config.jitter, self.config.jitter, self.column.shape)
        for start, pos in zip(self.qpos_starts, self.column + [x, y, 0] + jitter):
            self.data.qpos[start:start + 7] = [pos[0], pos[1], pos[2], 1, 0, 0, 0]

    def positions(self):
        return self.data.qpos[self.position_ids]

    def residual_speed(self):
        linear = self.data.qvel[self.linear_ids]
        angular = self.data.qvel[self.angular_ids]
        spin_speeds = self.config.radius * np.linalg.norm(angular, axis=1)  # rolling speed
        return float(np.max(np.linalg.norm(linear, axis=1) + spin_speeds))

    def stats(self, scenario, spawn_clearance):
        """height and spread of the pile"""
        positions = self.positions()
        from_pile = np.linalg.norm(positions[:, :2] - [scenario.pile_x, scenario.pile_y], axis=1)
        from_robot = np.linalg.norm(positions[:, :2] - [scenario.agent_x, scenario.agent_y], axis=1)
        tops = positions[:, 2] + self.config.radius
        return {"height": float(np.percentile(tops, PILE_HEIGHT_PERCENTILE)),
                "spread_radius": float(np.max(from_pile) + self.config.radius),
                "residual_speed": self.residual_speed(),
                "materials_near_spawn": int(np.count_nonzero(from_robot < spawn_clearance))}
