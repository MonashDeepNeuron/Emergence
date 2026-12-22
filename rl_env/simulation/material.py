import math
from dataclasses import dataclass

import mujoco
import numpy as np

IDENTITY_QUAT = (1, 0, 0, 0)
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
    settle_hold: float = 0.25  # seconds of calm needed
    settle_timeout: float = 10.0  # seconds
    rgba: tuple = (1.0, 1.0, 0.0, 1.0)  # yellow


def column_positions(config):
    """positions of the regolith stacked in a column"""
    spacing = 2 * config.radius + config.gap
    cells = math.ceil(config.column_radius / spacing)
    positions = []
    layer = 0
    while len(positions) < config.count:
        offset = (layer % 2) * spacing / 2  # shift every second layer
        points = []
        # keep the points inside the circle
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


def carry_slots(chassis_size, config):
    """spots on top of the rover for carried regolith"""
    spacing = 2 * config.radius + config.gap
    # 13 x 8 slots by default
    count_x = int((chassis_size[0] + config.gap) // spacing)
    count_y = int((chassis_size[1] + config.gap) // spacing)
    height = chassis_size[2] / 2 + config.radius + config.gap
    slots = []
    for i in range(count_x):
        for j in range(count_y):
            x = (i - (count_x - 1) / 2) * spacing
            y = (j - (count_y - 1) / 2) * spacing
            slots.append((x, y, height))
    slots.sort(key=lambda slot: math.hypot(slot[0], slot[1]))  # fill from the middle
    return np.asarray(slots)


def add_material(spec, config):
    for i, pos in enumerate(column_positions(config)):
        body = spec.worldbody.add_body(name=f"material_{i}", pos=pos)
        body.add_freejoint(name=f"material_{i}_free")
        geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[config.radius, 0, 0],
                             density=config.density, condim=6, friction=config.friction,
                             solref=config.solref, rgba=config.rgba)
        geom.solimp[:3] = config.solimp
        # holds it on the rover when carried
        spec.add_equality(name=f"material_{i}_carry", type=mujoco.mjtEq.mjEQ_CONNECT,
                          objtype=mujoco.mjtObj.mjOBJ_BODY, name1="agent",
                          name2=f"material_{i}", active=False)


class Material:
    def __init__(self, model, data, config):
        self.model = model
        self.data = data
        self.config = config
        self.column = column_positions(config)
        joints = [model.joint(f"material_{i}_free") for i in range(config.count)]
        self.qpos_starts = np.array([joint.qposadr[0] for joint in joints])
        self.dof_starts = np.array([joint.dofadr[0] for joint in joints])
        # qpos and qvel indices of each piece of regolith
        self.position_ids = np.array([[start, start + 1, start + 2] for start in self.qpos_starts])
        self.linear_ids = np.array([[start, start + 1, start + 2] for start in self.dof_starts])
        self.angular_ids = np.array([[start + 3, start + 4, start + 5] for start in self.dof_starts])
        self.carry_eq_ids = np.array([model.equality(f"material_{i}_carry").id for i in range(config.count)])

    def _move_material(self, index, pos, keep_rotation=False):
        """move one piece and stop it"""
        qpos = self.qpos_starts[index]
        dof = self.dof_starts[index]
        self.data.qpos[qpos:qpos + 3] = pos
        if not keep_rotation:
            self.data.qpos[qpos + 3:qpos + 7] = IDENTITY_QUAT
        self.data.qvel[dof:dof + 6] = 0

    def place(self, x, y, rng):
        jitter = rng.uniform(-self.config.jitter, self.config.jitter, self.column.shape)
        for i, pos in enumerate(self.column + [x, y, 0] + jitter):
            self._move_material(i, pos)

    def positions(self):
        return self.data.qpos[self.position_ids]

    def carried(self):
        return self.data.eq_active[self.carry_eq_ids].astype(bool)

    def carried_count(self):
        return int(np.count_nonzero(self.carried()))

    def load(self, indices, pos, rotation, slots):
        """put pieces in the carry slots"""
        for i, slot in zip(indices, slots):
            self._move_material(i, pos + rotation @ slot, keep_rotation=True)
            carry = self.carry_eq_ids[i]
            self.model.eq_data[carry, :6] = [slot[0], slot[1], slot[2], 0, 0, 0]  # slot position on the robot
            self.data.eq_active[carry] = 1

    def unload(self, centre):
        """drop the load in a column"""
        carried = self.carried()
        positions = self.positions()
        # find what is already under the dump point
        from_centre = np.linalg.norm(positions[:, :2] - centre, axis=1)
        below = ~carried & (from_centre < self.config.column_radius + self.config.radius)
        # top of the regolith already there
        base = 0.0
        if below.any():
            base = max(base, np.max(positions[below, 2] + self.config.radius))
        for i, pos in zip(np.flatnonzero(carried), self.column + [centre[0], centre[1], base]):
            self._move_material(i, pos)
        self.data.eq_active[self.carry_eq_ids[carried]] = 0

    def inside(self, footprints):
        positions = self.positions()
        inside = np.zeros(self.config.count, dtype=bool)
        for x, y, half_x, half_y in footprints:
            inside |= (np.abs(positions[:, 0] - x) <= half_x) & (np.abs(positions[:, 1] - y) <= half_y)
        return inside

    def speeds(self):
        linear = self.data.qvel[self.linear_ids]
        angular = self.data.qvel[self.angular_ids]
        # Linear + rolling speed
        return np.linalg.norm(linear, axis=1) + self.config.radius * np.linalg.norm(angular, axis=1)

    def residual_speed(self):
        return float(np.max(self.speeds()))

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
