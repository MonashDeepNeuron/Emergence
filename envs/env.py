import math
from dataclasses import asdict, dataclass

import gymnasium as gym
import numpy as np

from simulation.scenario import ARENA_DIAGONAL, ARENA_SIZE, generate_scenario, outside_arena
from simulation.simulator import Simulator
from simulation.task import Task

OBSERVATION_SIZE = 25
FAILURES = ("tipped", "out_of_bounds")
CARRY = 2
DEPOSIT = 3


@dataclass(frozen=True)
class TaskConfig:
    edge_margin: float = 0.3  # metres from the arena edge
    spawn_clearance: float = 0.5  # metres between things at the start
    max_attempts: int = 1000
    carry_distance: float = 0.2  # Metres
    carry_anywhere: bool = False
    deposit_anywhere: bool = False
    deposit_margin: float = 0.08  # Metres inside the target
    deposit_share: float = 0.8  # share of regolith needed for success
    deposit_bonus: float = 1.0
    failure_penalty: float = 1.0
    approach_potential: float = 0.125  # reward for getting close to the pile
    haul_margin: float = 0.5  # Metres
    carried_potential: float = 0.25
    placed_potential: float = 0.5
    discount: float = 1.0
    tilt_limit: float = math.pi / 3  # 60 deg
    episode_time: float = 90.0  # seconds
    obs_clip: float = 5.0


def _rect_distances(point, rects):
    """distance from a point to each rectangle"""
    gaps = np.abs(point - rects[:, :2]) - rects[:, 2:]
    return np.linalg.norm(np.maximum(gaps, 0), axis=1), gaps


def _nearest_edge(point, footprints):
    """closest point on the edge of a target"""
    outside, gaps = _rect_distances(point, footprints)
    dists = outside + np.minimum(gaps.max(axis=1), 0)  # Negative inside a target
    nearest = np.argmin(dists)
    centre = footprints[nearest, :2]
    half = footprints[nearest, 2:]
    edge = np.clip(point, centre - half, centre + half)
    if dists[nearest] < 0:
        # closest edge when inside the target
        axis = np.argmax(gaps[nearest])
        if point[axis] >= centre[axis]:
            edge[axis] = centre[axis] + half[axis]
        else:
            edge[axis] = centre[axis] - half[axis]
    return edge, dists[nearest]


def _to_arena_edge(point):
    """vector from a point to the nearest arena wall"""
    edge_point = point.copy()
    axis = np.argmax(np.abs(point))
    if point[axis] >= 0:
        edge_point[axis] = ARENA_SIZE / 2
    else:
        edge_point[axis] = -ARENA_SIZE / 2
    return edge_point - point


class EmergenceEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, task_config=None, robot_config=None, material_config=None, frame_skip=25,
                 sleep_tolerance=0.01):
        if task_config is None:
            task_config = TaskConfig()
        self.config = task_config
        self.sim = Simulator(robot_config=robot_config, material_config=material_config,
                             frame_skip=frame_skip, sleep_tolerance=sleep_tolerance)
        self.task = Task(self.sim.material)
        clip = self.config.obs_clip
        # left wheel, right wheel, carry, deposit
        self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-clip, clip, (OBSERVATION_SIZE,), dtype=np.float32)
        self.max_steps = math.ceil(self.config.episode_time / self.sim.control_dt)
        self.prev_action = np.zeros(self.action_space.shape, dtype=np.float32)
        self.steps = 0

    def _vector_obs(self, vector, dist=None):
        """x, y and length of a vector in the rover frame"""
        yaw = self.sim.robot.yaw()
        c = math.cos(yaw)
        s = math.sin(yaw)
        to_heading_frame = np.array([[c, s], [-s, c]])  # world to rover frame
        if dist is None:
            dist = np.linalg.norm(vector)
        in_rover_frame = to_heading_frame @ vector
        return [in_rover_frame[0] / ARENA_DIAGONAL, in_rover_frame[1] / ARENA_DIAGONAL, dist / ARENA_DIAGONAL]

    def _observation(self):
        robot = self.sim.robot
        material = self.sim.material
        max_speed = robot.config.wheel_radius * robot.config.max_wheel_speed
        max_yaw_rate = 2 * max_speed / robot.config.track_width  # spinning on the spot
        # Hide the regolith when the rover is full
        has_room = material.carried_count() < len(self.sim.carry_slots)
        materials = material.positions()[self.task.remaining & has_room, :2] - robot.position()[:2]
        centre_of_materials = np.zeros(2)
        nearest_material = np.zeros(2)
        if len(materials):
            centre_of_materials = materials.mean(axis=0)
            nearest_material = materials[np.argmin(np.linalg.norm(materials, axis=1))]
        dump_point = self.sim.dump_point()
        edge, edge_distance = _nearest_edge(dump_point, self.footprints)
        obs = np.concatenate((robot.linear_velocity_body() / max_speed,
                              [robot.angular_velocity_body()[2] / max_yaw_rate],
                              robot.gravity_body(),
                              self._vector_obs(centre_of_materials),
                              self.prev_action,
                              [material.carried_count() / material.config.count],
                              self._vector_obs(edge - dump_point, edge_distance),
                              [self.task.progress()],
                              self._vector_obs(nearest_material),
                              self._vector_obs(_to_arena_edge(robot.position()[:2]))))
        clip = self.config.obs_clip
        return np.clip(obs, -clip, clip).astype(np.float32)

    def _deposit_zone_distance(self, point):
        dists, _ = _rect_distances(point, self.deposit_zones)
        return np.min(dists)

    def _potentials(self):
        config = self.config
        count = self.sim.material.config.count
        carried = np.count_nonzero(self.task.states["carried"])
        materials_left = self.sim.material.positions()[self.task.remaining, :2]
        dists = np.linalg.norm(materials_left - self.sim.robot.position()[:2], axis=1)
        free_share = 1 - carried / len(self.sim.carry_slots)
        closeness = np.sum(1 - free_share * dists / ARENA_DIAGONAL)
        to_zone = self._deposit_zone_distance(self.sim.dump_point())
        trip_done = max(1 - to_zone / self.trip_length, 0)
        return {"reach": config.approach_potential * closeness / count,
                "carried": config.carried_potential * carried / count,
                "haul": config.approach_potential * trip_done * carried / count,
                "placed": config.placed_potential * np.count_nonzero(self.task.placed) / count}

    def _distance_to_pile(self):
        return float(np.linalg.norm(self.sim.robot.position()[:2] - self.pile))

    def _info(self, outcome, reward_terms):
        task_counts = self.task.counts()
        return {"outcome": outcome, "is_success": outcome == "success",
                "reward_terms": reward_terms, "distance_to_pile": self._distance_to_pile(),
                "wheel_speeds": self.sim.robot.wheel_speeds(),
                "carried": self.sim.material.carried_count(),
                "deposited": task_counts["deposited"], "task": task_counts,
                "progress": self.task.progress()}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.scenario = generate_scenario(self.np_random, self.config.edge_margin,
                                          self.config.spawn_clearance, self.config.max_attempts)
        self.pile = np.array([self.scenario.pile_x, self.scenario.pile_y])
        self.footprints = np.array(list(self.scenario.targets.values()))
        margin = self.config.deposit_margin
        # targets shrunk by the margin
        self.deposit_zones = self.footprints - [0, 0, margin, margin]
        self.trip_length = self._deposit_zone_distance(self.pile) + self.config.haul_margin
        settle = True
        if options is not None and "settle" in options:
            settle = options["settle"]
        settle_info = self.sim.reset(self.scenario, self.np_random, settle=settle)
        self.steps = 0
        self.prev_action[:] = 0
        self.task.reset(self.footprints)
        obs = self._observation()
        self.potentials = self._potentials()
        # no reward on the first step
        reward_terms = {"deposit": 0.0, "failure": 0.0}
        for name in self.potentials:
            reward_terms[name] = 0.0
        info = self._info(None, reward_terms)
        info.update(scenario=asdict(self.scenario), settle=settle_info,
                    pile=self.sim.material.stats(self.scenario, self.config.spawn_clearance))
        return obs, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        self.prev_action = np.clip(action, -1, 1).astype(np.float32)
        # carry before deposit
        if self.prev_action[CARRY] > 0:
            allowed = None
            if not self.config.carry_anywhere:
                allowed = ~self.sim.material.inside(self.footprints)
            self.sim.carry(self.config.carry_distance, allowed)
        if self.prev_action[DEPOSIT] > 0:
            # only dump over a target
            over_zone = self._deposit_zone_distance(self.sim.dump_point()) == 0
            if self.config.deposit_anywhere or over_zone:
                self.sim.deposit()
        self.sim.step(self.prev_action[:2])
        self.task.update()
        self.steps += 1
        obs = self._observation()
        outcome = None
        if self.sim.robot.upright() < math.cos(self.config.tilt_limit):
            outcome = "tipped"
        elif outside_arena(self.sim.robot.position()[:2]):
            outcome = "out_of_bounds"
        elif self.task.progress() >= self.config.deposit_share:
            outcome = "success"
        terminated = outcome is not None
        truncated = not terminated and self.steps >= self.max_steps
        if truncated:
            outcome = "timeout"
        # No potential after a terminal state
        if terminated:
            potentials = {}
            for name in self.potentials:
                potentials[name] = 0.0
        else:
            potentials = self._potentials()
        reward_terms = {"deposit": 0.0, "failure": 0.0}
        if outcome == "success":
            reward_terms["deposit"] = self.config.deposit_bonus
        if outcome in FAILURES:
            reward_terms["failure"] = -self.config.failure_penalty
        # reward is the change in each potential
        for name in potentials:
            change = self.config.discount * potentials[name] - self.potentials[name]
            reward_terms[name] = float(change)
        self.potentials = potentials
        reward = float(sum(reward_terms.values()))
        return obs, reward, terminated, truncated, self._info(outcome, reward_terms)
