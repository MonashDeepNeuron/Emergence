import math
from dataclasses import asdict, dataclass

import gymnasium as gym
import numpy as np

from simulation.scenario import ARENA_DIAGONAL, generate_scenario, outside_arena
from simulation.simulator import Simulator

OBSERVATION_SIZE = 14
FAILURES = ("tipped", "out_of_bounds")
CARRY = 2


@dataclass(frozen=True)
class TaskConfig:
    edge_margin: float = 0.3  # metres from the arena edge
    spawn_clearance: float = 0.5  # metres between things at the start
    max_attempts: int = 1000
    reach_distance: float = 0.2
    reach_bonus: float = 1.0
    carry_distance: float = 0.2  # Metres
    failure_penalty: float = 1.0
    tilt_limit: float = math.pi / 3  # 60 deg
    episode_time: float = 90.0  # seconds
    obs_clip: float = 5.0


class EmergenceEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, task_config=None, robot_config=None, material_config=None, frame_skip=25):
        if task_config is None:
            task_config = TaskConfig()
        self.config = task_config
        self.sim = Simulator(robot_config=robot_config, material_config=material_config,
                             frame_skip=frame_skip)
        clip = self.config.obs_clip
        self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-clip, clip, (OBSERVATION_SIZE,), dtype=np.float32)
        self.max_steps = math.ceil(self.config.episode_time / self.sim.control_dt)
        self.prev_action = np.zeros(self.action_space.shape, dtype=np.float32)
        self.steps = 0

    def _vector_obs(self, vector):
        """x, y and length of a vector in the rover frame"""
        yaw = self.sim.robot.yaw()
        c = math.cos(yaw)
        s = math.sin(yaw)
        # rotate into the rover frame
        in_heading_frame = np.array([c * vector[0] + s * vector[1], -s * vector[0] + c * vector[1]])
        return [in_heading_frame[0] / ARENA_DIAGONAL, in_heading_frame[1] / ARENA_DIAGONAL, np.linalg.norm(vector) / ARENA_DIAGONAL]

    def _observation(self):
        robot = self.sim.robot
        material = self.sim.material
        max_speed = robot.config.wheel_radius * robot.config.max_wheel_speed
        max_yaw_rate = 2 * max_speed / robot.config.track_width  # spinning on the spot
        obs = np.concatenate((robot.linear_velocity_body() / max_speed,
                              [robot.angular_velocity_body()[2] / max_yaw_rate],
                              robot.gravity_body(),
                              self._vector_obs(self.pile - robot.position()[:2]),
                              self.prev_action,
                              [material.carried_count() / material.config.count]))
        clip = self.config.obs_clip
        return np.clip(obs, -clip, clip).astype(np.float32)

    def _distance_to_pile(self):
        return float(np.linalg.norm(self.sim.robot.position()[:2] - self.pile))

    def _info(self, outcome, reward_terms):
        return {"outcome": outcome, "is_success": outcome == "success",
                "reward_terms": reward_terms, "distance_to_pile": self._distance_to_pile(),
                "wheel_speeds": self.sim.robot.wheel_speeds(),
                "carried": self.sim.material.carried_count()}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.scenario = generate_scenario(self.np_random, self.config.edge_margin,
                                          self.config.spawn_clearance, self.config.max_attempts)
        self.pile = np.array([self.scenario.pile_x, self.scenario.pile_y])
        settle = True
        if options is not None and "settle" in options:
            settle = options["settle"]
        settle_info = self.sim.reset(self.scenario, self.np_random, settle=settle)
        self.steps = 0
        self.prev_action[:] = 0
        obs = self._observation()
        info = self._info(None, {"reach": 0.0, "failure": 0.0})
        info.update(scenario=asdict(self.scenario), settle=settle_info,
                    pile=self.sim.material.stats(self.scenario, self.config.spawn_clearance))
        return obs, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        self.prev_action = np.clip(action, -1, 1).astype(np.float32)
        # carry before deposit
        if self.prev_action[CARRY] > 0:
            self.sim.carry(self.config.carry_distance)
        self.sim.step(self.prev_action[:2])
        self.steps += 1
        obs = self._observation()
        outcome = None
        if self.sim.robot.upright() < math.cos(self.config.tilt_limit):
            outcome = "tipped"
        elif outside_arena(self.sim.robot.position()[:2]):
            outcome = "out_of_bounds"
        elif self._distance_to_pile() <= self.config.reach_distance:
            outcome = "success"
        terminated = outcome is not None
        truncated = not terminated and self.steps >= self.max_steps
        if truncated:
            outcome = "timeout"
        reward_terms = {"reach": 0.0, "failure": 0.0}
        if outcome == "success":
            reward_terms["reach"] = self.config.reach_bonus
        if outcome in FAILURES:
            reward_terms["failure"] = -self.config.failure_penalty
        reward = float(sum(reward_terms.values()))
        return obs, reward, terminated, truncated, self._info(outcome, reward_terms)
