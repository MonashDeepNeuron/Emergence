import math
from dataclasses import dataclass

import numpy as np

ARENA_SIZE = 6.0
ARENA_DIAGONAL = ARENA_SIZE * math.sqrt(2)


@dataclass(frozen=True)
class Scenario:
    agent_x: float
    agent_y: float
    agent_yaw: float
    pile_x: float
    pile_y: float


def outside_arena(points):
    return np.any(np.abs(points) > ARENA_SIZE / 2, axis=-1)


def generate_scenario(rng, edge_margin, spawn_clearance, max_attempts):
    bound = ARENA_SIZE / 2 - edge_margin  # Max x and y for spawning

    pile_x, pile_y = rng.uniform(-bound, bound, size=2)
    for _ in range(max_attempts):
        agent_x, agent_y = rng.uniform(-bound, bound, size=2)
        if math.hypot(agent_x - pile_x, agent_y - pile_y) >= spawn_clearance:
            agent_yaw = rng.uniform(-math.pi, math.pi)
            return Scenario(float(agent_x), float(agent_y), float(agent_yaw),
                            float(pile_x), float(pile_y))

    raise RuntimeError(f"no agent start {spawn_clearance} m from the pile found in {max_attempts} attempts")
