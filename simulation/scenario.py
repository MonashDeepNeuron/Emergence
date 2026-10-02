import math
from dataclasses import dataclass, field

import numpy as np

ARENA_SIZE = 10.0  # metres
ARENA_DIAGONAL = ARENA_SIZE * math.sqrt(2)


@dataclass(frozen=True)
class Scenario:
    agent_x: float
    agent_y: float
    agent_yaw: float
    pile_x: float
    pile_y: float
    targets: dict = field(default_factory=dict)


def outside_arena(points):
    return np.any(np.abs(points) > ARENA_SIZE / 2, axis=-1)


def _rect_gap(rect, other):
    x, y, half_x, half_y = rect
    other_x, other_y, other_half_x, other_half_y = other
    gap_x = max(abs(x - other_x) - half_x - other_half_x, 0)
    gap_y = max(abs(y - other_y) - half_y - other_half_y, 0)
    return math.hypot(gap_x, gap_y)  # 0 if they overlap


def _clear_of_targets(x, y, placed, target_sizes, clearance):
    for name in placed:
        rect = (placed[name][0], placed[name][1], target_sizes[name][0], target_sizes[name][1])
        if _rect_gap((x, y, 0, 0), rect) < clearance:
            return False
    return True


def generate_scenario(rng, edge_margin, spawn_clearance, max_attempts, target_sizes):
    bound = ARENA_SIZE / 2 - edge_margin  # Max x and y for spawning

    placed = {}
    for name, (half_x, half_y) in target_sizes.items():
        if half_x > bound or half_y > bound:
            raise ValueError(f"{name} does not fit in a {ARENA_SIZE} m arena")
        found = False
        for _ in range(max_attempts):
            x, y = rng.uniform((-bound + half_x, -bound + half_y),
                               (bound - half_x, bound - half_y))
            clear = True
            for other in placed:
                other_rect = (placed[other][0], placed[other][1], target_sizes[other][0], target_sizes[other][1])
                if _rect_gap((x, y, half_x, half_y), other_rect) < spawn_clearance:
                    clear = False
            if clear:
                placed[name] = (float(x), float(y))
                found = True
                break
        if not found:
            raise RuntimeError(f"no spot for {name} {spawn_clearance} m from the other targets found in {max_attempts} attempts")

    found = False
    for _ in range(max_attempts):
        pile_x, pile_y = rng.uniform(-bound, bound, size=2)
        if _clear_of_targets(pile_x, pile_y, placed, target_sizes, spawn_clearance):
            found = True
            break
    if not found:
        raise RuntimeError(f"no pile spot {spawn_clearance} m from the targets found in {max_attempts} attempts")

    for _ in range(max_attempts):
        agent_x, agent_y = rng.uniform(-bound, bound, size=2)
        far_from_pile = math.hypot(agent_x - pile_x, agent_y - pile_y) >= spawn_clearance
        if far_from_pile and _clear_of_targets(agent_x, agent_y, placed, target_sizes, spawn_clearance):
            agent_yaw = rng.uniform(-math.pi, math.pi)
            return Scenario(float(agent_x), float(agent_y), float(agent_yaw),
                            float(pile_x), float(pile_y), placed)

    raise RuntimeError(f"no agent start {spawn_clearance} m from the pile and targets found in {max_attempts} attempts")
