import math
from dataclasses import dataclass, field

import numpy as np

ARENA_SIZE = 10.0  # metres
ARENA_DIAGONAL = ARENA_SIZE * math.sqrt(2)
MAIN_BASE_HALF = 1.1  # Half sizes (metres)
BASE_HALVES = (0.65, 0.6)
PAD_HALF = 0.65
ROAD_HALF_WIDTH = 0.15
BASE_COUNT = (2, 4)  # Min and max number of bases
LAYOUTS = ("main_road", "hub", "tree")  # how the bases are joined up
DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))  # +x, -x, +y, -y
BASE_NAMES = [f"base_{i}" for i in range(BASE_COUNT[1])]
PAD_NAME = "landing_pad"
ROAD_NAMES = [f"road_{i}" for i in range(2 * BASE_COUNT[1])]  # Up to two roads per base


@dataclass(frozen=True)
class Scenario:
    agent_x: float
    agent_y: float
    agent_yaw: float
    pile_x: float
    pile_y: float
    targets: dict = field(default_factory=dict)  # name -> (x, y, half_x, half_y)
    layout: str = ""


def outside_arena(points):
    return np.any(np.abs(points) > ARENA_SIZE / 2, axis=-1)


def _rect_gap(rect, other):
    x, y, half_x, half_y = rect
    other_x, other_y, other_half_x, other_half_y = other
    gap_x = max(abs(x - other_x) - half_x - other_half_x, 0)
    gap_y = max(abs(y - other_y) - half_y - other_half_y, 0)
    return math.hypot(gap_x, gap_y)  # 0 if they overlap


def _road_rect(start, direction, length):
    """rectangle for a road from start along direction"""
    x, y = start
    dx, dy = direction
    if dx != 0:
        half_x = length / 2
        half_y = ROAD_HALF_WIDTH
    else:
        half_x = ROAD_HALF_WIDTH
        half_y = length / 2
    return x + dx * length / 2, y + dy * length / 2, half_x, half_y


def _square_beyond(start, direction, length, half_size):
    """square at the far end of a road"""
    reach = length + half_size
    return start[0] + direction[0] * reach, start[1] + direction[1] * reach, half_size, half_size


def _edge_point(rect, direction, offset=0.0):
    """point on one side of a rectangle"""
    x, y, half_x, half_y = rect
    dx, dy = direction
    edge_x = x + dx * half_x
    edge_y = y + dy * half_y
    if dy != 0:
        edge_x += offset
    if dx != 0:
        edge_y += offset
    return edge_x, edge_y


def _room_ahead(point, direction, bound):
    return bound - (point[0] * direction[0] + point[1] * direction[1])


def _unused_road(pieces):
    for name in ROAD_NAMES:
        if name not in pieces:
            return name


def _attach_piece(rng, pieces, links, parent, start, direction, name, half_size,
                  bound, clearance, with_bend):
    """join a base or pad to parent with a road"""
    if with_bend:
        # road with a corner in it
        room = _room_ahead(start, direction, bound)
        if room < clearance:
            return None
        length = rng.uniform(clearance, room)
        road = _unused_road(pieces)
        pieces[road] = _road_rect(start, direction, length)
        links.append((parent, road))
        # turn left or right
        if rng.random() < 0.5:
            turn = (direction[1], direction[0])
        else:
            turn = (-direction[1], -direction[0])
        # start the second road at the end of the first
        to_far_end = (direction[0] + direction[1]) * (length / 2 - ROAD_HALF_WIDTH)
        start = _edge_point(pieces[road], turn, to_far_end)
        parent = road
        direction = turn
    # leave room for the base at the end
    room = _room_ahead(start, direction, bound) - 2 * half_size
    if room < clearance:
        return None
    length = rng.uniform(clearance, room)
    road = _unused_road(pieces)
    pieces[road] = _road_rect(start, direction, length)
    links.append((parent, road))
    pieces[name] = _square_beyond(start, direction, length, half_size)
    links.append((road, name))
    return direction


def _build_layout(rng, layout, others, bound, clearance):
    others = [others[i] for i in rng.permutation(len(others))]
    main = BASE_NAMES[0]
    x, y = rng.uniform(-bound + MAIN_BASE_HALF, bound - MAIN_BASE_HALF, size=2)
    pieces = {main: (x, y, MAIN_BASE_HALF, MAIN_BASE_HALF)}
    links = []
    directions = [DIRECTIONS[i] for i in rng.permutation(len(DIRECTIONS))]

    if layout == "hub":
        # every base joins the main base
        for (name, half_size), direction in zip(others, directions):
            start = _edge_point(pieces[main], direction)
            if not _attach_piece(rng, pieces, links, main, start, direction, name, half_size,
                                 bound, clearance, False):
                return None
    elif layout == "main_road":
        # bases sit along one long road
        direction = directions[0]
        start = _edge_point(pieces[main], direction)
        room = _room_ahead(start, direction, bound)
        if room < clearance:
            return None
        length = rng.uniform(clearance, room)
        main_road = _unused_road(pieces)
        pieces[main_road] = _road_rect(start, direction, length)
        links.append((main, main_road))
        # sometimes put one at the end of the road
        if rng.random() < 0.5:
            name, half_size = others.pop()
            pieces[name] = _square_beyond(start, direction, length, half_size)
            links.append((main_road, name))
        first_side = 1 if rng.random() < 0.5 else -1
        # spread the rest along the road
        stretch = (length - 2 * ROAD_HALF_WIDTH) / max(len(others), 1)
        for i, (name, half_size) in enumerate(others):
            # swap sides each time
            sign = first_side if i % 2 == 0 else -first_side
            side = (sign * direction[1], sign * direction[0])
            offset = -length / 2 + ROAD_HALF_WIDTH + stretch * (i + rng.random())
            start = _edge_point(pieces[main_road], side, offset)
            if not _attach_piece(rng, pieces, links, main_road, start, side, name, half_size,
                                 bound, clearance, False):
                return None
    else:
        # each base joins a random earlier one
        free_sides = {main: directions}
        for name, half_size in others:
            parent = list(free_sides)[rng.integers(len(free_sides))]
            direction = free_sides[parent].pop()
            if not free_sides[parent]:
                del free_sides[parent]
            start = _edge_point(pieces[parent], direction)
            with_bend = rng.random() < 0.5
            arrival = _attach_piece(rng, pieces, links, parent, start, direction, name, half_size,
                                    bound, clearance, with_bend)
            if not arrival:
                return None
            taken = (-arrival[0], -arrival[1])  # side used by the incoming road
            free_sides[name] = []
            for i in rng.permutation(len(DIRECTIONS)):
                if DIRECTIONS[i] != taken:
                    free_sides[name].append(DIRECTIONS[i])
    return pieces, links


def _layout_fits(pieces, links, bound, clearance):
    """check the layout is inside the arena with no overlaps"""
    for x, y, half_x, half_y in pieces.values():
        if abs(x) + half_x > bound or abs(y) + half_y > bound:
            return False
    names = list(pieces)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            joined = (a, b) in links or (b, a) in links
            if not joined and _rect_gap(pieces[a], pieces[b]) < clearance:
                return False
    return True


def _clear_of_targets(x, y, pieces, clearance):
    for rect in pieces.values():
        if _rect_gap((x, y, 0, 0), rect) < clearance:
            return False
    return True


def generate_scenario(rng, edge_margin, spawn_clearance, max_attempts):
    """random layout, pile spot and rover start"""
    bound = ARENA_SIZE / 2 - edge_margin  # Max x and y for spawning

    layout = LAYOUTS[rng.integers(len(LAYOUTS))]
    base_count = rng.integers(BASE_COUNT[0], BASE_COUNT[1] + 1)
    others = []
    for i in range(1, base_count):
        others.append((BASE_NAMES[i], BASE_HALVES[rng.integers(len(BASE_HALVES))]))
    others.append((PAD_NAME, PAD_HALF))
    found = False
    for _ in range(max_attempts):
        # keep trying until it fits
        result = _build_layout(rng, layout, others, bound, spawn_clearance)
        if result is not None and _layout_fits(result[0], result[1], bound, spawn_clearance):
            found = True
            break
    if not found:
        raise RuntimeError(f"no {layout} layout with {spawn_clearance} m clearances found in {max_attempts} attempts")
    # numpy floats to python floats
    pieces = {}
    for name, rect in result[0].items():
        pieces[name] = (float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3]))

    found = False
    for _ in range(max_attempts):
        pile_x, pile_y = rng.uniform(-bound, bound, size=2)
        if _clear_of_targets(pile_x, pile_y, pieces, spawn_clearance):
            found = True
            break
    if not found:
        raise RuntimeError(f"no pile spot {spawn_clearance} m from the targets found in {max_attempts} attempts")

    for _ in range(max_attempts):
        agent_x, agent_y = rng.uniform(-bound, bound, size=2)
        far_from_pile = math.hypot(agent_x - pile_x, agent_y - pile_y) >= spawn_clearance
        if far_from_pile and _clear_of_targets(agent_x, agent_y, pieces, spawn_clearance):
            agent_yaw = rng.uniform(-math.pi, math.pi)
            return Scenario(float(agent_x), float(agent_y), float(agent_yaw),
                            float(pile_x), float(pile_y), pieces, layout)

    raise RuntimeError(f"no agent start {spawn_clearance} m from the pile and targets found in {max_attempts} attempts")
