import math
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
from gymnasium import spaces
from rover import (
    BLOCK_HALF_LEN,
    EPS,
    HEADINGS,
    REACH_MAX,
    ROBOT_HALF_HEIGHT,
    ROBOT_HALF_LEN,
    ROBOT_HALF_WIDTH,
    STEP,
    VIEWABLE_LEN,
    Rover,
    in_reach,
)

ASSETS = Path(__file__).parent / "assets"
LAYOUT = ASSETS / "layout_train_2_2.xml"
TRAIN_LAYOUTS = sorted(ASSETS.glob("layout_train_[0-9]*.xml")) # every small training layout (not EMERGENCE)

# actions
N_ACTIONS = 5
#  0      1      2      3     4
FORWARD, LEFT, RIGHT, PICK, DROP = range(5)

# rewards: every term is in [-1, 1] except the pad / full completion bonuses
STEP_COST = -0.005
STEP_OUT_ARENA = -0.1
PICK_FAIL = -0.05
PICK_SUCCESS = 0.5
DROP_FAIL = -0.05
DROP_SUCCESS = 1.0 # also covers the potential dip at a drop (the next trip starts), see potential()
PAD_COMPLETE = 2.0
COMPLETE = 10.0
# potential-based shaping, F = GAMMA * phi(s') - phi(s) with phi in [-1, 0] (so |F| <= 1).
# GAMMA must be PPO's gamma: only then does the shaping leave the optimal policy unchanged (Ng et al. 1999).
# standing still earns at most (1 - GAMMA) * 1 = 0.005 of shaping, which STEP_COST cancels, so idling never pays
GAMMA = 0.995
SHAPING_DIST = 12.0 # m, remaining distances beyond this count as this (keeps phi in [-1, 0])
REWARD_PARTS = ("step", "shaping", "pick", "drop", "arena", "pad", "complete")

# step budget: BUDGET_SLACK x the length of a feasible route (see _route_steps), worked out at every reset
BUDGET_SLACK = 2.0
APPROACH_STEPS = 8 # pick / drop pose: the target 8 * 0.05 = 0.4 m straight ahead (inside the reach window)

# spatial map (CNN input): a fixed, world-aligned grid, NOT rotated with the rover
# one map cell = one block (0.2 m). every layout must fit inside this area, so every layout gives the same shape
MAP_CELL_LEN = BLOCK_HALF_LEN * 2
MAP_CENTER = (0.0, 0.0)
MAP_HALF_LEN = (9.0, 6.5) # supported world area: x in [-9, 9], y in [-6.5, 6.5] -> 90 x 65 cells (the EMERGENCE arena)
MAP_W = round(2 * MAP_HALF_LEN[0] / MAP_CELL_LEN) # columns, along world x
MAP_H = round(2 * MAP_HALF_LEN[1] / MAP_CELL_LEN) # rows, along world y (row 0 = most negative y)
PIXEL_X = MAP_CENTER[0] - MAP_HALF_LEN[0] + MAP_CELL_LEN * (np.arange(MAP_W) + 0.5) # pixel centres
PIXEL_Y = MAP_CENTER[1] - MAP_HALF_LEN[1] + MAP_CELL_LEN * (np.arange(MAP_H) + 0.5)

# map channels (channels first, values 0 or 255)
# rover = its 0.6 x 0.4 m footprint, reach = the pixels inside its pick / drop window (so the map shows the heading too),
# goal = the block / empty cell the reward shaping currently heads for
(CH_EMPTY_CELL, CH_OCCUPIED_CELL, CH_MATERIAL, CH_MATERIAL_ZONE, CH_ARENA, CH_ROVER, CH_REACH, CH_GOAL) = range(8)
N_MAP_CHANNELS = 8

# numerical vector (MLP input), fixed size for every layout. positions are (ahead, side) in the rover frame
N_VECTOR = 17
VECTOR_SCALE = 5.0 # m, rover-frame distances are divided by this
VECTOR_BOUND = 2.0 # and clipped to +-2 (10 m)


def _rect(model, name) -> tuple[np.ndarray, np.ndarray]:
    """centre (x, y) and half size of a box geom"""
    geom = model.geom(name)
    return geom.pos[:2].copy(), geom.size[:2].copy()


def _is_inside(x, y, center, half) -> bool:
    return abs(x - center[0]) <= half[0] + EPS and abs(y - center[1]) <= half[1] + EPS


def _map_index(x: float, y: float) -> None | tuple[int, int]:
    """world point -> (row, col) of the spatial map, None if it is outside the supported area"""
    # + EPS: a point exactly on a map-cell border always goes to the same (upper) cell
    col = math.floor((x - (MAP_CENTER[0] - MAP_HALF_LEN[0])) / MAP_CELL_LEN + EPS)
    row = math.floor((y - (MAP_CENTER[1] - MAP_HALF_LEN[1])) / MAP_CELL_LEN + EPS)
    if 0 <= row < MAP_H and 0 <= col < MAP_W:
        return row, col
    return None


def _rect_mask(center, half) -> np.ndarray:
    """(MAP_H, MAP_W) bool mask of the map cells whose centre is inside the rectangle"""
    in_x = np.abs(PIXEL_X - center[0]) <= half[0] + EPS
    in_y = np.abs(PIXEL_Y - center[1]) <= half[1] + EPS
    return in_y[:, None] & in_x[None, :]


def _check_supported(name: str, center, half):
    """raise if a rectangle of the layout is outside the supported map area"""
    if (abs(center[0] - MAP_CENTER[0]) + half[0] > MAP_HALF_LEN[0] + EPS or
            abs(center[1] - MAP_CENTER[1]) + half[1] > MAP_HALF_LEN[1] + EPS):
        raise ValueError(
            f"unsupported layout: {name} (centre ({center[0]:g}, {center[1]:g}), half size ({half[0]:g}, {half[1]:g})) is outside the "
            f"supported map area x in [{MAP_CENTER[0] - MAP_HALF_LEN[0]}, {MAP_CENTER[0] + MAP_HALF_LEN[0]}], "
            f"y in [{MAP_CENTER[1] - MAP_HALF_LEN[1]}, {MAP_CENTER[1] + MAP_HALF_LEN[1]}] (see MAP_HALF_LEN in env.py)"
        )


def _turns(a, b):
    """number of 90 degree turns between two headings (works on arrays)"""
    d = (np.asarray(a) - b) % 4
    return np.minimum(d, 4 - d)


def drive_steps(ix, iy, heading, tx, ty, target_heading):
    """
    exact number of actions to drive from grid pose (ix, iy, heading) to (tx, ty, target_heading):
    one forward per STEP plus the fewest turns of an L-shaped path (the rover drives over everything, so nothing blocks it).
    works on arrays of targets
    """
    dx, dy = np.asarray(tx) - ix, np.asarray(ty) - iy
    dir_x, dir_y = np.where(dx > 0, 0, 2), np.where(dy > 0, 1, 3)
    x_first = _turns(heading, dir_x) + _turns(dir_x, dir_y) + _turns(dir_y, target_heading)
    y_first = _turns(heading, dir_y) + _turns(dir_y, dir_x) + _turns(dir_x, target_heading)
    turns = np.select(
        [(dx != 0) & (dy != 0), dx != 0, dy != 0],
        [np.minimum(x_first, y_first),
         _turns(heading, dir_x) + _turns(dir_x, target_heading),
         _turns(heading, dir_y) + _turns(dir_y, target_heading)],
        _turns(heading, target_heading))
    return np.abs(dx) + np.abs(dy) + turns


class RoverEnv(gymnasium.Env):
    metadata = {"render_modes": []}

    def __init__(self, layout = LAYOUT, random_start: bool = True):
        super().__init__()
        self.layout = Path(layout)
        self.random_start = random_start
        self.model = mujoco.MjModel.from_xml_path(str(layout)) # type: ignore
        self.data = mujoco.MjData(self.model) # type: ignore
        mujoco.mj_forward(self.model, self.data) # type: ignore  # compute positions once
        self.roby = Rover(self.model, self.data) # hiii~~~
        self.action_space = spaces.Discrete(N_ACTIONS)

        self.arena_info = _rect(self.model, "arena")
        self.material_zone_info = _rect(self.model, "material_zone")
        # pads are geoms whose name starts with "target_pad_"
        self.target_pad_infos = [_rect(self.model, self.model.geom(g).name) for g in range(self.model.ngeom)
                                 if self.model.geom(g).name.startswith("target_pad_")]
        if not self.target_pad_infos:
            raise ValueError(f"layout {layout} has no target pads (geom names must start with 'target_pad_')")
        _check_supported("arena", *self.arena_info)
        _check_supported("material_zone", *self.material_zone_info)

        # target cells: (pad id, i, j) -> centre. one cell = one block
        self.target_grid = {}
        cell_len = 2 * BLOCK_HALF_LEN
        for pad_id, (pad_center, pad_half) in enumerate(self.target_pad_infos):
            _check_supported(f"target pad {pad_id}", pad_center, pad_half)
            n_x, n_y = 2 * pad_half / cell_len
            if round(n_x) < 1 or round(n_y) < 1 or abs(n_x - round(n_x)) > EPS or abs(n_y - round(n_y)) > EPS:
                raise ValueError(f"target pad {pad_id} in {layout}: size {2 * pad_half[0]:g} x {2 * pad_half[1]:g} m "
                                 f"is not a whole multiple of the block size {cell_len:g} m")
            for i in range(round(n_x)):
                for j in range(round(n_y)):
                    self.target_grid[(pad_id, i, j)] = (pad_center[0] - pad_half[0] + BLOCK_HALF_LEN + i * cell_len,
                                                        pad_center[1] - pad_half[1] + BLOCK_HALF_LEN + j * cell_len)
        self.cells = list(self.target_grid) # cell index -> key
        self.cell_xy = np.array([self.target_grid[c] for c in self.cells])
        self.cell_pad = np.array([c[0] for c in self.cells])
        self.pad_sizes = np.bincount(self.cell_pad)

        # material blocks: body ids and start positions (blocks only move when the env teleports them)
        self.block_ids = [b for b in range(self.model.nbody) if self.model.body(b).name.startswith("mat_")]
        self.block_start_xy = self.data.xpos[self.block_ids, :2].copy()
        if len(self.block_ids) < len(self.cells):
            raise ValueError(f"layout {layout}: {len(self.block_ids)} material blocks is not enough for "
                             f"{len(self.cells)} target cells")

        # every target cell needs its own pixel, otherwise the map hides cells (overlapping pads,
        # or pads not lined up with each other on the 0.2 m grid)
        self.cell_pixels = []
        for k, (x, y) in enumerate(self.cell_xy):
            index = _map_index(x, y)
            if index is None:
                raise ValueError(f"layout {layout}: target cell {self.cells[k]} at ({x:g}, {y:g}) is outside the map")
            if index in self.cell_pixels:
                other = self.cells[self.cell_pixels.index(index)]
                raise ValueError(f"layout {layout}: target cells {other} at {self.target_grid[other]} and {self.cells[k]} at "
                                 f"({x:g}, {y:g}) map to the same map cell {index} "
                                 f"(pads overlap or are not aligned to each other on the {MAP_CELL_LEN:g} m grid)")
            self.cell_pixels.append(index)
        self.cell_rows, self.cell_cols = np.array(self.cell_pixels).T
        self.block_rows, self.block_cols = np.array([_map_index(x, y) for x, y in self.block_start_xy]).T

        # pick / drop poses: grid pose APPROACH_STEPS behind each block / cell, for each heading, if inside the arena
        self.block_poses, self.block_pose_ok = self._approach_poses(self.block_start_xy)
        self.cell_poses, self.cell_pose_ok = self._approach_poses(self.cell_xy)
        if not self.cell_pose_ok.any(axis = 1).all() or not self.block_pose_ok.any(axis = 1).all():
            raise ValueError(f"layout {layout}: some blocks / cells can't be reached from inside the arena")

        # the parts of the map that never change
        self.static_map = np.zeros((N_MAP_CHANNELS, MAP_H, MAP_W), dtype = np.uint8)
        self.static_map[CH_MATERIAL_ZONE][_rect_mask(*self.material_zone_info)] = 255
        self.static_map[CH_ARENA][_rect_mask(*self.arena_info)] = 255

        self.observation_space = spaces.Dict({
            "map": spaces.Box(0, 255, shape = (N_MAP_CHANNELS, MAP_H, MAP_W), dtype = np.uint8),
            "vector": spaces.Box(-VECTOR_BOUND, VECTOR_BOUND, shape = (N_VECTOR,), dtype = np.float32),
        })
        self.reset()


    # ---------- geometry ----------

    def _approach_poses(self, targets_xy):
        """(N, 4, 3) grid poses (ix, iy, heading) that face each target from 0.4 m, and (N, 4) inside-the-arena mask"""
        poses = np.zeros((len(targets_xy), 4, 3), dtype = int)
        ok = np.zeros((len(targets_xy), 4), dtype = bool)
        for n, (x, y) in enumerate(targets_xy):
            for k, (dx, dy) in enumerate(HEADINGS):
                ix, iy = round(x / STEP) - APPROACH_STEPS * dx, round(y / STEP) - APPROACH_STEPS * dy
                poses[n, k] = ix, iy, k
                ok[n, k] = self._in_arena(ix * STEP, iy * STEP)
        return poses, ok

    def _in_arena(self, x, y) -> bool:
        return _is_inside(x, y, *self.arena_info)

    def nearest_target(self, ix, iy, heading, carrying, block_free, cell_empty):
        """
        the cheapest next pick (not carrying) or drop (carrying) from a grid pose:
        (actions to get there incl. the pick / drop, target index, approach pose). used by the step budget and the scripted baseline
        """
        poses, ok = (self.cell_poses, self.cell_pose_ok & cell_empty[:, None]) if carrying else \
                    (self.block_poses, self.block_pose_ok & block_free[:, None])
        cost = drive_steps(ix, iy, heading, poses[..., 0], poses[..., 1], poses[..., 2]) + 1
        cost = np.where(ok, cost, np.iinfo(int).max)
        target, k = np.unravel_index(np.argmin(cost), cost.shape)
        return int(cost[target, k]), int(target), poses[target, k]

    def _route_steps(self) -> int:
        """
        length of one feasible route from the current pose: repeatedly drive to the cheapest block, pick it,
        drive to the cheapest empty cell, drop. every leg is an L-shaped drive inside the arena that ends facing the
        target from 0.4 m, where the target is the nearest thing in reach, so the env really does pick / drop it there.
        (the scripted baseline drives exactly this route)
        """
        ix, iy, heading = self.roby.ix, self.roby.iy, self.roby.heading
        block_free, cell_empty = np.ones(len(self.block_ids), bool), np.ones(len(self.cells), bool)
        total, carrying = 0, False
        while cell_empty.any():
            cost, target, (ix, iy, heading) = self.nearest_target(ix, iy, heading, carrying, block_free, cell_empty)
            total += cost
            (cell_empty if carrying else block_free)[target] = False
            carrying = not carrying
        return total

    def _in_reach(self, xy: np.ndarray, mask: np.ndarray) -> None | int:
        """index of the nearest point of xy[mask] inside the reach window, None if there is none"""
        ahead, side = self.roby.to_local(xy[:, 0], xy[:, 1])
        ok = mask & in_reach(ahead, side)
        return int(np.argmin(np.where(ok, np.hypot(ahead, side), np.inf))) if ok.any() else None

    def _nearest(self, xy: np.ndarray, mask: np.ndarray, x: float, y: float) -> None | int:
        """index of the point of xy[mask] closest to (x, y)"""
        if not mask.any():
            return None
        dist = np.hypot(xy[:, 0] - x, xy[:, 1] - y)
        return int(np.argmin(np.where(mask, dist, np.inf)))

    def _update_goal(self):
        """
        the shaping target (self.goal_xy: a block, or an empty cell when carrying, None when done) and its potential
        phi = -(remaining distance of the current pick -> drop trip) / SHAPING_DIST, clipped to [-1, 0].
        measured from the tool point (the middle of the reach window), so turning toward the goal also counts.
          carrying:      distance tool -> nearest empty cell
          not carrying:  min over free blocks of (tool -> block + block -> its nearest empty cell)
        the two agree at a pick (picking only removes the tool -> block part, which is at most the reach distance),
        so picking doesn't cost shaping. a drop starts the next trip, so phi falls there (DROP_SUCCESS covers it).
        no empty cell left (terminal) -> 0
        """
        if not self.cell_empty.any():
            self.goal_xy, self.phi = None, 0.0
            return
        tool_x, tool_y = self.roby.tool
        if self.carried is not None:
            xy, mask, extra = self.cell_xy, self.cell_empty, 0.0
        else:
            xy, mask, extra = self.block_start_xy, self.block_free, self.block_to_cell
        remaining = np.where(mask, np.hypot(xy[:, 0] - tool_x, xy[:, 1] - tool_y) + extra, np.inf)
        k = int(np.argmin(remaining))
        self.goal_xy, self.phi = xy[k], -min(float(remaining[k]), SHAPING_DIST) / SHAPING_DIST

    def potential(self) -> float:
        self._update_goal()
        return self.phi

    def _update_block_to_cell(self):
        """distance from every block to its nearest empty cell (changes only when a cell fills)"""
        empty = self.cell_xy[self.cell_empty]
        if len(empty):
            self.block_to_cell = np.min(np.linalg.norm(self.block_start_xy[:, None] - empty[None], axis = 2), axis = 1)

    @property
    def can_pick(self) -> bool:
        return self.carried is None and self._in_reach(self.block_start_xy, self.block_free) is not None

    @property
    def can_drop(self) -> bool:
        return self.carried is not None and self._in_reach(self.cell_xy, self.cell_empty) is not None


    # ---------- observation ----------

    def _patch_mask(self, inside) -> tuple[slice, slice, np.ndarray]:
        """inside(ahead, side) evaluated on the map pixels around the rover -> (rows, cols, bool mask)"""
        roby, r = self.roby, REACH_MAX + MAP_CELL_LEN
        cols = slice(*np.searchsorted(PIXEL_X, [roby.x - r, roby.x + r]))
        rows = slice(*np.searchsorted(PIXEL_Y, [roby.y - r, roby.y + r]))
        ahead, side = roby.to_local(PIXEL_X[cols][None, :], PIXEL_Y[rows][:, None])
        return rows, cols, inside(ahead, side)

    def _get_map(self) -> np.ndarray:
        """the spatial map, (N_MAP_CHANNELS, MAP_H, MAP_W) uint8, 0 or 255, world aligned (row = y, col = x)"""
        grid = self.static_map.copy()
        grid[CH_EMPTY_CELL, self.cell_rows[self.cell_empty], self.cell_cols[self.cell_empty]] = 255
        grid[CH_OCCUPIED_CELL, self.cell_rows[~self.cell_empty], self.cell_cols[~self.cell_empty]] = 255
        grid[CH_MATERIAL, self.block_rows[self.block_free], self.block_cols[self.block_free]] = 255
        rows, cols, mask = self._patch_mask(lambda a, s: (np.abs(a) <= ROBOT_HALF_LEN + EPS) & (np.abs(s) <= ROBOT_HALF_WIDTH + EPS))
        grid[CH_ROVER, rows, cols][mask] = 255
        rows, cols, mask = self._patch_mask(in_reach)
        grid[CH_REACH, rows, cols][mask] = 255
        if self.goal_xy is not None:
            grid[CH_GOAL, *_map_index(*self.goal_xy)] = 255 # type: ignore
        return grid

    def _relative(self, xy, mask=None) -> list[float]:
        """
        rover-frame (ahead, side) / VECTOR_SCALE of the nearest point of xy[mask] (or of the single point xy),
        plus whether it is in view (in front, within VIEWABLE_LEN). [0, 0, 0] if there is no such point
        """
        if mask is not None:
            k = self._nearest(xy, mask, self.roby.x, self.roby.y)
            if k is None:
                return [0.0, 0.0, 0.0]
            xy = xy[k]
        ahead, side = self.roby.to_local(xy[0], xy[1])
        return [ahead / VECTOR_SCALE, side / VECTOR_SCALE, float(ahead >= -EPS and math.hypot(ahead, side) <= VIEWABLE_LEN)]

    def _get_observation(self):
        """
        map: see _get_map. vector (N_VECTOR):
          heading (cos, sin), carrying, can pick, can drop,
          nearest free block (ahead, side, in view), nearest empty cell (ahead, side, in view),
          the shaping goal zoomed on the reach window (ahead, side) / REACH_MAX, material zone centre (ahead, side),
          filled fraction, time left fraction
        """
        roby = self.roby
        goal = [0.0, 0.0]
        if self.goal_xy is not None:
            goal = [v / REACH_MAX for v in roby.to_local(self.goal_xy[0], self.goal_xy[1])]
        vector = np.array(
            [*roby.direction, float(self.carried is not None), float(self.can_pick), float(self.can_drop),
             *self._relative(self.block_start_xy, self.block_free),
             *self._relative(self.cell_xy, self.cell_empty),
             *goal,
             *self._relative(self.material_zone_info[0])[:2],
             self.filled / len(self.cells), 1 - self.steps / self.max_steps], dtype = np.float32)
        return {"map": self._get_map(), "vector": np.clip(vector, -VECTOR_BOUND, VECTOR_BOUND)}


    # ---------- step / reset ----------

    def step(self, action):
        """Apply one action; return (observation, reward, terminated, truncated, info)."""
        action = int(action)
        self.steps += 1
        roby = self.roby
        parts = dict.fromkeys(REWARD_PARTS, 0.0)
        parts["step"] = STEP_COST

        if action == FORWARD:
            roby.forward()
            if not self._in_arena(roby.x, roby.y):
                dx, dy = roby.direction
                roby.ix, roby.iy = roby.ix - dx, roby.iy - dy
                parts["arena"] = STEP_OUT_ARENA

        elif action == LEFT:
            roby.turn_left()

        elif action == RIGHT:
            roby.turn_right()

        elif action == PICK:
            block = None if self.carried is not None else self._in_reach(self.block_start_xy, self.block_free)
            if block is None:
                parts["pick"] = PICK_FAIL
                self.counts["failed_picks"] += 1
            else:
                self.carried = block
                self.block_free[block] = False
                parts["pick"] = PICK_SUCCESS
                self.counts["picks"] += 1

        elif action == DROP:
            cell = None if self.carried is None else self._in_reach(self.cell_xy, self.cell_empty)
            if cell is None:
                parts["drop"] = DROP_FAIL
                self.counts["failed_drops"] += 1
            else:
                self.cell_empty[cell] = False
                self.placed[self.carried] = cell
                self.carried = None
                self._update_block_to_cell()
                parts["drop"] = DROP_SUCCESS
                self.counts["drops"] += 1
                if not self.cell_empty[self.cell_pad == self.cell_pad[cell]].any():
                    parts["pad"] = PAD_COMPLETE

        terminated = self.filled == len(self.cells)
        truncated = self.steps >= self.max_steps
        if terminated:
            parts["complete"] = COMPLETE
        phi_before = self.phi
        self._update_goal() # new phi, 0 at the terminal state
        parts["shaping"] = GAMMA * self.phi - phi_before
        for key, value in parts.items():
            self.reward_parts[key] += value
        return self._get_observation(), sum(parts.values()), terminated, truncated, self._info()

    def reset(self, seed = None, options = None):
        """Put the world back to the start; return (observation, info)."""
        super().reset(seed = seed)
        mujoco.mj_resetData(self.model, self.data) # type: ignore  # blocks back to their start
        self.steps = 0
        self.carried = None # index of the carried block
        self.block_free = np.ones(len(self.block_ids), dtype = bool) # not carried and not placed
        self.cell_empty = np.ones(len(self.cells), dtype = bool)
        self.placed = {} # block index -> cell index
        self.counts = {"picks": 0, "failed_picks": 0, "drops": 0, "failed_drops": 0}
        self.reward_parts = dict.fromkeys(REWARD_PARTS, 0.0) # this episode's total of each reward term
        self._update_block_to_cell()

        if self.random_start:
            # any grid pose with the whole rover body inside the arena: the rover drives over everything,
            # so every such pose can reach every block and cell (the step budget is worked out from it below)
            (cx, cy), (hx, hy) = self.arena_info
            ix = self.np_random.integers(math.ceil((cx - hx + ROBOT_HALF_LEN) / STEP), math.floor((cx + hx - ROBOT_HALF_LEN) / STEP) + 1)
            iy = self.np_random.integers(math.ceil((cy - hy + ROBOT_HALF_LEN) / STEP), math.floor((cy + hy - ROBOT_HALF_LEN) / STEP) + 1)
            self.roby.place(ix * STEP, iy * STEP, int(self.np_random.integers(4)))
        else: # the pose in the XML
            qw, _, _, qz = self.data.mocap_quat[self.roby.mocap_id]
            x, y = self.data.mocap_pos[self.roby.mocap_id][:2]
            self.roby.place(x, y, round(2 * math.atan2(qz, qw) / (math.pi / 2)))

        self.route_steps = self._route_steps()
        self.max_steps = math.ceil(BUDGET_SLACK * self.route_steps)
        self._update_goal()
        self.sync_mujoco()
        return self._get_observation(), self._info()

    @property
    def filled(self) -> int:
        return len(self.cells) - int(self.cell_empty.sum())

    def _info(self) -> dict:
        return {"steps": self.steps, "max_steps": self.max_steps, "filled": self.filled, "total_cells": len(self.cells),
                "carrying": self.carried is not None, "reward_parts": dict(self.reward_parts), **self.counts}

    def sync_mujoco(self):
        """
        copy the env state (the truth) into MuJoCo, for the viewer. step() does not do this: nothing in the env
        reads MuJoCo state after __init__, so skipping it keeps the env fast
        """
        self.roby.sync()
        for block, cell in self.placed.items():
            x, y = self.cell_xy[cell]
            self._set_block(block, x, y, BLOCK_HALF_LEN)
        if self.carried is not None: # carried block rides on the roof
            self._set_block(self.carried, self.roby.x, self.roby.y, 2 * ROBOT_HALF_HEIGHT + BLOCK_HALF_LEN)
        mujoco.mj_forward(self.model, self.data) # type: ignore

    def _set_block(self, block: int, x: float, y: float, z: float):
        """teleport a free-joint block, upright and still"""
        joint = self.model.body_jntadr[self.block_ids[block]]
        qpos, qvel = self.model.jnt_qposadr[joint], self.model.jnt_dofadr[joint]
        self.data.qpos[qpos:qpos + 7] = [x, y, z, 1, 0, 0, 0]
        self.data.qvel[qvel:qvel + 6] = 0
