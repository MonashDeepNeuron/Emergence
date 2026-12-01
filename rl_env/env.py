import math
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
from gymnasium import spaces
from rover import (
    BLOCK_HALF_LEN,
    DROPABLE_LEN,
    REACHABLE_ANGLE,
    ROBOT_HALF_LEN,
    VIEWABLE_ANGLE,
    VIEWABLE_LEN,
    Rover,
)

LAYOUT = Path(__file__).parent / "assets" / "layout_train_2.xml"

MAX_STEPS_PER_CELL = 135

# actions
N_ACTIONS = 5
#  0      1      2      3     4
FORWARD, LEFT, RIGHT, PICK, DROP = range(5)

# rewards
STEP_COST = -0.005
STEP_OUT_ARENA = -0.5
PICK_MATERIAL_FAIL = -0.1
PICK_MATERIAL_SUCCESS = 0.1
DROP_MATERIAL_FAIL = -0.1
DROP_MATERIAL_SUCCESS = 0.1
PAD_COMPLETE = 2.0
COMPLETE = 10.0
MOVE_TOWARD_MATERIAL_ZONE = 0.05
MOVE_AWAY_FROM_MATERIAL_ZONE = -0.05
MOVE_TOWARD_TARGET_PAD = 0.05
MOVE_AWAY_FROM_TARGET_PAD = -0.05
MARGIN = ROBOT_HALF_LEN 
# maybe need more...


def _rect(model, name) -> tuple[tuple[float, float], tuple[float, float]]:
    geom_feature = model.geom(name)

    # <geom name="target_pad" class="marker" pos="1.8 0 0.002" size="0.5 0.3 0.001"/>
    return geom_feature.pos[:2].copy(), geom_feature.size[:2].copy()

# check if a point is inside a rectangle
def _check_is_inside(corr: tuple[float, float], center: tuple[float, float], half: tuple[float, float]) -> bool:
    return (center[0] - half[0]) <= corr[0] <= (center[0] + half[0]) and (center[1] - half[1]) <= corr[1] <= (center[1] + half[1])


def _check_dropable(ahead: float, side: float): # mirror of _check_reachable, the env decides which cell
        dist = math.sqrt(ahead ** 2 + side ** 2)
        # ahead >= ROBOT_HALF_LEN: the cell has to be in front of the face, not under the rover itself
        if ahead >= ROBOT_HALF_LEN and dist <= DROPABLE_LEN and abs(math.atan2(side, ahead)) <= REACHABLE_ANGLE / 2:
            return dist
        return None

def _choose_drop_cell(cells: list[tuple[tuple[int, int], float, float]]) -> None | tuple[int, int]:
        target_cell = (None, math.inf)
        for cell, ahead, side in cells:
            dist = _check_dropable(ahead, side)
            if dist is not None and dist < target_cell[1]:
                target_cell = (cell, dist)

        return target_cell[0]
    

class RoverEnv(gymnasium.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__() # because we inherented from gym

        self.model = mujoco.MjModel.from_xml_path(str(LAYOUT)) # type: ignore
        self.data = mujoco. MjData(self.model) # type: ignore
        mujoco.mj_forward(self.model, self.data)  # type: ignore  # compute positions once

        self.roby = Rover(self.model, self.data) # hiii~~~

        self.action_space = spaces.Discrete(N_ACTIONS)
        self.steps = 0
        self.prev_action = None

        self.roby = Rover(self.model, self.data)

        # the positions
        # <geom name="arena" class="bounds" pos="0 0 0.001" size="3 3 0.001"/>
        self.arena_info = _rect(self.model, "arena") # tuple(position(x, y), half_size(len, width))

        # <geom name="material_zone" class="stash" pos="-1.8 0 0.002" size="0.9 0.8 0.001"/>
        self.material_zone_info = _rect(self.model, "material_zone")

        # <geom name="target_pad" class="marker" pos="1.8 0 0.002" size="0.5 0.3 0.001"/>
        # self.target_pad_info = _rect(self.model, "target_pad")

        # list[tuple[tuple[float, float], tuple[float, float]] center corr + half size]
        # pads are geoms, not bodies
        self.target_pad_infos = [
            _rect(self.model, self.model.geom(g).name)
            for g in range(self.model.ngeom)
            if self.model.geom(g).name.startswith("target_pad_")
        ]

        self.target_cell_len = BLOCK_HALF_LEN * 2
        self.target_grid = {}

        self.materials = [m for m in range(self.model.nbody)
                          if self.model.body(m).name.startswith("mat_")] # the ids

        """
        pad_center, pad_half = self.target_pad_info
        target_cell_x0 = pad_center[0] - pad_half[0] + BLOCK_HALF_LEN
        target_cell_y0 = pad_center[1] - pad_half[1] + BLOCK_HALF_LEN

        max_x = round(2 * pad_half[0] / self.target_cell_len)
        max_y = round(2 * pad_half[1] / self.target_cell_len)

        self.target_grid_size = (max_x, max_y)     

        # generate the grid corr
        for i in range(max_x):
            for j in range(max_y):
                self.target_grid[(i, j)] = (
                    target_cell_x0 + i * self.target_cell_len,
                    target_cell_y0 + j * self.target_cell_len
                )
        """

        self.target_grid = {}
        # self.pad_cells = [] # pad id -> list of its cell keys, to check when a pad is finished
        target_pad_id = 0

        for pad_center, pad_half in self.target_pad_infos:
            # self.pad_cells.append([])
            target_cell_x0 = pad_center[0] - pad_half[0] + BLOCK_HALF_LEN
            target_cell_y0 = pad_center[1] - pad_half[1] + BLOCK_HALF_LEN

            max_x = round(2 * pad_half[0] / self.target_cell_len)
            max_y = round(2 * pad_half[1] / self.target_cell_len)

            for i in range(max_x):
                for j in range(max_y):
                    self.target_grid[(target_pad_id, i, j)] = (
                        target_cell_x0 + i * self.target_cell_len,
                        target_cell_y0 + j * self.target_cell_len
                    )
                    # self.pad_cells[target_pad_id].append((target_pad_id, i, j))

            target_pad_id += 1  # noqa: SIM113

        self.max_steps = MAX_STEPS_PER_CELL * len(self.target_grid)

        # use sets to store what aterials has been used and which grod has alreasdy occupied
        self.occupied = set()
        self.placed_materials = set()
        # self.completed_pads = set()

        # 14 fixed values + 2 per pad centre + 3 nearest empty cell (x, y, pad fill) + one per target cell
        # n_obs = 14 + 2 * len(self.target_pad_infos) + 3 + len(self.target_grid)

        # 14 fixed values + 2 per pad centre + 2 nearest empty cell (ahead, side) + one per target cell
        # n_obs = 14 + 2 * len(self.target_pad_infos) + 2 + len(self.target_grid)

        # 14 fixed values + 2 per pad centre + 2 nearest empty cell (ahead, side)
        # + 2 nearest empty cell zoomed in on the drop window (ahead, side) + one per target cell
        n_obs = 14 + 2 * len(self.target_pad_infos) + 2 + 2 + len(self.target_grid)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape = (n_obs,), dtype = np.float32)



    def _check_seeable(self, ahead: float, side: float) -> bool:
        return math.sqrt(ahead ** 2 + side ** 2) <= VIEWABLE_LEN and abs(math.atan2(side, ahead)) <= VIEWABLE_ANGLE / 2

    def _camera(self) -> list[tuple[int, float, float]]:
        # this is very much a simulated version
        roby = self.roby
        cos_yaw, sin_yaw = math.cos(roby.yaw), math.sin(roby.yaw)


        seeable_materials = []
        for material_id in self.materials:
            if material_id == roby.carry: continue
            if material_id in self.placed_materials: continue

            mat_pos = self.data.xpos[material_id]
            # <body name="mat" pos="-2.6 -0.6 0.1"><freejoint/><geom class="material"/></body>
            temp_x = mat_pos[0] - roby.x 
            temp_y = mat_pos[1] - roby.y

            ahead = temp_x * cos_yaw + temp_y * sin_yaw
            side = -temp_x * sin_yaw + temp_y * cos_yaw
            if self._check_seeable(ahead, side):
                seeable_materials.append((material_id, ahead, side))

        return seeable_materials


    def _empty_cells_in_view(self) -> list[tuple[tuple[int, int], float, float]]:
        """every EMPTY target cell as (cell, ahead, side) relative to the rover, same frame as _camera"""
        roby = self.roby
        cos_yaw, sin_yaw = math.cos(roby.yaw), math.sin(roby.yaw)

        cells = []
        for cell, (cell_x, cell_y) in self.target_grid.items(): # items return (key, value)
            if cell in self.occupied: continue
            temp_x = cell_x - roby.x
            temp_y = cell_y - roby.y
            ahead = temp_x * cos_yaw + temp_y * sin_yaw
            side = -temp_x * sin_yaw + temp_y * cos_yaw
            cells.append((cell, ahead, side))

        return cells

    def _ahead_side(self, x: float, y: float) -> tuple[float, float]:
        """a world point relative to the rover: ahead (+ = in front), side (+ = to the left), same as _camera"""
        cos_yaw, sin_yaw = math.cos(self.roby.yaw), math.sin(self.roby.yaw)
        temp_x = x - self.roby.x
        temp_y = y - self.roby.y
        return temp_x * cos_yaw + temp_y * sin_yaw, -temp_x * sin_yaw + temp_y * cos_yaw

    def _nearest_empty_cell(self) -> None | tuple[int, int, int]:
        """the empty cell closest to the rover (any pad), None if every cell is filled"""
        roby = self.roby
        nearest = (None, math.inf)
        for cell, (cell_x, cell_y) in self.target_grid.items():
            if cell in self.occupied: continue
            dist = math.dist((cell_x, cell_y), (roby.x, roby.y))
            if dist < nearest[1]:
                nearest = (cell, dist)
        return nearest[0]

    def _get_observation(self):
        """
        roby's position, x and y coordinates, (float, float)
        heading direction, cos and sin (float, float)
        carrying material or not, bool
        check if there is a material within reach
        the relative position between the material pile center and the robot, (float, float)
        the relative position between the tagte location and the robot, (float, float)
        nearest seen material, ahead, side, seeable or not seeable, (float, float, bool)
        ready to drop? bool
        what is the last action, int
        target grid occupancy, 15 values
        completion ratio, float
        """
        roby = self.roby
        arena_center = self.arena_info[0]
        arena_half_lens = self.arena_info[1]
        material_zone_center = self.material_zone_info[0]
        # material_zone_half_lens = self.material_zone_info[1]
        target_pad_centers = [center for (center, _) in self.target_pad_infos]
        # target_pad_half_lens = self.target_pad_info[1]


        roby_position = [(roby.x - arena_center[0]) / arena_half_lens[0], (roby.y - arena_center[1]) / arena_half_lens[1]]
        roby_heading_direction = [math.cos(roby.yaw), math.sin(roby.yaw)]
        roby_carrying = 1.0 if roby.carry != None else 0.0

        # carrying -> it can't pick anyway, so hide the materials (otherwise it looks like a picking situation)
        seeable_materials = self._camera() if roby.carry == None else []
        check_reachable_material = any(roby._check_reachable(ahead, side) != None for _, ahead, side in seeable_materials)
        check_reachable_material = 1.0 if check_reachable_material == True else 0.0

        roby_material_zone_center = [(roby.x - material_zone_center[0]) / arena_half_lens[0], (roby.y - material_zone_center[1]) / arena_half_lens[1]]
        # flat list: [ahead0, side0, ahead1, side1, ...] relative to the rover, so turning changes them
        roby_target_pad_centers = []
        for center in target_pad_centers:
            ahead, side = self._ahead_side(center[0], center[1])
            roby_target_pad_centers += [ahead / VIEWABLE_LEN, side / VIEWABLE_LEN]

        # where to go next: nearest empty cell (far-field for navigating, near-field zoomed in on the drop window)
        roby_nearest_empty_cell_view = [0.0, 0.0]
        roby_nearest_empty_cell_drop = [0.0, 0.0]
        """
        	                                        Divided by	                            Used for
        roby_nearest_empty_cell	       |    VIEWABLE_LEN (3.0)	                | Navigating from far away
        roby_nearest_empty_cell_drop  |    DROPABLE_LEN (0.55), clipped to ±2	| Lining up the final approach
        """
        nearest_cell = self._nearest_empty_cell()
        if nearest_cell != None:
            cell_x, cell_y = self.target_grid[nearest_cell]
            # pad_cells = self.pad_cells[nearest_cell[0]]
            # pad_fill = sum(cell in self.occupied for cell in pad_cells) / len(pad_cells)
            ahead, side = self._ahead_side(cell_x, cell_y)
            # roby_nearest_empty_cell_view= [ahead / VIEWABLE_LEN, side / VIEWABLE_LEN, pad_fill]
            roby_nearest_empty_cell_view = [ahead / VIEWABLE_LEN, side / VIEWABLE_LEN]
            # same direction, scaled by DROPABLE_LEN and clipped, so the 0.3 - 0.55 m drop window is easy to tell apart
            roby_nearest_empty_cell_drop = [max(-2.0, min(2.0, ahead / DROPABLE_LEN)),
                                            max(-2.0, min(2.0, side / DROPABLE_LEN))]


        nearest_material = [0.0, 0.0, 0.0]
        if seeable_materials:
            _, ahead, side = min(seeable_materials, key = lambda material: material[1] ** 2 + material[2] ** 2)
            nearest_material = [ahead / VIEWABLE_LEN, side / VIEWABLE_LEN, 1.0]


        # check if the current planning frop material position has been occupied
        check_cell_not_occupied = 0.0

        if roby.carry != None and _choose_drop_cell(self._empty_cells_in_view()) != None:
            check_cell_not_occupied = 1.0

        prev_action_ = -1.0 if self.prev_action == None else self.prev_action / (N_ACTIONS - 1)

        target_grid_occupancy = [1.0 if (rect_id, i, j) in self.occupied else 0.0 for (rect_id, i, j) in self.target_grid]    

        completion_ratio = len(self.occupied) / len(self.target_grid)

        return np.array(
            roby_position + 
            roby_heading_direction + 
            [roby_carrying, check_reachable_material] + 
            roby_material_zone_center + 
            roby_target_pad_centers +
            roby_nearest_empty_cell_view+
            roby_nearest_empty_cell_drop+
            nearest_material +
            [check_cell_not_occupied, prev_action_] + 
            target_grid_occupancy + [completion_ratio], dtype = np.float32)
        

    def step(self, action):
        """Apply one action; return (observation, reward, terminated, truncated, info)."""

        # FORWARD, LEFT, RIGHT, PICK, DROP = range(5)

        self.steps += 1
        reward = STEP_COST

        action = int(action)

        if action == FORWARD:
            old_x, old_y = self.roby.x, self.roby.y
            # pick the goal pad BEFORE moving, so old and new distance are measured to the same pad
            goal_cell = self._nearest_empty_cell()

            self.roby.forward()
            if not _check_is_inside((self.roby.x, self.roby.y), self.arena_info[0], self.arena_info[1]):
                self.roby.x, self.roby.y = old_x, old_y
                self.roby._sync()

                reward += STEP_OUT_ARENA

            else:
                # carrying -> head for the pad holding the nearest empty cell, empty -> head for the material zone
                # (carrying with goal_cell None can't happen: the episode ends when every cell is filled)
                if self.roby.carry != None and goal_cell != None:
                    goal_center, goal_half_lens = self.target_pad_infos[goal_cell[0]]
                    move_toward, move_away = MOVE_TOWARD_TARGET_PAD, MOVE_AWAY_FROM_TARGET_PAD
                else:
                    goal_center, goal_half_lens = self.material_zone_info
                    move_toward, move_away = MOVE_TOWARD_MATERIAL_ZONE, MOVE_AWAY_FROM_MATERIAL_ZONE

                # already inside the goal rectangle after this move -> no need to calculate
                # (checking the NEW position: stepping out of the rectangle still gets the away penalty,
                # so the rover can't farm reward by hopping in and out of the edge)
                margin_half_lens = (goal_half_lens[0] + MARGIN, goal_half_lens[1] + MARGIN)
                if not _check_is_inside((self.roby.x, self.roby.y), goal_center, margin_half_lens):
                    old_dist = math.hypot(old_x - goal_center[0], old_y - goal_center[1])
                    new_dist = math.hypot(self.roby.x - goal_center[0], self.roby.y - goal_center[1])

                    if new_dist < old_dist:
                        reward += move_toward
                    elif new_dist > old_dist:
                        reward += move_away

        if action == LEFT:
            self.roby.turn_left()

        if action == RIGHT:
            self.roby.turn_right()

        if action == PICK:
            seeable_materials = self._camera()
            picked_material = self.roby.pick(seeable_materials)

            if picked_material == None:
                reward += PICK_MATERIAL_FAIL
            else:
                reward += PICK_MATERIAL_SUCCESS

        if action == DROP:
            if self.roby.carry == None:
                reward += DROP_MATERIAL_FAIL
            else:
                target_cell_corr = _choose_drop_cell(self._empty_cells_in_view())

                if target_cell_corr == None:
                    reward += DROP_MATERIAL_FAIL
                else:
                    cell_x, cell_y = self.target_grid[target_cell_corr]
                    dropped_material = self.roby.carry
                    self.roby.drop(cell_x, cell_y)

                    self.occupied.add(target_cell_corr)
                    self.placed_materials.add(dropped_material)

                    reward += DROP_MATERIAL_SUCCESS
                    """
                    # did this block finish its pad?
                    pad_id = target_cell_corr[0]
                    if pad_id not in self.completed_pads and all(cell in self.occupied for cell in self.pad_cells[pad_id]):
                        self.completed_pads.add(pad_id)
                        reward += PAD_COMPLETE
                    """

        self.prev_action = action

        check_terminate = len(self.occupied) == len(self.target_grid)
        check_truncate = self.steps >= self.max_steps

        if check_terminate: reward += COMPLETE

        observation = self._get_observation()

        info = {
            "steps": self.steps,
            "occupied_cells": len(self.occupied),
            "filled_tiles": len(self.occupied),  # train.py reads this key
            "total_cells": len(self.target_grid),
            "completion_ratio": len(self.occupied) / len(self.target_grid),
            "carrying": self.roby.carry is not None,
            # "pads_completed": len(self.completed_pads),
            # "pads_partial": sum(1 for cells in self.pad_cells
                                # if 0 < sum(cell in self.occupied for cell in cells) < len(cells))
        }

        return observation, reward, check_terminate, check_truncate, info
            

    def reset(self, seed = None, options = None):
        """
        Put the world back to the start; return (observation, info).
        this part is from chat
        """
        super().reset(seed=seed)

        # restore all MuJoCo bodies to their initial positions
        mujoco.mj_resetData(self.model, self.data) # type: ignore
        mujoco.mj_forward(self.model, self.data) # type: ignore

        self.steps = 0
        self.prev_action = None

        self.occupied = set()
        self.placed_materials = set()
        # self.completed_pads = set()

        self.roby = Rover(self.model, self.data)

        return self._get_observation(), {}