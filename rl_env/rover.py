import math

# the robot is 0.6 long * 0.4 wide * 0.16 tall
STEP = 0.05 # bc of the block width
ROBOT_HALF_LEN = 0.3
ROBOT_HALF_WIDTH = 0.2
ROBOT_HALF_HEIGHT = 0.08
BLOCK_HALF_LEN = 0.1 # half a block size, the height a placed block sits at otherwise it goes under the floor
# pick AND drop use the same reach window, measured from the rover centre:
# the block / cell must be in front of the face (ahead >= REACH_MIN) and within REACH_MAX of the centre
REACH_MIN = ROBOT_HALF_LEN
REACH_MAX = 0.55 # 0.55 - 0.6 / 2 = 0.25 ahead of the face
TOOL_OFFSET = (REACH_MIN + REACH_MAX) / 2 # the middle of the reach window, the point reward shaping measures from
VIEWABLE_LEN = 3.0
EPS = 1e-6

# heading index -> unit direction. the rover only turns by 90 degrees, so 4 exact headings: east, north, west, south
HEADINGS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def in_reach(ahead, side):
    """the pick / drop rule, for floats or numpy arrays"""
    return (ahead >= REACH_MIN - EPS) & ((ahead ** 2 + side ** 2) ** 0.5 <= REACH_MAX + EPS)


class Rover:
    """position is kept as whole STEPs (ix, iy) so it never drifts; x, y are in metres"""

    def __init__(self, model, data, name = "rover"):
        self.model = model
        self.data = data
        self.mocap_id = model.body_mocapid[model.body(name).id]
        if self.mocap_id == -1:
            raise ValueError("ERROR: need to config the rover to mocap = true")
        self.ix = self.iy = self.heading = 0

    def place(self, x: float, y: float, heading: int):
        self.ix, self.iy, self.heading = round(x / STEP), round(y / STEP), heading % 4

    @property
    def x(self) -> float:
        return self.ix * STEP

    @property
    def y(self) -> float:
        return self.iy * STEP

    @property
    def direction(self) -> tuple[int, int]:
        return HEADINGS[self.heading]

    @property
    def tool(self) -> tuple[float, float]:
        """the middle of the reach window"""
        dx, dy = self.direction
        return self.x + TOOL_OFFSET * dx, self.y + TOOL_OFFSET * dy

    def forward(self):
        dx, dy = self.direction
        self.ix += dx
        self.iy += dy

    def turn_left(self):
        self.heading = (self.heading + 1) % 4

    def turn_right(self):
        self.heading = (self.heading - 1) % 4

    def to_local(self, x, y):
        """world point(s) -> (ahead, side) relative to the rover. + ahead = in front, + side = to the left. works on arrays"""
        dx, dy = self.direction
        rel_x, rel_y = x - self.x, y - self.y
        return rel_x * dx + rel_y * dy, -rel_x * dy + rel_y * dx

    def sync(self):
        """write the rover pose into MuJoCo (the env calls mj_forward)"""
        yaw = self.heading * math.pi / 2
        self.data.mocap_pos[self.mocap_id][:2] = self.x, self.y
        self.data.mocap_quat[self.mocap_id] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]

    def __repr__(self):
        return f"rover: position ({self.x:.2f}, {self.y:.2f}), heading {self.heading}"

