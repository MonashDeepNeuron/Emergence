from pathlib import Path

import mujoco

from simulation.scenario import ARENA_SIZE

WORLD_XML = Path(__file__).resolve().parent.parent / "assets" / "world.xml"


class Simulator:
    def __init__(self):
        spec = mujoco.MjSpec.from_file(str(WORLD_XML))
        ground = spec.geom("ground")
        ground.size = [ARENA_SIZE / 2, ARENA_SIZE / 2, ground.size[2]]
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)

    def reset(self, scenario):
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
