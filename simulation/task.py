import numpy as np

from simulation.scenario import outside_arena

STATES = ("uncollected", "carried", "dropped", "deposited", "lost")


class Task:
    def __init__(self, material):
        self.material = material
        self.ever_carried = np.zeros(material.config.count, dtype=bool)

    def reset(self, footprints):
        self.footprints = footprints
        self.ever_carried[:] = False
        self.update()

    def update(self):
        """check where each piece of regolith is"""
        carried = self.material.carried()
        self.ever_carried |= carried
        inside = self.material.inside(self.footprints)
        at_rest = self.material.speeds() < self.material.config.settle_speed
        deposited = inside & at_rest & ~carried
        lost = ~carried & ~deposited & outside_arena(self.material.positions()[:, :2])
        loose = ~carried & ~deposited & ~lost
        self.states = {"uncollected": loose & ~self.ever_carried, "carried": carried,
                       "dropped": loose & self.ever_carried, "deposited": deposited, "lost": lost}
        self.remaining = loose & ~inside
        self.placed = inside & ~carried  # Includes regolith still moving

    def counts(self):
        return {name: int(np.count_nonzero(self.states[name])) for name in STATES}

    def progress(self):
        """share of the regolith deposited"""
        return np.count_nonzero(self.states["deposited"]) / self.material.config.count
