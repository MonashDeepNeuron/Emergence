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
        carried = self.material.carried()
        self.ever_carried |= carried
        deposited = self.material.deposited(self.footprints)
        lost = ~carried & ~deposited & outside_arena(self.material.positions()[:, :2])
        loose = ~carried & ~deposited & ~lost
        self.states = {"uncollected": loose & ~self.ever_carried, "carried": carried,
                       "dropped": loose & self.ever_carried, "deposited": deposited, "lost": lost}

    def counts(self):
        return {name: int(np.count_nonzero(self.states[name])) for name in STATES}

    def progress(self):
        return np.count_nonzero(self.states["deposited"]) / self.material.config.count
