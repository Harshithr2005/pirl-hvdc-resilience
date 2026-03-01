import numpy as np


class MTDCPlant:
    def __init__(self, dt=0.0001):

        self.dt = dt

        self.C = 0.05

        self.L1, self.R1 = 0.05, 0.05
        self.L2, self.R2 = 0.06, 0.06
        self.L3, self.R3 = 0.04, 0.04

        self.I_load = 5.0

        self.x = np.array([400.0, 1.5, 1.7, 1.8])

    def step(self, Vc1, Vc2, Vc3):

        Vdc, I1, I2, I3 = self.x

        dVdc = (I1 + I2 + I3 - self.I_load) / self.C

        dI1 = (Vc1 - Vdc - self.R1 * I1) / self.L1
        dI2 = (Vc2 - Vdc - self.R2 * I2) / self.L2
        dI3 = (Vc3 - Vdc - self.R3 * I3) / self.L3

        Vdc += self.dt * dVdc
        I1 += self.dt * dI1
        I2 += self.dt * dI2
        I3 += self.dt * dI3

        self.x = np.array([Vdc, I1, I2, I3])

        return self.x.copy()