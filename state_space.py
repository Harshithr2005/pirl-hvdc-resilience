import numpy as np
from scipy.linalg import expm


class MTDCStateSpace:
    def __init__(self, dt=0.0001):

        self.dt = dt

        # Same parameters as model.py
        C = 0.05

        L1, R1 = 0.05, 0.05
        L2, R2 = 0.06, 0.06
        L3, R3 = 0.04, 0.04

        K1 = 0.08   # Increased from 0.05
        K2 = 0.12   # Increased from 0.08
        K3 = 0.12   # Increased from 0.08

        Vref1 = 400.0
        Vref2 = 400.0
        Vref3 = 400.0

        I_load = 5.0

        # Continuous-time A matrix
        A = np.array([
            [0, 1/C, 1/C, 1/C],
            [-(1+K1)/L1, -R1/L1, 0, 0],
            [-(1+K2)/L2, 0, -R2/L2, 0],
            [-(1+K3)/L3, 0, 0, -R3/L3]
        ])

        # Constant input term b
        b = np.array([
            -I_load/C,
            (1+K1)*Vref1/L1,
            (1+K2)*Vref2/L2,
            (1+K3)*Vref3/L3
        ])

        self.A_c = A
        self.b_c = b

        # Exact discretization
        self.A_d = expm(A * dt)

        # Discrete input term
        self.b_d = np.linalg.solve(A, (self.A_d - np.eye(4))) @ b

        # Initial state
        self.x = np.array([400.0, 1.5, 1.7, 1.8])

    def step(self):

        self.x = self.A_d @ self.x + self.b_d
        return self.x.copy()