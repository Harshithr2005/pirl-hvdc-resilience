import numpy as np


class MTDCModel:
    def __init__(self, dt=0.0001):

        # -------------------------
        # Simulation time step
        # -------------------------
        self.dt = dt

        # -------------------------
        # Physical parameters
        # (stabilized realistic values)
        # -------------------------
        self.C = 0.05  # DC bus capacitance (F)

        # Line parameters (asymmetric)
        self.L1, self.R1 = 0.05, 0.05
        self.L2, self.R2 = 0.06, 0.06
        self.L3, self.R3 = 0.04, 0.04

        # -------------------------
        # Droop gains
        # -------------------------
        self.K1 = 0.05  # Slack terminal
        self.K2 = 0.08
        self.K3 = 0.08

        # -------------------------
        # Reference voltages
        # -------------------------
        self.Vref1 = 400.0
        self.Vref2 = 400.0
        self.Vref3 = 400.0

        # -------------------------
        # Load current
        # -------------------------
        self.I_load = 5.0

        # -------------------------
        # Initial state
        # Start near equilibrium
        # x = [Vdc, I1, I2, I3]
        # -------------------------
        self.x = np.array([400.0, 1.5, 1.7, 1.8])

    # ------------------------------------
    # Droop Control Law
    # ------------------------------------
    def droop_voltage(self, Vdc):

        Vconv1 = self.Vref1 - self.K1 * (Vdc - self.Vref1)
        Vconv2 = self.Vref2 - self.K2 * (Vdc - self.Vref2)
        Vconv3 = self.Vref3 - self.K3 * (Vdc - self.Vref3)

        return Vconv1, Vconv2, Vconv3

    # ------------------------------------
    # One simulation step
    # ------------------------------------
    def step(self):

        Vdc, I1, I2, I3 = self.x

        # Get converter voltages
        Vc1, Vc2, Vc3 = self.droop_voltage(Vdc)

        # Continuous-time derivatives
        dVdc = (I1 + I2 + I3 - self.I_load) / self.C

        dI1 = (Vc1 - Vdc - self.R1 * I1) / self.L1
        dI2 = (Vc2 - Vdc - self.R2 * I2) / self.L2
        dI3 = (Vc3 - Vdc - self.R3 * I3) / self.L3

        # Euler discretization
        Vdc_next = Vdc + self.dt * dVdc
        I1_next = I1 + self.dt * dI1
        I2_next = I2 + self.dt * dI2
        I3_next = I3 + self.dt * dI3

        # Update state
        self.x = np.array([Vdc_next, I1_next, I2_next, I3_next])

        return self.x.copy()