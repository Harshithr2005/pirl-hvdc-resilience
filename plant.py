import numpy as np


class MTDCPlant:
    """
    MTDC (Multi-Terminal DC) System Model
    
    3-Terminal DC grid with voltage regulation and converter dynamics
    State: [Vdc, I1, I2, I3]
    """
    
    def __init__(self, dt=0.0001):

        self.dt = dt

        # DC-link capacitance
        self.C = 0.05

        # Converter inductances and resistances
        self.L1, self.R1 = 0.05, 0.05
        self.L2, self.R2 = 0.06, 0.06
        self.L3, self.R3 = 0.04, 0.04

        # Load current
        self.I_load = 5.0

        # Initial state: [Vdc, I1, I2, I3]
        self.x = np.array([400.0, 1.5, 1.7, 1.8])

    def step(self, Vc1, Vc2, Vc3):
        """
        Update plant state with converter commands
        
        Args:
            Vc1, Vc2, Vc3: Control voltages for three converters
        
        Returns:
            Updated state [Vdc, I1, I2, I3]
        """
        
        Vdc, I1, I2, I3 = self.x

        # DC-link voltage dynamics (capacitor equation)
        # dVdc/dt = (I1 + I2 + I3 - I_load) / C
        dVdc = (I1 + I2 + I3 - self.I_load) / self.C

        # Converter 1 current dynamics (RL circuit)
        # dI1/dt = (Vc1 - Vdc - R1*I1) / L1
        dI1 = (Vc1 - Vdc - self.R1 * I1) / self.L1
        
        # Converter 2 current dynamics
        dI2 = (Vc2 - Vdc - self.R2 * I2) / self.L2
        
        # Converter 3 current dynamics
        dI3 = (Vc3 - Vdc - self.R3 * I3) / self.L3

        # Euler integration
        Vdc += self.dt * dVdc
        I1 += self.dt * dI1
        I2 += self.dt * dI2
        I3 += self.dt * dI3

        # Update state
        self.x = np.array([Vdc, I1, I2, I3])

        return self.x.copy()
