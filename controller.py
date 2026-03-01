class DroopController:
    def __init__(self):

        self.Vref = 400.0

        self.K1 = 0.05
        self.K2 = 0.08
        self.K3 = 0.08

    def compute(self, V_meas):

        Vc1 = self.Vref - self.K1 * (V_meas - self.Vref)
        Vc2 = self.Vref - self.K2 * (V_meas - self.Vref)
        Vc3 = self.Vref - self.K3 * (V_meas - self.Vref)

        return Vc1, Vc2, Vc3