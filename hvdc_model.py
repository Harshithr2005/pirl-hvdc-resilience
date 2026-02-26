class DCHVDC:
    def __init__(self, C=0.01, V_init=400):
        self.C = C
        self.V = V_init

    def step(self, I_in, I_out, dt):
        dV = (I_in - I_out) / self.C
        self.V += dV * dt
        return self.V