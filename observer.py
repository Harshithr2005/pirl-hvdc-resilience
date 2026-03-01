class VoltageObserver:
    def __init__(self, C=0.01):
        self.C = C
        self.V_est = 400

    def predict(self, I_in, I_out, dt):
        dV = (I_in - I_out) / self.C
        self.V_est += dV * dt
        return self.V_est