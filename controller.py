class DroopController:
    def __init__(self, V_ref=400, K=0.5):
        self.V_ref = V_ref
        self.K = K

    def compute_current(self, V_measured):
        return self.K * (self.V_ref - V_measured)