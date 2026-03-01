class Detector:
    def __init__(self, threshold=5):
        self.threshold = threshold

    def residual_check(self, V_real, V_measured):
        residual = V_real - V_measured
        flag = abs(residual) > self.threshold
        return residual, flag

    def observer_check(self, V_est, V_measured):
        obs_residual = V_est - V_measured
        flag = abs(obs_residual) > self.threshold
        return obs_residual, flag