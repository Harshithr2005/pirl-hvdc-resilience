import numpy as np

class FDIAttack:
    def __init__(self, attack_type=None, magnitude=0, start_time=1.0):
        self.attack_type = attack_type
        self.magnitude = magnitude
        self.start_time = start_time
        self.replay_buffer = []

    def apply(self, V_real, t):
        # No attack before start time
        if self.attack_type is None or t < self.start_time:
            self.replay_buffer.append(V_real)
            return V_real

        if self.attack_type == "bias":
            return V_real + self.magnitude

        elif self.attack_type == "scaling":
            return V_real * (1 + self.magnitude)

        elif self.attack_type == "replay":
            if len(self.replay_buffer) > 200:
                return self.replay_buffer[-200]
            else:
                return V_real

        return V_real