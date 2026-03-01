import numpy as np

class FDIAttack:
    def __init__(self, attack_type=None, magnitude=0,
                 start_time=1.0, noise_std=0.2):
        self.attack_type = attack_type
        self.magnitude = magnitude
        self.start_time = start_time
        self.noise_std = noise_std
        self.replay_buffer = []

    def apply(self, V_real, t):

        noise = np.random.normal(0, self.noise_std)
        measured = V_real + noise

        self.replay_buffer.append(measured)

        if self.attack_type is None or t < self.start_time:
            return measured

        if self.attack_type == "bias":
            return measured + self.magnitude

        elif self.attack_type == "scaling":
            return measured * (1 + self.magnitude)

        elif self.attack_type == "replay":
            if len(self.replay_buffer) > 200:
                return self.replay_buffer[-200]
            else:
                return measured

        return measured