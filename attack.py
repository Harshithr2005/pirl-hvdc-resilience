import numpy as np


class FDIAttack:
    def __init__(self,
                 attack_type="bias",
                 magnitude=20.0,
                 start_time=1.0,
                 dt=0.0001):

        self.attack_type = attack_type
        self.magnitude = magnitude
        self.start_step = int(start_time / dt)

    def apply(self, y_true, step):

        if step < self.start_step:
            return y_true

        if self.attack_type == "bias":
            return y_true + self.magnitude

        elif self.attack_type == "scaling":
            return y_true * (1 + self.magnitude / 100)

        elif self.attack_type == "replay":
            # simple replay approximation
            return y_true - self.magnitude

        else:
            return y_true