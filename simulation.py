import numpy as np
from hvdc_model import DCHVDC
from controller import DroopController
from attack import FDIAttack

def run_simulation(attack_type=None, magnitude=0):

    dt = 0.001
    T = 3
    steps = int(T/dt)

    hvdc = DCHVDC(C=0.01, V_init=400)
    controller = DroopController(V_ref=400, K=0.5)
    attack = FDIAttack(attack_type=attack_type,
                       magnitude=magnitude,
                       start_time=1.0)

    I_out = 5

    V_real_history = []
    V_measured_history = []
    residual_history = []
    time = []

    for step in range(steps):
        t = step * dt

        V_real = hvdc.V
        V_measured = attack.apply(V_real, t)

        I_in = controller.compute_current(V_measured)
        hvdc.step(I_in, I_out, dt)

        residual = V_real - V_measured

        V_real_history.append(V_real)
        V_measured_history.append(V_measured)
        residual_history.append(residual)
        time.append(t)

    return time, V_real_history, V_measured_history, residual_history