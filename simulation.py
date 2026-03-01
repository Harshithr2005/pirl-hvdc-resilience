import numpy as np
from hvdc_model import DCHVDC
from controller import DroopController
from attack import FDIAttack
from observer import VoltageObserver
from detection import Detector

def run_simulation(attack_type=None, magnitude=0):

    dt = 0.001
    T = 3
    steps = int(T/dt)

    hvdc = DCHVDC()
    controller = DroopController()
    attack = FDIAttack(attack_type=attack_type,
                       magnitude=magnitude)
    observer = VoltageObserver()
    detector = Detector(threshold=5)

    I_out = 5

    results = {
        "time": [],
        "V_real": [],
        "V_measured": [],
        "V_est": [],
        "residual": [],
        "obs_residual": [],
        "flag": []
    }

    for step in range(steps):
        t = step * dt

        V_real = hvdc.V
        V_measured = attack.apply(V_real, t)

        I_in = controller.compute_current(V_measured)

        V_est = observer.predict(I_in, I_out, dt)

        hvdc.step(I_in, I_out, dt)

        residual, flag1 = detector.residual_check(V_real, V_measured)
        obs_residual, flag2 = detector.observer_check(V_est, V_measured)

        flag = flag1 or flag2

        results["time"].append(t)
        results["V_real"].append(V_real)
        results["V_measured"].append(V_measured)
        results["V_est"].append(V_est)
        results["residual"].append(residual)
        results["obs_residual"].append(obs_residual)
        results["flag"].append(flag)

    return results