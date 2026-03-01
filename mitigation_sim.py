import numpy as np
import matplotlib.pyplot as plt

from plant import MTDCPlant
from controller import DroopController
from kalman import KalmanFilter
from attack import FDIAttack


def run_sim(mitigation=False):

    dt = 0.0001

    plant = MTDCPlant(dt=dt)
    controller = DroopController()

    # State-space matrices for Kalman
    from state_space import MTDCStateSpace
    ss = MTDCStateSpace(dt=dt)

    C = np.array([[1, 0, 0, 0]])
    Q = np.eye(4) * 1e-5
    R = np.array([[0.5]])

    kf = KalmanFilter(ss.A_d, ss.b_d, C, Q, R)

    attack = FDIAttack("bias", magnitude=20.0, start_time=2.0, dt=dt)

    steps = 60000

    V_trace = []
    alarm_trace = []

    chi_square_threshold = 6.63

    for step in range(steps):

        true_state = plant.x
        true_V = true_state[0]

        # Measurement + noise
        y_clean = true_V + np.random.normal(0, 0.05)
        y_attack = attack.apply(y_clean, step)

        # Kalman estimation
        kf.predict()
        residual, S = kf.update(y_attack)
        J = (residual ** 2) / S
        alarm = 1 if J > chi_square_threshold else 0

        # Mitigation logic
        if mitigation and alarm == 1:
            V_used = kf.x_hat[0]
        else:
            V_used = y_attack

        # Compute converter voltages
        Vc1, Vc2, Vc3 = controller.compute(V_used)

        plant.step(Vc1, Vc2, Vc3)

        V_trace.append(plant.x[0])
        alarm_trace.append(alarm)

    return V_trace, alarm_trace


def main():

    V_no_def, _ = run_sim(mitigation=False)
    V_mitig, alarms = run_sim(mitigation=True)

    plt.figure(figsize=(10,6))
    plt.plot(V_no_def, label="No Defense")
    plt.plot(V_mitig, label="Detection + Mitigation")
    plt.axhline(400, linestyle="--", color="black")
    plt.legend()
    plt.title("Voltage Under FDI Attack")
    plt.grid()
    plt.show()

    plt.figure(figsize=(10,4))
    plt.plot(alarms)
    plt.title("Detection Alarm")
    plt.grid()
    plt.show()


if __name__ == "__main__":
    main()