import numpy as np
import matplotlib.pyplot as plt
from state_space import MTDCStateSpace
from kalman import KalmanFilter
from attack import FDIAttack


def main():

    dt = 0.0001
    model = MTDCStateSpace(dt=dt)

    # Measurement matrix (only Vdc measured)
    C = np.array([[1, 0, 0, 0]])

    # Process noise covariance
    Q = np.eye(4) * 1e-5

    # Measurement noise covariance (important tuning)
    R = np.array([[0.5]])

    kf = KalmanFilter(model.A_d, model.b_d, C, Q, R)

    # Attack configuration
    attack = FDIAttack(
        attack_type="bias",
        magnitude=20.0,
        start_time=2.0,
        dt=dt
    )

    steps = 60000

    V_true = []
    V_est = []
    residuals = []
    J_values = []
    alarms = []

    chi_square_threshold = 6.63  # 99% confidence for 1 DOF

    for step in range(steps):

        x = model.step()

        # True measurement + noise
        y_clean = x[0] + np.random.normal(0, 0.05)

        # Apply attack
        y = attack.apply(y_clean, step)

        # Kalman steps
        kf.predict()
        residual, S = kf.update(y)

        # Chi-square detection statistic
        J = (residual ** 2) / S

        alarm = 1 if J > chi_square_threshold else 0

        # Store data
        V_true.append(x[0])
        V_est.append(kf.x_hat[0])
        residuals.append(residual)
        J_values.append(J)
        alarms.append(alarm)

    # -------- PLOTS --------

    plt.figure(figsize=(10, 6))
    plt.plot(V_true, label="True Vdc")
    plt.plot(V_est, label="Estimated Vdc")
    plt.title("Kalman State Estimation Under FDI Attack")
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(10, 4))
    plt.plot(J_values)
    plt.axhline(chi_square_threshold, color="r", linestyle="--")
    plt.title("Chi-Square Detection Statistic")
    plt.grid()
    plt.show()

    plt.figure(figsize=(10, 4))
    plt.plot(alarms)
    plt.title("Detection Alarm (1 = Attack Detected)")
    plt.grid()
    plt.show()


if __name__ == "__main__":
    main()