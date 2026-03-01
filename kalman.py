import numpy as np


class KalmanFilter:
    def __init__(self, A, b, C, Q, R):

        self.A = A
        self.b = b
        self.C = C

        self.Q = Q
        self.R = R

        self.n = A.shape[0]

        # Initialize state near nominal operating point
        self.x_hat = np.array([400.0, 1.5, 1.7, 1.8])
        self.P = np.eye(self.n) * 1.0

    def predict(self):

        self.x_hat = self.A @ self.x_hat + self.b
        self.P = self.A @ self.P @ self.A.T + self.Q

    def update(self, y):

        # Innovation covariance
        S = self.C @ self.P @ self.C.T + self.R

        # Kalman gain
        K = self.P @ self.C.T @ np.linalg.inv(S)

        # Residual
        residual = y - self.C @ self.x_hat

        # State update
        self.x_hat = self.x_hat + (K @ residual).flatten()

        # Covariance update
        I = np.eye(self.n)
        self.P = (I - K @ self.C) @ self.P

        return residual.item(), S.item()