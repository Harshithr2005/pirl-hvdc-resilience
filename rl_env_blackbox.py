import gymnasium as gym
from gymnasium import spaces
import numpy as np

from plant import MTDCPlant
from controller import DroopController
from kalman import KalmanFilter
from attack import FDIAttack
from state_space import MTDCStateSpace


class HVDCEnvBlackBox(gym.Env):
    """
    Black-Box RL Environment (Baseline)
    
    This is a standard data-driven RL environment WITHOUT physics-informed
    reward design. Used to demonstrate how much the physics component
    improves over pure deep RL.
    
    Standard reward = voltage error only
    """

    def __init__(self):

        super(HVDCEnvBlackBox, self).__init__()

        self.dt = 0.0001

        self.plant = MTDCPlant(self.dt)
        self.controller = DroopController()

        ss = MTDCStateSpace(self.dt)

        C = np.array([[1, 0, 0, 0]])
        Q = np.eye(4) * 1e-5
        R = np.array([[0.5]])

        self.kf = KalmanFilter(ss.A_d, ss.b_d, C, Q, R)

        # Adaptive Kalman tuning parameters
        self.Q_nominal = np.eye(4) * 1e-5
        self.R_nominal = np.array([[0.5]])
        self.Q_attack = np.eye(4) * 1e-3
        self.R_attack = np.array([[2.0]])

        self.chi_threshold = 6.63

        # Attack configuration (same as physics version for fair comparison)
        self.attack = FDIAttack("bias", 12, 2.0, self.dt)

        # action = alpha
        self.action_space = spaces.Box(
            low=np.array([0.0]),
            high=np.array([1.0]),
            dtype=np.float32
        )

        # observation space - MINIMAL features (black-box shouldn't know physics)
        # Only: measurement, estimate, detection alarm, blending factor
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(4,),
            dtype=np.float32
        )

        self.alpha_prev = 0.0
        self.V_prev = 400.0
        self.alarm_prev = 0
        self.step_count = 0
        
        # Episode termination
        self.max_episode_steps = 60000  # 6 seconds at dt=0.0001
        
        # Environmental realism parameters
        self.measurement_noise_std = 2.0  # ±2V realistic measurement noise

    def reset(self, seed=None, options=None):

        self.plant = MTDCPlant(self.dt)
        self.kf.x_hat = np.array([400.0, 1.5, 1.7, 1.8])
        self.kf.P = np.eye(4) * 1.0

        self.step_count = 0
        self.alpha_prev = 0.0
        self.V_prev = 400.0
        self.alarm_prev = 0

        obs = np.zeros(4, dtype=np.float32)

        return obs, {}

    def step(self, action):

        alpha = float(action[0])

        true_state = self.plant.x
        V_true = true_state[0]

        # Measurement with realistic sensor noise (±2V)
        y_clean = V_true + np.random.normal(0, self.measurement_noise_std)
        y_attack = self.attack.apply(y_clean, self.step_count)

        # ADAPTIVE KALMAN TUNING: Adjust Q and R based on previous alarm state
        if self.alarm_prev == 1:
            self.kf.Q = self.Q_attack
            self.kf.R = self.R_attack
        else:
            self.kf.Q = self.Q_nominal
            self.kf.R = self.R_nominal

        # Kalman
        self.kf.predict()
        residual, S = self.kf.update(y_attack)

        J = (residual ** 2) / S
        alarm = 1 if J > self.chi_threshold else 0

        V_est = self.kf.x_hat[0]

        # Blending
        V_used = alpha * V_est + (1 - alpha) * y_attack

        Vc1, Vc2, Vc3 = self.controller.compute(V_used)

        self.plant.step(Vc1, Vc2, Vc3)

        # ========================================
        # STANDARD (BLACK-BOX) REWARD
        # ========================================
        # Only voltage error, no physics component
        voltage_error = abs(self.plant.x[0] - 400.0)
        
        # Basic reward: penalize voltage deviation
        reward = -5.0 * voltage_error
        
        # Small penalty for switching
        reward -= 0.05 * abs(alpha - self.alpha_prev)
        
        # Simple heuristic: if alarm, prefer estimate; else prefer sensor
        if alarm == 1:
            reward += 0.3 * alpha
        else:
            reward -= 0.1 * alpha
        
        # IMPORTANT: Normalize rewards for stable training
        # Same scale as physics-informed for fair comparison
        reward = reward / 10000.0

        self.alpha_prev = alpha
        self.V_prev = self.plant.x[0]
        self.alarm_prev = alarm
        self.step_count += 1

        # MINIMAL observation - black-box should NOT have physics info
        obs = np.array([
            y_attack,           # 0: Raw measurement
            V_est,              # 1: Kalman estimate (still available to all)
            float(alarm),       # 2: Detection flag
            alpha               # 3: Previous action
        ], dtype=np.float32)

        terminated = False
        truncated = self.step_count >= self.max_episode_steps

        return obs, reward, terminated, truncated, {
            "voltage_error": float(voltage_error),
            "alarm": int(alarm)
        }
