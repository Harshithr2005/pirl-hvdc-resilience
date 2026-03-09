import gymnasium as gym
from gymnasium import spaces
import numpy as np

from plant import MTDCPlant
from controller import DroopController
from kalman import KalmanFilter
from attack import FDIAttack
from state_space import MTDCStateSpace


class HVDCEnv(gym.Env):
    """
    Physics-Informed RL Environment for MTDC Self-Healing
    
    The reward function incorporates state-space physics validation to penalize
    sensor measurements that violate the DC-link fundamental equations.
    """

    def __init__(self):

        super(HVDCEnv, self).__init__()

        self.dt = 0.0001

        # Plant (true system)
        self.plant = MTDCPlant(self.dt)
        
        # Controller
        self.controller = DroopController()

        # State-space model for physics validation
        self.ss = MTDCStateSpace(self.dt)

        # Measurement matrix (only Vdc is measured)
        self.C = np.array([[1, 0, 0, 0]])
        
        # Kalman Filter with INCREASED covariances for less sensitivity
        Q = np.eye(4) * 1e-4  # INCREASED from 1e-5 (more process noise)
        R = np.array([[1.0]])   # INCREASED from 0.5 (more measurement noise)
        
        self.kf = KalmanFilter(self.ss.A_d, self.ss.b_d, self.C, Q, R)
        
        # Adaptive Kalman tuning parameters - ADJUSTED for new base values
        self.Q_nominal = np.eye(4) * 1e-4  # Match base Q
        self.R_nominal = np.array([[1.0]])  # Match base R
        self.Q_attack = np.eye(4) * 1e-2  # Increased when attack detected
        self.R_attack = np.array([[3.0]])  # Increased when attack detected
        self.Q_strong_attack = np.eye(4) * 1e-1  # For very strong attacks
        self.R_strong_attack = np.array([[5.0]])  # For very strong attacks

        # Attack configuration - FIXED magnitude for stable training
        self.attack = FDIAttack("bias", 15, 2.0, self.dt)  # FIXED at 15V

        # Detection threshold - SIGNIFICANTLY INCREASED to reduce false positives
        # Chi-square 1 DOF: 6.63 = 99%, 9.21 = 99.9%, 15.1 = 99.99%, 21.0 = 99.999%
        self.chi_threshold = 15.1  # INCREASED to 99.99% confidence

        # Reward weights - FINAL TUNING
        self.w_voltage = 18.0         # REDUCED: Less voltage penalty
        self.w_physics = 10.0         # MODERATE: Balanced physics enforcement
        self.w_smoothness = 0.15      # MODERATE: Some switching penalty
        self.w_recovery = 6.0         # MODERATE: Recovery incentive

        # action = alpha (blending factor)
        self.action_space = spaces.Box(
            low=np.array([0.0]),
            high=np.array([1.0]),
            dtype=np.float32
        )

        # observation space = [y_attack, V_est, residual, alarm, alpha, dVdc, normalized_residual, I1, I2, I3, total_current, attack_estimate]
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(12,),
            dtype=np.float32
        )

        self.alpha_prev = 0.0
        self.step_count = 0
        self.V_prev = 400.0
        self.alarm_prev = 0
        
        # Episode termination
        self.max_episode_steps = 60000  # 6 seconds at dt=0.0001, enough for attack+recovery
        
        # Environmental realism parameters
        self.measurement_noise_std = 2.0  # ±2V realistic measurement noise (was 0.5V)
        self.wind_variation_magnitude = 0.15  # ±15% power fluctuation

    def reset(self, seed=None, options=None):

        self.plant = MTDCPlant(self.dt)
        self.kf.x_hat = np.array([400.0, 1.5, 1.7, 1.8])
        self.kf.P = np.eye(4) * 1.0

        self.step_count = 0
        self.alpha_prev = 0.0
        self.V_prev = 400.0
        self.alarm_prev = 0  # Initialize for adaptive tuning

        obs = np.zeros(12, dtype=np.float32)

        return obs, {}

    def _compute_physics_consistency_error(self, y_meas, x_est, S):
        """
        Physics Validation: LESS SENSITIVE calculation
        """
        if S > 0:
            raw_residual = float(abs(y_meas - x_est) / np.sqrt(S))
        else:
            raw_residual = 0.0
        
        # REDUCED sensitivity: square root instead of log
        normalized_residual = np.sqrt(raw_residual)  # Less aggressive than log1p
        
        # Ensure bounded for stable training
        return max(0.0, min(normalized_residual, 3.0))  # Reduced max from 4.0

    def step(self, action):

        alpha = float(action[0])

        # True system state
        true_state = self.plant.x
        V_true = true_state[0]

        # Measurement: add REALISTIC sensor noise (±2V, not just 0.5V)
        sensor_noise = np.random.normal(0, self.measurement_noise_std)
        y_clean = V_true + sensor_noise
        
        # Curriculum learning: Gradually increase attack difficulty
        # REMOVED: Fixed attack magnitude for stable training

        # Attack injection
        y_attack = self.attack.apply(y_clean, self.step_count)

        # Kalman Filter: Physics-based state estimation
        self.kf.predict()
        residual, S = self.kf.update(y_attack)

        # ADAPTIVE KALMAN TUNING: Adjust Q and R based on estimated attack strength for next step
        if abs(residual) > 10.0:
            # Very strong attack: use highest uncertainty
            self.kf.Q = self.Q_strong_attack
            self.kf.R = self.R_strong_attack
        elif abs(residual) > 5.0:
            # Strong attack detected: increase Q (process uncertainty), increase R (measurement uncertainty)
            self.kf.Q = self.Q_attack
            self.kf.R = self.R_attack
        else:
            # Normal operation: use nominal values
            self.kf.Q = self.Q_nominal
            self.kf.R = self.R_nominal

        # Attack magnitude estimation feature
        attack_estimate = residual / (1 - alpha + 1e-3)

        # Chi-square detection statistic
        J = (residual ** 2) / S
        alarm = 1 if J > self.chi_threshold else 0

        # State estimate from Kalman
        V_est = self.kf.x_hat[0]

        # ========================================
        # PHYSICS-INFORMED REWARD COMPUTATION
        # ========================================

        # 1. Voltage control objective (PRIMARY)
        voltage_error = abs(self.plant.x[0] - 400.0)
        reward_voltage = -self.w_voltage * voltage_error

        # 2. Physics validation component (CORE INNOVATION)
        # The Kalman residual indicates measurement-physics inconsistency
        # Large residual = measurement violates state-space physics
        # Agent should trust estimate (high alpha) when residual is large
        physics_inconsistency = self._compute_physics_consistency_error(
            y_attack, V_est, S
        )
        
        # IMPROVED: Physics penalty is now adaptive
        # When physics inconsistency is HIGH:
        #   - Penalize LOW alpha (using wrong measurement)
        #   - Reward HIGH alpha (trusting estimate)
        # When physics inconsistency is LOW:
        #   - Penalize HIGH alpha (unnecessary switching)
        #   - Reward LOW alpha (using reliable measurement)
        
        # IMPROVED: Add current conservation check to physics penalty
        # Real HVDC: I1 + I2 + I3 ≈ I_load (current conservation)
        I1, I2, I3 = self.plant.x[1], self.plant.x[2], self.plant.x[3]
        total_current = I1 + I2 + I3
        current_imbalance = abs(total_current - self.plant.I_load) / (self.plant.I_load + 1e-3)
        
        # Combined physics metric: both voltage residual AND current balance
        combined_physics = physics_inconsistency + 0.5 * current_imbalance
        
        if combined_physics > 1.2:  # MODERATE threshold
            # High inconsistency: measurement is wrong, must use estimate
            physics_penalty = self.w_physics * (1.0 - alpha) * combined_physics
            reward_physics = -physics_penalty  # Penalize low alpha
        else:
            # Low inconsistency: measurement ok, no need to switch
            physics_penalty = self.w_physics * alpha * 0.08  # Moderate penalty
            reward_physics = -physics_penalty

        # 3. Smoothness reward (prevent rapid alpha oscillations)
        alpha_change = abs(alpha - self.alpha_prev)
        reward_smoothness = -self.w_smoothness * alpha_change

        # 4. Recovery reward (encourage FAST voltage recovery toward setpoint)
        # IMPROVED: Add time-based bonus for quick recovery
        voltage_recovery = abs(self.V_prev - 400.0) - abs(self.plant.x[0] - 400.0)
        base_recovery = self.w_recovery * max(0.0, voltage_recovery)
        
        # Time-based bonus: stronger reward if recovery happens quickly
        # This incentivizes fast response, not just eventual recovery
        current_voltage_error = abs(self.plant.x[0] - 400.0)
        time_factor = 1.0 / (1.0 + 0.001 * self.step_count)  # Bonus decreases over time
        if current_voltage_error < 5.0:  # If recovered to acceptable level
            recovery_bonus = self.w_recovery * 2.0 * time_factor  # Moderate multiplier
        else:
            recovery_bonus = 0.0
        
        reward_recovery = base_recovery + recovery_bonus

        # Intelligent alarm response - MODERATE rewards
        alarm_response = 0.0
        if alarm == 1:
            # When attack detected, reward trusting estimate
            alarm_response = 0.6 * alpha
        else:
            # When no attack, reward using measurement
            alarm_response = 0.25 * (1.0 - alpha)

        # Total reward
        total_reward = (
            reward_voltage +
            reward_physics +
            reward_smoothness +
            reward_recovery +
            alarm_response
        )
        
        # IMPORTANT: Normalize rewards for stable training
        # Without normalization, rewards are ~-1M per episode, destabilizing PPO learning
        # Divide by 10000 to get reasonable scale: ~-100 per step
        total_reward = total_reward / 10000.0

        # Apply blending strategy
        V_used = alpha * V_est + (1.0 - alpha) * y_attack

        # Droop control with blended voltage
        Vc1, Vc2, Vc3 = self.controller.compute(V_used)

        # Plant update
        self.plant.step(Vc1, Vc2, Vc3)

        # Rate of voltage change (BEFORE updating V_prev)
        dVdc = (self.plant.x[0] - self.V_prev) / self.dt

        # Update state tracking
        self.alpha_prev = alpha
        self.V_prev = self.plant.x[0]
        self.alarm_prev = alarm  # Store for next step adaptive tuning
        self.step_count += 1

        # Extract currents from plant state
        I1, I2, I3 = self.plant.x[1], self.plant.x[2], self.plant.x[3]
        total_current = I1 + I2 + I3

        # Extended observation space with physics-aware features (12 features)
        obs = np.array([
            y_attack,                    # 0: Raw measurement
            V_est,                       # 1: Kalman estimate
            residual,                    # 2: Innovation (physics inconsistency signal)
            float(alarm),                # 3: Detection alarm
            alpha,                       # 4: Current blending factor
            dVdc,                        # 5: Rate of voltage change (physics feature)
            physics_inconsistency,       # 6: Normalized residual (physics validation metric)
            I1,                          # 7: Converter 1 current
            I2,                          # 8: Converter 2 current
            I3,                          # 9: Converter 3 current
            total_current,               # 10: Total current (physics constraint)
            attack_estimate              # 11: Attack magnitude estimation
        ], dtype=np.float32)

        # Episode termination: truncate after max steps
        terminated = False
        truncated = self.step_count >= self.max_episode_steps

        return obs, total_reward, terminated, truncated, {
            "voltage_error": float(voltage_error),
            "physics_inconsistency": float(physics_inconsistency),
            "alarm": int(alarm),
            "alpha": float(alpha)
        }