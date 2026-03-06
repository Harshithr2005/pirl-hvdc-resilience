import numpy as np


class FDIAttack:
    """
    False Data Injection Attack (FDIA) Simulator
    
    Supports multiple attack types:
    - bias: Constant offset attack
    - scaling: Percentage-based attack
    - replay: Delayed measurement replay
    - ramp: Gradually increasing bias (stealthy ramp attack)
    - stealthy: Physics-aware attack staying below detection threshold
    """
    
    def __init__(self,
                 attack_type="bias",
                 magnitude=20.0,
                 start_time=1.0,
                 dt=0.0001):
        """
        Parameters:
        -----------
        attack_type : str
            Type of attack to inject
        magnitude : float
            Attack magnitude (meaning depends on attack type)
        start_time : float
            Time in seconds when attack begins
        dt : float
            Sampling time step
        """
        self.attack_type = attack_type
        self.magnitude = magnitude
        self.start_step = int(start_time / dt)
        self.dt = dt
        self.current_step = 0

    def apply(self, y_true, step):
        """
        Apply attack to measurement at given step
        
        Parameters:
        -----------
        y_true : float
            True/clean measurement
        step : int
            Current simulation step
            
        Returns:
        --------
        y_attack : float
            Attacked measurement
        """
        self.current_step = step

        if step < self.start_step:
            return y_true

        if self.attack_type == "bias":
            # Constant offset attack
            return self._bias_attack(y_true)

        elif self.attack_type == "scaling":
            # Percentage-based scaling attack
            return self._scaling_attack(y_true)

        elif self.attack_type == "replay":
            # Delayed measurement replay
            return self._replay_attack(y_true)

        elif self.attack_type == "ramp":
            # Stealthy ramp attack - gradually increasing bias
            return self._ramp_attack(y_true)

        elif self.attack_type == "stealthy":
            # Physics-aware attack trying to evade detection
            return self._stealthy_attack(y_true)

        else:
            return y_true

    # ============================================
    # ATTACK IMPLEMENTATIONS
    # ============================================

    def _bias_attack(self, y_true):
        """Constant offset attack"""
        return y_true + self.magnitude

    def _scaling_attack(self, y_true):
        """Percentage-based scaling attack"""
        return y_true * (1 + self.magnitude / 100)

    def _replay_attack(self, y_true):
        """Replay attack - uses delayed/old measurement"""
        # Simple approximation: subtract a portion to simulate replay
        return y_true - self.magnitude * 0.5

    def _ramp_attack(self, y_true):
        """
        Stealthy Ramp Attack
        
        As mentioned in the project abstract: "stealthy ramp attacks"
        The attack gradually increases the bias over time to evade detection,
        reaching full magnitude after a ramp-up period.
        """
        # Ramp-up period: 10 seconds (100,000 steps at 0.0001 dt)
        ramp_steps = int(10.0 / self.dt)
        steps_since_start = self.current_step - self.start_step

        if steps_since_start < ramp_steps:
            # Linear ramp from 0 to full magnitude
            ramp_factor = steps_since_start / ramp_steps
            attack_magnitude = self.magnitude * ramp_factor
        else:
            # Full magnitude reached
            attack_magnitude = self.magnitude

        return y_true + attack_magnitude

    def _stealthy_attack(self, y_true):
        """
        Physics-Aware Stealthy Attack
        
        This attack tries to stay below the Kalman filter detection threshold
        by using a slowly varying bias that mimics process noise.
        """
        ramp_steps = int(10.0 / self.dt)
        steps_since_start = self.current_step - self.start_step

        if steps_since_start < ramp_steps:
            ramp_factor = steps_since_start / ramp_steps
        else:
            ramp_factor = 1.0

        # Use low-frequency oscillation to mimic model mismatch
        # Frequency: very slow (period ~50 seconds)
        oscillation_frequency = 2 * np.pi / (50.0 / self.dt)
        oscillation = self.magnitude * 0.3 * np.sin(oscillation_frequency * steps_since_start)

        # Add gradual ramp
        ramp_bias = self.magnitude * 0.5 * ramp_factor

        # Combine: ramp + small high-frequency noise
        attack_magnitude = ramp_bias + oscillation

        return y_true + attack_magnitude


# ============================================
# UTILITY FUNCTION
# ============================================

def create_attack_scenario(name, dt=0.0001):
    """
    Factory function to create predefined attack scenarios
    for benchmarking and reproducible experiments
    """
    scenarios = {
        "no_attack": FDIAttack("bias", 0.0, 100.0, dt),
        "weak_bias": FDIAttack("bias", 2.0, 2.0, dt),
        "strong_bias": FDIAttack("bias", 9.0, 2.0, dt),
        "ramp_attack": FDIAttack("ramp", 9.0, 2.0, dt),
        "stealthy_attack": FDIAttack("stealthy", 8.0, 2.0, dt),
        "scaling_attack": FDIAttack("scaling", 4.0, 2.0, dt),
    }
    return scenarios.get(name, scenarios["strong_bias"])