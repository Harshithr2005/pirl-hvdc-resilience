"""
Comprehensive Metrics Framework for HVDC Cyber-Resilience Evaluation

This module provides centralized metrics calculation for all evaluation scripts,
ensuring consistency across baseline, physics-informed RL, and black-box comparisons.
"""

import numpy as np
from typing import Dict, List, Tuple


class MetricsTracker:
    """
    Track and compute comprehensive metrics for HVDC system performance
    """
    
    def __init__(self):
        self.voltages = []
        self.alarms = []
        self.alphas = []
        self.attacks = []
        self.detections = []
        self.voltage_errors = []
        self.success_episodes = 0
        self.total_episodes = 0
        
    def reset(self):
        """Reset tracking for new episode"""
        self.voltages = []
        self.alarms = []
        self.alphas = []
        self.attacks = []
        self.detections = []
        self.voltage_errors = []
        
    def add_step(self,
                 voltage: float,
                 alarm: int,
                 alpha: float,
                 attack_magnitude: float,
                 detection: int,
                 voltage_error: float):
        """Add a timestep's metrics"""
        self.voltages.append(voltage)
        self.alarms.append(alarm)
        self.alphas.append(alpha)
        self.attacks.append(attack_magnitude)
        self.detections.append(detection)
        self.voltage_errors.append(voltage_error)
        
    def mark_episode_complete(self, success: bool):
        """Mark episode as success or failure"""
        self.total_episodes += 1
        if success:
            self.success_episodes += 1
    
    # ==================== POWER & VOLTAGE METRICS ====================
    
    def compute_power_throughput(self, target_voltage: float = 400.0,
                                tolerance: float = 10.0) -> float:
        """
        Compute power throughput as percentage of timesteps within acceptable voltage range
        
        Power throughput = (timesteps with |V - V_target| < tolerance) / total_timesteps
        """
        if len(self.voltages) == 0:
            return 0.0
        
        acceptable = sum(1 for v in self.voltages 
                        if abs(v - target_voltage) < tolerance)
        return 100.0 * acceptable / len(self.voltages)
    
    def compute_voltage_mae(self, target_voltage: float = 400.0) -> float:
        """Compute mean absolute error of voltage from target"""
        if len(self.voltage_errors) == 0:
            return float('inf')
        return float(np.mean(self.voltage_errors))
    
    def compute_voltage_mse(self, target_voltage: float = 400.0) -> float:
        """Compute mean squared error of voltage from target"""
        if len(self.voltage_errors) == 0:
            return float('inf')
        return float(np.mean(np.array(self.voltage_errors) ** 2))
    
    def compute_voltage_overshoot(self) -> float:
        """Compute maximum voltage overshoot above nominal"""
        if len(self.voltages) == 0:
            return 0.0
        return max(0.0, max(self.voltages) - 400.0)
    
    def compute_voltage_undershoot(self) -> float:
        """Compute maximum voltage undershoot below nominal"""
        if len(self.voltages) == 0:
            return 0.0
        return max(0.0, 400.0 - min(self.voltages))
    
    # ==================== DETECTION METRICS ====================
    
    def compute_detection_rate(self) -> float:
        """
        Compute detection rate = detections / true attacks
        
        Assumes alarm=1 indicates attack was present
        """
        if len(self.alarms) == 0:
            return 0.0
        
        true_attacks = sum(1 for alarm in self.alarms if alarm == 1)
        if true_attacks == 0:
            return 100.0  # Perfect in case of no attacks
        
        true_detections = sum(1 for (alarm, detection) in zip(self.alarms, self.detections)
                             if alarm == 1 and detection == 1)
        return 100.0 * true_detections / true_attacks
    
    def compute_false_positive_rate(self) -> float:
        """
        Compute false positive rate = false alarms / normal operation periods
        
        False positive = alarm triggered when no attack present
        """
        if len(self.alarms) == 0:
            return 0.0
        
        normal_periods = sum(1 for alarm in self.alarms if alarm == 0)
        if normal_periods == 0:
            return 0.0  # No opportunity for false positives
        
        false_positives = sum(1 for (alarm, detection) in zip(self.alarms, self.detections)
                             if alarm == 0 and detection == 1)
        return 100.0 * false_positives / normal_periods
    
    def compute_missed_detection_rate(self) -> float:
        """
        Compute missed detection rate = missed attacks / true attacks
        
        Missed = attack present but not detected
        """
        if len(self.alarms) == 0:
            return 0.0
        
        true_attacks = sum(1 for alarm in self.alarms if alarm == 1)
        if true_attacks == 0:
            return 0.0  # No attacks to miss
        
        missed = sum(1 for (alarm, detection) in zip(self.alarms, self.detections)
                    if alarm == 1 and detection == 0)
        return 100.0 * missed / true_attacks
    
    def compute_f1_score(self) -> float:
        """
        Compute F1 score for attack detection
        F1 = 2 * (precision * recall) / (precision + recall)
        """
        if len(self.alarms) == 0:
            return 0.0
        
        # True positives: alarm=1 and detection=1
        # False positives: alarm=0 and detection=1
        # False negatives: alarm=1 and detection=0
        
        true_positives = sum(1 for (a, d) in zip(self.alarms, self.detections)
                            if a == 1 and d == 1)
        false_positives = sum(1 for (a, d) in zip(self.alarms, self.detections)
                             if a == 0 and d == 1)
        false_negatives = sum(1 for (a, d) in zip(self.alarms, self.detections)
                             if a == 1 and d == 0)
        
        if (true_positives + false_positives) == 0:
            precision = 0.0
        else:
            precision = true_positives / (true_positives + false_positives)
        
        if (true_positives + false_negatives) == 0:
            recall = 0.0
        else:
            recall = true_positives / (true_positives + false_negatives)
        
        if (precision + recall) == 0:
            return 0.0
        
        f1 = 2 * (precision * recall) / (precision + recall)
        return float(f1)
    
    # ==================== CONTROL METRICS ====================
    
    def compute_alpha_switching_rate(self) -> float:
        """
        Compute how often the blending factor alpha changes significantly
        Rate = number of switches / total timesteps
        """
        if len(self.alphas) <= 1:
            return 0.0
        
        # Consider a switch if alpha changes by more than 0.1
        switches = sum(1 for i in range(1, len(self.alphas))
                      if abs(self.alphas[i] - self.alphas[i-1]) > 0.1)
        return 100.0 * switches / len(self.alphas)
    
    def compute_avg_alpha(self) -> float:
        """Compute average blending factor (estimate reliance)"""
        if len(self.alphas) == 0:
            return 0.0
        return float(np.mean(self.alphas))
    
    def compute_alpha_variance(self) -> float:
        """Compute variance of alpha (control stability)"""
        if len(self.alphas) <= 1:
            return 0.0
        return float(np.var(self.alphas))
    
    # ==================== RESPONSE TIME METRICS ====================
    
    def compute_attack_response_time(self, attack_start_step: int = 1000) -> float:
        """
        Compute time to detect attack after injection
        Response time = first detection step - attack start step
        """
        if attack_start_step >= len(self.detections):
            return float('inf')
        
        for i in range(attack_start_step, len(self.detections)):
            if self.detections[i] == 1:
                return float(i - attack_start_step) * 0.0001  # Convert steps to seconds
        
        return float('inf')  # Attack not detected
    
    def compute_recovery_time(self, target_voltage: float = 400.0,
                            tolerance: float = 10.0,
                            attack_end_step: int = None) -> float:
        """
        Compute time for voltage to stabilize after attack
        Recovery = time until voltage within tolerance of target
        """
        if attack_end_step is None:
            attack_end_step = len(self.voltages)
        
        if attack_end_step >= len(self.voltages):
            return float('inf')
        
        for i in range(attack_end_step, len(self.voltages)):
            if abs(self.voltages[i] - target_voltage) < tolerance:
                return float(i - attack_end_step) * 0.0001  # Convert to seconds
        
        return float('inf')  # Did not recover
    
    # ==================== AGGREGATE METRICS ====================
    
    def compute_all_metrics(self) -> Dict[str, float]:
        """Compute all metrics at once"""
        return {
            # Power & Voltage
            "power_throughput_pct": self.compute_power_throughput(),
            "voltage_mae": self.compute_voltage_mae(),
            "voltage_mse": self.compute_voltage_mse(),
            "voltage_overshoot": self.compute_voltage_overshoot(),
            "voltage_undershoot": self.compute_voltage_undershoot(),
            
            # Detection  
            "detection_rate_pct": self.compute_detection_rate(),
            "false_positive_rate_pct": self.compute_false_positive_rate(),
            "missed_detection_rate_pct": self.compute_missed_detection_rate(),
            "f1_score": self.compute_f1_score(),
            
            # Control
            "alpha_switching_rate_pct": self.compute_alpha_switching_rate(),
            "avg_alpha": self.compute_avg_alpha(),
            "alpha_variance": self.compute_alpha_variance(),
            
            # Episode Success Rate
            "success_rate_pct": 100.0 * self.success_episodes / max(1, self.total_episodes)
        }


def format_metrics_report(metrics: Dict[str, float],
                         title: str = "Metrics Report") -> str:
    """Format metrics dictionary into readable report"""
    report = f"\n{'='*70}\n{title}\n{'='*70}\n"
    
    report += "\n--- Power & Voltage Control ---\n"
    report += f"Power Throughput: {metrics.get('power_throughput_pct', 0):.2f}%\n"
    report += f"Voltage MAE: {metrics.get('voltage_mae', 0):.4f} V\n"
    report += f"Voltage MSE: {metrics.get('voltage_mse', 0):.4f} V²\n"
    report += f"Voltage Overshoot: {metrics.get('voltage_overshoot', 0):.2f} V\n"
    report += f"Voltage Undershoot: {metrics.get('voltage_undershoot', 0):.2f} V\n"
    
    report += "\n--- Attack Detection ---\n"
    report += f"Detection Rate: {metrics.get('detection_rate_pct', 0):.2f}%\n"
    report += f"False Positive Rate: {metrics.get('false_positive_rate_pct', 0):.2f}%\n"
    report += f"Missed Detection Rate: {metrics.get('missed_detection_rate_pct', 0):.2f}%\n"
    report += f"F1 Score: {metrics.get('f1_score', 0):.4f}\n"
    
    report += "\n--- Control Behavior ---\n"
    report += f"Alpha Switching Rate: {metrics.get('alpha_switching_rate_pct', 0):.2f}%\n"
    report += f"Average Alpha (Estimate Reliance): {metrics.get('avg_alpha', 0):.4f}\n"
    report += f"Alpha Variance (Stability): {metrics.get('alpha_variance', 0):.6f}\n"
    
    report += "\n--- Episode Performance ---\n"
    report += f"Success Rate: {metrics.get('success_rate_pct', 0):.2f}%\n"
    
    report += f"\n{'='*70}\n"
    return report


if __name__ == "__main__":
    # Example usage
    tracker = MetricsTracker()
    
    # Simulate some data
    for i in range(100):
        v = 400.0 + 5.0 * np.sin(0.1 * i)
        tracker.add_step(
            voltage=v,
            alarm=1 if 20 < i < 60 else 0,
            alpha=0.5 + 0.3 * np.sin(0.05 * i),
            attack_magnitude=9.0 if 20 < i < 60 else 0.0,
            detection=1 if i > 25 and i < 60 else 0,
            voltage_error=abs(v - 400.0)
        )
    
    tracker.mark_episode_complete(success=True)
    
    metrics = tracker.compute_all_metrics()
    print(format_metrics_report(metrics, "Example Metrics Report"))
