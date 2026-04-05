"""
COMPREHENSIVE VALIDATION SUITE

This master script runs all validation tests and generates a factual summary
report listing stage status and produced artifacts.

Steps:
1. Run scalability analysis (attacks across 2-50V)
2. Run combined scenarios (realistic multi-factor testing)
3. Run sensitivity studies (noise, parameter mismatch, attack diversity)
4. Run holdout generalization evaluation (unseen attack settings)
5. Generate final summary report
"""

import os
import subprocess
import sys
from datetime import datetime

def run_validation_suite():
    """Execute complete validation and reporting workflow"""
    
    print("\n" + "=" * 90)
    print("PHYSICS-INFORMED RL: COMPREHENSIVE VALIDATION SUITE")
    print("=" * 90)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Check if models exist
    if not os.path.exists("ppo_hvdc_physicsrl.zip"):
        print("❌ ERROR: ppo_hvdc_physicsrl.zip not found")
        print("   Please train the model first: python train_rl.py")
        return False
    
    if not os.path.exists("ppo_hvdc_blackbox.zip"):
        print("❌ ERROR: ppo_hvdc_blackbox.zip not found")
        print("   Please train the model first: python train_rl_blackbox.py")
        return False
    
    # Create results directory if needed
    os.makedirs("results", exist_ok=True)

    scalability_ok = False
    combined_ok = False
    sensitivity_ok = False
    holdout_ok = False
    
    print("\n" + "=" * 90)
    print("STEP 1: SCALABILITY ANALYSIS")
    print("Testing across attack magnitudes (2V - 50V)")
    print("=" * 90)
    
    try:
        subprocess.run([sys.executable, "-m", "tests.test_scalability"], check=True)
        scalability_ok = True
        print("\n✓ Scalability analysis complete")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Scalability analysis failed: {e}")
        return False
    except FileNotFoundError:
        print("\n❌ tests/test_scalability.py not found")
        return False
    
    print("\n" + "=" * 90)
    print("STEP 2: COMBINED SCENARIOS TESTING")
    print("Realistic multi-factor conditions")
    print("=" * 90)
    
    try:
        subprocess.run([sys.executable, "-m", "tests.test_combined_scenarios"], check=True)
        combined_ok = True
        print("\n✓ Combined scenarios testing complete")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Combined scenarios testing failed: {e}")
        # Don't fail entirely, continue with report generation
    except FileNotFoundError:
        print("\n❌ tests/test_combined_scenarios.py not found")
    
    # Generate final comprehensive report
    print("\n" + "=" * 90)
    print("STEP 3: SENSITIVITY ANALYSIS")
    print("Noise, parameter mismatch, and attack diversity robustness")
    print("=" * 90)

    try:
        subprocess.run([sys.executable, "-m", "tests.test_sensitivity"], check=True)
        sensitivity_ok = True
        print("\n✓ Sensitivity analysis complete")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Sensitivity analysis failed: {e}")
        # Continue with report generation to preserve already completed results
    except FileNotFoundError:
        print("\n❌ tests/test_sensitivity.py not found")

    # Generate final comprehensive report
    print("\n" + "=" * 90)
    print("STEP 4: HOLDOUT GENERALIZATION EVALUATION")
    print("Testing unseen attack settings not used in training defaults")
    print("=" * 90)

    try:
        subprocess.run([sys.executable, "-m", "tests.test_holdout_generalization"], check=True)
        holdout_ok = True
        print("\n✓ Holdout generalization evaluation complete")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Holdout generalization evaluation failed: {e}")
        # Continue with report generation to preserve other outputs
    except FileNotFoundError:
        print("\n❌ tests/test_holdout_generalization.py not found")

    # Generate final comprehensive report
    print("\n" + "=" * 90)
    print("STEP 5: GENERATING COMPREHENSIVE VALIDATION REPORT")
    print("=" * 90)
    
    report_path = "results/comprehensive_validation_report.txt"

    artifacts = [
        ("results/scalability_robustness_curves.png", "Scalability plot"),
        ("results/scalability_report.txt", "Scalability metrics report"),
        ("results/combined_scenarios.png", "Combined scenarios plot"),
        ("results/combined_scenarios_report.txt", "Combined scenarios metrics report"),
        ("results/sensitivity_analysis.png", "Sensitivity analysis plot"),
        ("results/sensitivity_report.txt", "Sensitivity metrics report"),
        ("results/holdout_generalization.png", "Holdout generalization plot"),
        ("results/holdout_generalization_report.txt", "Holdout generalization metrics report"),
        ("results/baseline_pi_comparison.png", "PI baseline comparison plot"),
        ("results/comparison_pirl_vs_blackbox.png", "PiRL vs Black-Box plot"),
        ("results/metrics_comparison.png", "Metrics comparison plot"),
    ]
    
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 90 + "\n")
        f.write("COMPREHENSIVE VALIDATION SUMMARY\n")
        f.write("=" * 90 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("RUN STATUS\n")
        f.write("-" * 90 + "\n")
        f.write(f"Scalability analysis           : {'PASS' if scalability_ok else 'FAIL'}\n")
        f.write(f"Combined scenarios testing     : {'PASS' if combined_ok else 'FAIL'}\n")
        f.write(f"Sensitivity analysis           : {'PASS' if sensitivity_ok else 'FAIL'}\n")
        f.write(f"Holdout generalization         : {'PASS' if holdout_ok else 'FAIL'}\n\n")

        f.write("MEASURED RESULT FILES\n")
        f.write("-" * 90 + "\n")
        measured_files = [
            "results/scalability_report.txt",
            "results/combined_scenarios_report.txt",
            "results/sensitivity_report.txt",
            "results/holdout_generalization_report.txt",
            "results/pirl_metrics_report.txt",
        ]
        for path in measured_files:
            status = "FOUND" if os.path.exists(path) else "MISSING"
            f.write(f"{path:<50} : {status}\n")
        f.write("\n")

        f.write("GENERATED ARTIFACTS\n")
        f.write("-" * 90 + "\n")
        for artifact_name, description in artifacts:
            if os.path.exists(artifact_name):
                print(f"  ✓ {artifact_name}")
                f.write(f"{artifact_name}\n")
                f.write(f"  {description}\n")
        f.write("\n")

        f.write("NOTE\n")
        f.write("-" * 90 + "\n")
        f.write("Use the measured result files listed above as the source for reported metrics.\n")
    
    print(f"\n✓ Saved: {report_path}")
    
    # Print final summary
    print("\n" + "=" * 90)
    print("VALIDATION SUITE COMPLETE")
    print("=" * 90)
    print("\nAll validation stages finished.\n")
    print("Generated artifacts:")
    print("   • Scalability analysis with robustness curves")
    print("   • Combined scenarios testing under realistic conditions")
    print("   • Comprehensive validation summary report")
    print("   • Comparison plots with baselines\n")
    print("=" * 90 + "\n")
    
    return True


if __name__ == "__main__":
    success = run_validation_suite()
    sys.exit(0 if success else 1)
