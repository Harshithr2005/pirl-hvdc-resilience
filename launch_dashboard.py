"""
Quick Start Guide for Dashboard UI

This script sets up and launches the professional dashboard UI
"""

import subprocess
import sys
import os

def check_dependencies():
    """Check if required packages are installed"""
    required = ['streamlit', 'plotly', 'pandas', 'pillow']
    missing = []
    
    for package in required:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    
    return missing

def install_dependencies():
    """Install missing dependencies"""
    missing = check_dependencies()
    
    if missing:
        print("\n📦 Installing missing dependencies...")
        print(f"   Packages: {', '.join(missing)}")
        
        try:
            subprocess.check_call([
                'uv', 'pip', 'install',
                'streamlit', 'plotly', 'pandas', 'pillow'
            ])
            print("✓ Dependencies installed successfully\n")
        except subprocess.CalledProcessError as e:
            print(f"✗ Failed to install dependencies: {e}")
            return False
    else:
        print("✓ All dependencies already installed\n")
    
    return True

def main():
    print("\n" + "="*80)
    print("PHYSICS-INFORMED RL DASHBOARD - SETUP & LAUNCHER")
    print("="*80)
    
    # Check if visualizations exist
    print("\n📊 Checking for generated visualizations...")
    
    required_files = [
        'results/dashboard_overview.png',
        'results/performance_heatmaps.png',
        'results/recovery_analysis.png',
        'results/state_trajectories.png',
        'results/training_progress.png',
        'results/metrics_table.json',
        'results/metrics_table.csv'
    ]
    
    missing_files = [f for f in required_files if not os.path.exists(f)]
    
    if missing_files:
        print("\n⚠️  Missing visualization files:")
        for f in missing_files:
            print(f"   - {f}")
        print("\n💡 Run this first to generate visualizations:")
        print("   $ python visualizations.py")
        print("\nThen run the other analysis scripts:")
        print("   $ python -m tests.test_scalability.py")
        print("   $ python -m tests.test_sensitivity.py")
        return
    
    print("✓ All visualization files found\n")
    
    # Install dependencies
    if not install_dependencies():
        return
    
    # Launch dashboard
    print("\n🚀 Launching Streamlit Dashboard...")
    print("   Opening in browser: http://localhost:8501")
    print("\n   Press Ctrl+C to stop the server\n")
    
    try:
        subprocess.run(['streamlit', 'run', 'ui_dashboard.py'])
    except KeyboardInterrupt:
        print("\n\n✓ Dashboard stopped")
    except Exception as e:
        print(f"\n✗ Error launching dashboard: {e}")

if __name__ == "__main__":
    main()
