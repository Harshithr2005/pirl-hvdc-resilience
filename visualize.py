import matplotlib.pyplot as plt

def plot_results(time, V_real, V_measured, residual, attack_name):

    plt.figure(figsize=(10,6))

    # Voltage plot
    plt.subplot(2,1,1)
    plt.plot(time, V_real, label="Real Voltage")
    plt.plot(time, V_measured, linestyle="--", label="Measured Voltage")
    plt.axhline(400, color="black", linestyle=":", label="Reference")
    plt.ylabel("Voltage")
    plt.title(f"Attack: {attack_name}")
    plt.legend()
    plt.grid()

    # Residual plot
    plt.subplot(2,1,2)
    plt.plot(time, residual, color="red")
    plt.ylabel("Residual (Real - Measured)")
    plt.xlabel("Time (s)")
    plt.grid()

    plt.tight_layout()
    plt.show()