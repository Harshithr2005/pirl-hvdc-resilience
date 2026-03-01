import matplotlib.pyplot as plt

def plot_results(results, attack_name):

    time = results["time"]

    plt.figure(figsize=(10,8))

    plt.subplot(3,1,1)
    plt.plot(time, results["V_real"], label="Real")
    plt.plot(time, results["V_measured"], '--', label="Measured")
    plt.plot(time, results["V_est"], ':', label="Estimated")
    plt.legend()
    plt.title(f"Attack: {attack_name}")
    plt.grid()

    plt.subplot(3,1,2)
    plt.plot(time, results["residual"], label="Residual")
    plt.plot(time, results["obs_residual"], label="Observer Residual")
    plt.legend()
    plt.grid()

    plt.subplot(3,1,3)
    plt.plot(time, results["flag"], label="Detection Flag")
    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.show()