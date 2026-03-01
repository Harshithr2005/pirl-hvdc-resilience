import numpy as np
import matplotlib.pyplot as plt
from model import MTDCModel


def main():

    model = MTDCModel()

    steps = 100000

    V_trace = []

    for _ in range(steps):
        x = model.step()
        V_trace.append(x[0])

    plt.plot(V_trace)
    plt.axhline(400, linestyle="--", color="black")
    plt.title("3-Terminal MTDC Voltage Response (No Attack)")
    plt.xlabel("Time Step")
    plt.ylabel("Vdc")
    plt.grid()
    plt.show()


if __name__ == "__main__":
    main()