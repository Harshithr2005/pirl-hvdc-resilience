import matplotlib.pyplot as plt
from state_space import MTDCStateSpace


def main():

    model = MTDCStateSpace()

    steps = 100000

    V_trace = []

    for _ in range(steps):
        x = model.step()
        V_trace.append(x[0])

    plt.plot(V_trace)
    plt.axhline(400, linestyle="--", color="black")
    plt.title("State-Space MTDC Voltage Response")
    plt.xlabel("Time Step")
    plt.ylabel("Vdc")
    plt.grid()
    plt.show()


if __name__ == "__main__":
    main()