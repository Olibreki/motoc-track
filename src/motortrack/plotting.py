import numpy as np
import matplotlib.pyplot as plt
from motortrack.utils import idx_true
def create_fig_truth_scenario(X,t,yaw,scene):
    I = idx_true
# Create a figure and a 2x2 grid of subplots
    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    if(scene == 'S_curve'):

        axs[0, 0].plot(X[:,I['x']],X[:,I['y']])
        axs[0, 0].set_title("x y path")

        axs[0, 1].plot(t, X[:,I['v']], color="tab:orange")
        axs[0, 1].set_title("Speed against time")

        axs[1, 0].plot(t, X[:,I['phi']], color="tab:green")
        axs[1, 0].set_title("lean against time")

        axs[1, 1].plot(t, yaw, color="tab:red")
        axs[1, 1].set_title("yaw against time")
    fig.suptitle("S curve test overview", fontsize=14)
    plt.tight_layout()
    plt.show()