
import os
#plots the scenariosusen in oproejct with the truth model
import matplotlib.pyplot as plt
import numpy as np

from motortrack.config import make_params, dt
from motortrack.scenarios import SCENARIOS
from motortrack.truth import simulate
from motortrack.utils import make_rng, idx_true

N_RUNS = 8                                           
os.makedirs('figures', exist_ok=True)

names = list(SCENARIOS)
fig, axs = plt.subplots(4, len(names), figsize=(3.6 * len(names), 9), squeeze=False)
rows = ['y [m]', 'speed [m/s]', 'lean angle [deg]', 'yaw rate [deg/s]']

for c, sc in enumerate(names):
    for run in range(N_RUNS):
        rng = make_rng(0, run)
        params = make_params(rng)

        lean, acc, x0, T_end = SCENARIOS[sc](rng, params)
        t, X, w = simulate(lean, acc, x0, params, dt, T_end)
        main = run == 0
       
        kw = dict(color='C0' if main else '0.6', lw=1.6 if main else 0.8, alpha=1.0 if main else 0.6, zorder=3 if main else 2)
        axs[0, c].plot(X[:, idx_true['x']], X[:, idx_true['y']], **kw)
        axs[1, c].plot(t, X[:, idx_true['v']], **kw)
        axs[2, c].plot(t, np.degrees(X[:, idx_true['phi']]), **kw)
        
        axs[3, c].plot(t, np.degrees(w), **kw)
    axs[0, c].plot(0, 0, 'k^', ms=8, label='sensor')

    axs[0, c].set_title(sc)
    axs[0, c].set_xlabel('x [m]')
    for r in range(1, 4):

        axs[r, c].set_xlabel('time [s]')
    for r in range(4):
        axs[r, c].grid(alpha=0.3)
        if c == 0:
            axs[r, c].set_ylabel(rows[r])
axs[0, 0].legend(fontsize=8)

fig.tight_layout()
fig.savefig('figures/fig_scenarios.png', dpi=200)
fig.savefig('figures/fig_scenarios.pdf')
print('saved figures/fig_scenarios')