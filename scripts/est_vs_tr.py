

import glob
import os
import pickle
import sys
#compares truth to estiamte using RMSE and ANSEES and createag figures for reprot
import matplotlib.pyplot as plt
import numpy as np
from joblib import parallel
from motortrack.config import Q_SCALE
from motortrack.experiments import one_run
from motortrack.metrics import chi_square_bound

SC = sys.argv[1] if len(sys.argv) > 1 else 'evasive'
RUN = int(sys.argv[2]) if len(sys.argv) > 2 else 0
N = int(sys.argv[3]) if len(sys.argv) > 3 else 200
SENSORS = ['lidar', 'radar', 'camera']               
MODE = 'ctra'                                        
os.makedirs('figures', exist_ok=True)

# r with +/-3 sigma bounds ----
out = one_run(0, RUN, SC, SENSORS, [dict(mode=MODE, qscale=Q_SCALE[MODE])])[0]
t, err, sig = out['t'], out['err'], out['sig']       # err = truth - estimate
labels = ['p_x error [m]', 'p_y error [m]', 'heading error [rad]',
          'speed error [m/s]', 'accel error [m/s$^2$]', 'yaw-rate error [rad/s]']

fig, axs = plt.subplots(2, 3, figsize=(12, 5.5), sharex=True)
for k, ax in enumerate(axs.ravel()):
    ax.fill_between(t, -3 * sig[:, k], 3 * sig[:, k], color='C0', alpha=0.2, label='$\\pm 3\\sigma$')
    
    ax.plot(t, err[:, k], color='C3', lw=1.2, label='error')
    ax.axhline(0, color='k', lw=0.5)
   
    ax.set_ylabel(labels[k])
    ax.grid(alpha=0.3)
    if k >= 3:
        ax.set_xlabel('time [s]')
axs[0, 0].legend(fontsize=8)
fig.suptitle(f'EKF-{MODE.upper()}, {SC}, run {RUN}, sensors: {"+".join(SENSORS)}')

fig.tight_layout()
fig.savefig(f'figures/fig_example_{SC}.png', dpi=200)
fig.savefig(f'figures/fig_example_{SC}.pdf')
print(f'saved figures/fig_example_{SC}')

# ---- 2) ANEES / n_x over time from the saved all-sensor Monte Carlo ----
files = glob.glob(f'results/main_{SC}*N{N}*.pkl') or glob.glob(f'results/main_{SC}*.pkl')
if not files:
    print(f'no results/main_{SC}*.pkl found: skipping the ANEES-over-time figure')
else:
    with open(files[0], 'rb') as f:
        res = pickle.load(f)
    
    names = res.get('names') or [str(c) for c in res['configs']]
    lo, hi = [x / 6 for x in chi_square_bound(6, res['N'])]
    fig, ax = plt.subplots(figsize=(7, 4))
    for c, name in enumerate(names):
        ax.plot(res['t'], np.nanmean(res['nees'][:, c, :], axis=0) / 6, label=name, lw=1.3)
    ax.axhspan(lo, hi, color='r', alpha=0.12)
    
    ax.axhline(1, color='k', lw=0.6)
    ax.set_yscale('log')
    ax.set_xlabel('time [s]')
    ax.set_ylabel('ANEES / $n_x$')
    
    ax.set_title(f'{SC}, all sensors (N = {res["N"]})')
    ax.grid(alpha=0.3)
    
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(f'figures/fig_anees_time_{SC}.png', dpi=200)
    fig.savefig(f'figures/fig_anees_time_{SC}.pdf')
    print(f'saved figures/fig_anees_time_{SC}  (from {files[0]})')