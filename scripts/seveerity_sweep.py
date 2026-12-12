
import os
import pickle
import sys
# sees what happens when maximu lean is increased 
import matplotlib.pyplot as plt
import numpy as np

from motortrack.config import Q_SCALE
from motortrack.experiments import run_mc

N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
SENSORS = ['lidar']
SCEN = ['approach', 'evasive']                      
SEV = [0.2, 0.4, 0.6, 0.8, 1.0]
TS = 30                                              # t > 3 s

CONFIGS = [
    ('EKF-CV',   dict(mode='cv',   qscale=Q_SCALE['cv'])),
    ('EKF-CTRV', dict(mode='ctrv', qscale=Q_SCALE['ctrv'])),
    ('EKF-CTRA', dict(mode='ctra', qscale=Q_SCALE['ctra'])),
    ('IMM',      dict(filter='imm', qscale=Q_SCALE)),
]
names = [n for n, _ in CONFIGS]
cfgs = [c for _, c in CONFIGS]
COL = {'EKF-CV': '#727272', 'EKF-CTRV': '#6a4ce2', 'EKF-CTRA': '#257de0', 'IMM': '#00b894'}


def summary(res):
    e = res['err'][:, :, TS:, :]                     
    return dict(pos=np.sqrt(np.nanmean(e[..., 0] ** 2 + e[..., 1] ** 2, axis=(0, 2))),
                v=np.sqrt(np.nanmean(e[..., 3] ** 2, axis=(0, 2))),

                psi=np.sqrt(np.nanmean(e[..., 2] ** 2, axis=(0, 2))),
                asnees=np.nanmean(res['nees'][:, :, TS:], axis=(0, 2)) / 6)


os.makedirs('results/severity', exist_ok=True)
os.makedirs('figures/severity', exist_ok=True)

table = {}                                         

for sc in SCEN:
    table[sc] = {}
    for s in SEV:
        res = run_mc(N, f'{sc}@{s}', SENSORS, cfgs,seed = 0)
        table[sc][s] = summary(res)
        print(f'{sc:9s} severity {s:.1f}  ' + '  '.join(
            f'{n}: pos {table[sc][s]["pos"][i]:.3f} v {table[sc][s]["v"][i]:.3f} psi {table[sc][s]["psi"][i]:.3f}'
           
            for i, n in enumerate(names)))
with open(f'results/severity/severity_N{N}.pkl', 'wb') as f:
    pickle.dump(dict(table=table, names=names, sev=SEV, sensors=SENSORS, N=N), f)



fig, axs = plt.subplots(len(SCEN), 3, figsize=(12, 3.2 * len(SCEN)), squeeze=False)
for r, sc in enumerate(SCEN):
    for c, (key, lab) in enumerate([('pos', 'position RMSE [m]'), ('v', 'speed RMSE [m/s]'),
                                    ('psi', 'heading RMSE [rad]')]):
        for i, n in enumerate(names):
            axs[r, c].plot(SEV, [table[sc][s][key][i] for s in SEV], 'o-', color=COL[n], label=n)
        
        axs[r, c].set_title(f'{sc}, lidar')
        axs[r, c].set_xlabel('severity (phi_max scale)')
        
        axs[r, c].set_ylabel(lab)
        axs[r, c].grid(alpha=0.3)
axs[0, 0].legend(fontsize=8)
fig.tight_layout()

fig.savefig('figures/severity/fig_severity.png', dpi=200)
fig.savefig('figures/severity/fig_severity.pdf')
print('saved figures/severity/fig_severity')