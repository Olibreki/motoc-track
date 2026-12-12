
import glob
import pickle
import sys
# nees per monte carlo run for selected filter  and scene usignsaved rueslts
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

SC = sys.argv[1] if len(sys.argv) > 1 else 'evasive'
SUB = sys.argv[2] if len(sys.argv) > 2 else 'main'
N = int(sys.argv[3]) if len(sys.argv) > 3 else 200
WANT = sys.argv[4:] or ['EKF-CTRA', 'UKF-CTRA', 'IMM']
TS = 30                                              
NX = 6
#load resluts
if SUB == 'main':
    files = glob.glob(f'results/main_{SC}*N{N}*.pkl') or glob.glob(f'results/main_{SC}*.pkl')
else:
    files = glob.glob(f'results/{SUB}_{SC}_N{N}.pkl')
if not files:
    sys.exit(f'no results file found for {SUB} / {SC}')
with open(files[0], 'rb') as f:
    res = pickle.load(f)

names = list(res.get('names') or [str(c) for c in res['configs']])
sel = [n for n in WANT if n in names] or names[:3]
t, nees = res['t'], res['nees']

lo, hi = chi2.ppf(0.025, NX), chi2.ppf(0.975, NX)    


fig, axs = plt.subplots(1, len(sel), figsize=(5.5 * len(sel), 4), squeeze=False, sharey=True)
top = min(max(20.0, float(np.nanpercentile(nees[:, [names.index(n) for n in sel], :], 99.9))), 100.0)

for ax, name in zip(axs[0], sel):
    c = names.index(name)
    for r in range(nees.shape[0]):

        ax.plot(t, nees[r, c], color='C0', lw=0.5, alpha=0.15)
    ax.plot(t, np.nanmean(nees[:, c], axis=0), color='C3', lw=1.6, label='mean over runs')

    ax.axhline(hi, color='k', ls='--', lw=0.8, label='95% bounds (1 run)')
    ax.axhline(lo, color='k', ls='--', lw=0.8)
    ax.set_ylim(0, top)
    ax.set_xlabel('time [s]')
    ax.set_title(f'{name} NEES')

    ax.grid(alpha=0.3)

    frac_hi = np.nanmean(nees[:, c, TS:] > hi)
    n_div = int(np.sum(np.nanmax(nees[:, c, TS:], axis=1) > 3 * hi))
    
    print(f'{name:10s} steady state: {100 * frac_hi:5.1f}% of run-samples above the upper bound '
          f'(about 2.5% expected), {n_div} runs exceed 3x the bound at some time')
axs[0, 0].set_ylabel('NEES')
axs[0, 0].legend(fontsize=8)
fig.suptitle(f'{SC}, {SUB} (N = {nees.shape[0]})')
fig.tight_layout()


fig.savefig(f'figures/fig_nees_runs_{SUB}_{SC}_{WANT}.png', dpi=200)
fig.savefig(f'figures/fig_nees_runs_{SUB}_{SC}.pdf')

print(f'saved figures/fig_nees_runs_{SUB}_{SC}_{WANT}  (from {files[0]})')