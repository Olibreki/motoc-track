
import os
import pickle
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from motortrack.metrics import chi_square_bound

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
TS = 30                                              
SUBSETS = ['lidar', 'lidar2hz', 'radar', 'lidar_cam']
SCEN = ['approach', 'stop_line', 'evasive', 's_curve']
FILT = ['EKF-CV', 'EKF-CTRV', 'EKF-CTRA', 'UKF-CTRA', 'IMM']
# keep color consisnterent
COL = {'EKF-CV': '#727272', 'EKF-CTRV': '#6a4ce2', 'EKF-CTRA': '#257de0', 'UKF-CTRA': '#f47230', 'IMM': '#00b894'}
os.makedirs('figures/subset', exist_ok=True)


def load(sub, sc):
    with open(f'results/{sub}_{sc}_N{N}.pkl', 'rb') as f:
        return pickle.load(f)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f'figures/subset/{name}.png', dpi=200)
    fig.savefig(f'figures/subset/{name}.pdf')
    plt.close(fig)
    print('saved', name)


def metric(res, name, kind):
    c = res['names'].index(name)
    e = res['err'][:, c, TS:, :]
    if kind == 'pos':
        return np.sqrt(np.nanmean(e[..., 0] ** 2 + e[..., 1] ** 2))
    if kind == 'v':
        return np.sqrt(np.nanmean(e[..., 3] ** 2))
    if kind == 'psi':
        return np.sqrt(np.nanmean(e[..., 2] ** 2))
    if kind == 'asnees':
        return np.nanmean(res['nees'][:, c, TS:]) / 6
    if kind == 'lean':                               # degrees, only where the true speed is above 2 m/s
        m = res['v_true'][:, c, TS:] > 2.0
        return np.degrees(np.sqrt(np.nanmean(np.where(m, res['lean_err'][:, c, TS:], np.nan) ** 2)))
    raise ValueError(kind)
def grouped_bars(kind, ylabel, name, band=None, logy=False): # group by ssensor and then esubplot for each scen
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.6))
    for ax, sc in zip(axs, SCEN):
        for si, sub in enumerate(SUBSETS):
            try:
                res = load(sub, sc)
            except FileNotFoundError:
                continue
            for fi, f in enumerate(FILT):
                ax.bar(si + (fi - 2) * 0.16, metric(res, f, kind), width=0.15, color=COL[f],
                       label=f if si == 0 else None)
        ax.set_xticks(range(len(SUBSETS)))
        
        ax.set_xticklabels(SUBSETS, rotation=20)
        ax.set_title(sc)
        
        ax.grid(axis='y', alpha=0.3)
        if band:
            ax.axhspan(*band, color='r', alpha=0.12)
        if logy:
            ax.set_yscale('log')
    axs[0].set_ylabel(ylabel)
    axs[0].legend(fontsize=7)
    save(fig, name)


def early_nees(sub='radar'):
    lo, hi = [x / 6 for x in chi_square_bound(6, N)]
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
    for ax, sc in zip(axs, SCEN):
        res = load(sub, sc)
        t = res['t']
        m = t <= 3.0
        for f in ['EKF-CTRA', 'UKF-CTRA', 'IMM']:
            c = res['names'].index(f)
            ax.plot(t[m], np.nanmean(res['nees'][:, c, m], axis=0) / 6, color=COL[f], label=f)
        ax.axhspan(lo, hi, color='r', alpha=0.12)
        ax.axhline(1, color='k', lw=0.6)
        ax.set_yscale('log')
        ax.set_title(f'{sub} only / {sc}')
        ax.set_xlabel('time [s]')
        ax.grid(alpha=0.3)
    axs[0].set_ylabel('ANEES / $n_x$')
    axs[0].legend(fontsize=8)
    save(fig, f'fig_early_nees_{sub}')


def mode_probs(sub): # proba of mode using ht imm to see hwat mode is bhest in diferent scenario
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.2), sharey=True)
    for ax, sc in zip(axs, SCEN):
        res = load(sub, sc)
        mu = res['mu'][res['names'].index('IMM')]
        if mu is None:
            continue
        mean = np.nanmean(mu, axis=0)                
        for k, (lab, col) in enumerate(zip(['CV', 'CTRV', 'CTRA'], ['#727272', '#6a4ce2', '#257de0'])):
            ax.plot(res['t'], mean[:, k], label=lab, color=col)
        ax.set_title(f'{sub} / {sc}')
        ax.set_xlabel('time [s]')
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel('mean mode probability')
    axs[0].legend(fontsize=8)
    save(fig, f'fig_mode_probs_{sub}')


def regret_table():
    # relative error based for every filter compared to best of the ekf models in each situation and subset
    # to see how thy compare
    singles = ['EKF-CV', 'EKF-CTRV', 'EKF-CTRA']
    rows = {f: [] for f in FILT}
    labels = []

    for sub in SUBSETS:
        for sc in SCEN:
            try:
                res = load(sub, sc)
            except FileNotFoundError:
                continue
            for kind in ['pos', 'v', 'psi']:
                labels.append(f'{sub}/{sc}/{kind}')
                best = min(metric(res, s, kind) for s in singles)
                for f in FILT:
                    rows[f].append(metric(res, f, kind) / best - 1.0)
    print('\nRegret vs best single EKF model (all subsets, scenarios, pos/v/psi)')
    print(f'  {"filter":10s} {"mean":>7s} {"worst":>7s}  worst cell')

    for f in FILT:
        i = int(np.argmax(rows[f]))
        print(f'  {f:10s} {100 * np.mean(rows[f]):6.1f}% {100 * rows[f][i]:6.1f}%  {labels[i]}')
    

    
        
       

# run

if __name__ == '__main__':
    lo, hi = [x / 6 for x in chi_square_bound(6, N)]
    grouped_bars('pos', 'position RMSE [m]', 'fig_pos_rmse')
    grouped_bars('v', 'speed RMSE [m/s]', 'fig_v_rmse')
    grouped_bars('psi', 'heading RMSE [rad]', 'fig_psi_rmse')
    grouped_bars('asnees', 'ASNEES / $n_x$ (steady state)', 'fig_asnees', band=(lo, hi), logy=True)
    try:
        if 'lean_err' in load('lidar', 'approach'):
            grouped_bars('lean', 'lean-angle RMSE [deg]', 'fig_lean_rmse')
        else:
            print('lean_err not in results yet: rerun the subsets after adding the lean edits')
    except FileNotFoundError:
        pass
    for fn, args in [(early_nees, ('radar',)), (mode_probs, ('lidar',)), (mode_probs, ('lidar2hz',))]:
        try:
            fn(*args)
        except FileNotFoundError as e:
            print('skipped', fn.__name__, e)
    regret_table()