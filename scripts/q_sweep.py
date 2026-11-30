import os
import numpy as np
from motortrack.experiments import run_mc
from motortrack import plotting
from motortrack.metrics import chi_square_bound
if __name__ == '__main__':
    sensors = ['lidar', 'radar', 'camera']
    N =100
    modes =['cv','ctrv', 'ctra']
    alphas = np.logspace(-2, 3, 12)
    best = {}
    for mode in modes:
        configs = [dict(mode=mode, qscale=a) for a in alphas]
        res = run_mc(N, scenario, sensors, configs, seed=0)
        plotting.plot_sweep(res, alphas, r'$\alpha$ (Q multiplier)', f'figures/q_sweep_{mode}.png')
        asnees = np.nanmean(res['nees'], axis=0) / 6          
        score = np.abs(np.log(asnees[:, 20:])).mean(axis=1)  
        best[mode] = alphas[np.nanargmin(score)]
    print(best)
    lo, hi = chi_square_bound(6, N); lo, hi = lo/6, hi/6
    ts = 30                                          
    a = np.nanmean(res['nees'], axis=0) / 6         
    ss = np.nanmean(a[:, ts:], axis=1)               
    rm_v = np.sqrt(np.nanmean(res['err'][:, :, ts:, 3]**2, axis=(0, 2)))   
    for al, s, r in zip(alphas, ss, rm_v):
        print(f'{mode:5s} alpha={al:8.3f} ASNEES={s:5.2f} vRMSE={r:.3f} {"OK" if lo <= s <= hi else ""}')
    ok = np.where((ss >= lo) & (ss <= hi))[0]
    i = ok[np.argmin(rm_v[ok])] if len(ok) else np.nanargmin(np.abs(np.log(ss)))
    best[mode] = alphas[i]