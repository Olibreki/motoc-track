import os
import numpy as np
from motortrack.experiments import run_mc
from motortrack import plotting
from motortrack.metrics import chi_square_bound
if __name__ == '__main__':
    sensors = ['lidar', 'radar', 'camera']
    scenarios = ['approach', 'stop_line', 'evasive','s_curve']

    N =100
    modes = ['cv', 'ctrv', 'ctra']
    alphas = np.logspace(-3, 2, 11)                      
    ts = 30                                              
    lo, hi = chi_square_bound(6, N); lo, hi = lo/6, hi/6
    best = {}
    for mode in modes:
        ss_by_sc, v_by_sc = {}, {}                       
        for sc in scenarios:                             
            configs = [dict(mode=mode, qscale=a) for a in alphas]
            res = run_mc(N, sc, sensors, configs, seed=0)
            plotting.plot_sweep(res, alphas, r'$\alpha$ (Q multiplier)',
                                f'figures/q_sweep_{mode}_{sc}.png', show=False)   
            a = np.nanmean(res['nees'], axis=0) / 6
            ss_by_sc[sc] = np.nanmean(a[:, ts:], axis=1)
            v_by_sc[sc] = np.sqrt(np.nanmean(res['err'][:, :, ts:, 3]**2, axis=(0, 2)))
        ss = np.mean(list(ss_by_sc.values()), axis=0)    
        rm_v = np.mean(list(v_by_sc.values()), axis=0)
        for al, s, r in zip(alphas, ss, rm_v):
            print(f'{mode:5s} alpha={al:8.3f} ASNEES={s:5.2f} vRMSE={r:.3f} {"OK" if lo <= s <= hi else ""}')
        ok = np.where((ss >= lo) & (ss <= hi))[0]
        i = ok[np.argmin(rm_v[ok])] if len(ok) else np.nanargmin(np.abs(np.log(ss)))
        best[mode] = alphas[i]
        plotting.plot_sweep_scenarios(alphas, ss_by_sc, v_by_sc, (lo, hi), mode, f'figures/q_summary_{mode}.png')
    print(best)