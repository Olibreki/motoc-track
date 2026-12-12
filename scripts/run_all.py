
import os
import pickle
import sys
import time

import numpy as np
# runs every scenario using every filter times it and gives sumary of error and saves the results so dont have to run often for testing mismatches and further tests
# baseline and nit subset
from motortrack.config import Q_SCALE
from motortrack.experiments import run_mc, one_run
from motortrack.metrics import chi_square_bound

SENSORS = ['lidar', 'radar', 'camera']
SCENARIOS = ['approach', 'stop_line', 'evasive', 's_curve']
SEED = 1
TS = 30                                   

CONFIGS = {
    'EKF-CV':       dict(mode='cv',   qscale=Q_SCALE['cv']),

    'EKF-CTRV':     dict(mode='ctrv', qscale=Q_SCALE['ctrv']),
    'EKF-CTRA':     dict(mode='ctra', qscale=Q_SCALE['ctra']),

    'UKF-CTRA':     dict(filter='ukf', mode='ctra', qscale=Q_SCALE['ctra']),
    'IMM':          dict(filter='imm', modes=['cv', 'ctrv', 'ctra']),



    'PF-CTRA':      dict(filter='pf', mode='ctra', qscale=Q_SCALE['ctra'],dither_scale=0.8),
    'EKF-CTRA-rr':  dict(mode='ctra', qscale=Q_SCALE['ctra'], rscale={'radar': 10.0}),

    'UKF-CTRA-rr':  dict(filter='ukf', mode='ctra', qscale=Q_SCALE['ctra'], rscale={'radar': 10.0}),

}


def summary(res, names):
    lo, hi = chi_square_bound(6, res['N']); lo, hi = lo / 6, hi / 6
    print(f"  ASNEES/n band [{lo:.2f}, {hi:.2f}]   (steady state, t > 3 s)")
    print(f"  {'filter':13s} {'pos RMSE':>9s} {'v RMSE':>8s} {'psi RMSE':>9s} {'ASNEES/n':>9s} {'diverged':>9s}")
    for c, name in enumerate(names):
        e = res['err'][:, c, TS:, :]

        pos = np.sqrt(np.nanmean(e[..., 0]**2 + e[..., 1]**2))
        v = np.sqrt(np.nanmean(e[..., 3]**2))

        psi = np.sqrt(np.nanmean(e[..., 2]**2))



        asn = np.nanmean(res['nees'][:, c, TS:]) / 6
        div = int(np.sum(np.all(np.isnan(res['nees'][:, c, :]), axis=1)))

        print(f"  {name:13s} {pos:9.3f} {v:8.3f} {psi:9.3f} {asn:9.2f} {div:9d}")


def time_filters(scenario='approach', n=3):
    print('\nTiming (per run, single core):')
    for name, cfg in CONFIGS.items():
        
        t0 = time.perf_counter()
        
        
        for r in range(n):
            
            one_run(SEED, 1000 + r, scenario, SENSORS, [cfg])
        print(f'  {name:13s} {(time.perf_counter() - t0) / n:6.2f} s')


if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    os.makedirs('results', exist_ok=True)
    names = list(CONFIGS)

    configs = list(CONFIGS.values())

    t_all = time.perf_counter()
    for sc in SCENARIOS:
        t0 = time.perf_counter()
        res = run_mc(N, sc, SENSORS, configs, seed=SEED)
        res['names'] = names
        
        with open(f'results/main_{sc}_N{N}.pkl', 'wb') as f:
            pickle.dump(res, f)
        print(f'\n{sc}: N={N}, {time.perf_counter() - t0:.0f} s')
        summary(res, names)
    print(f'\nTotal {(time.perf_counter() - t_all) / 60:.1f} min')
    if N <= 20:
        time_filters()