import pickle
import sys
import numpy as np
from motortrack.metrics import chi_square_bound
# checks the modes and makes a summary of the error for each state for each subset using the saved results from Monte carlo run
SUBSETS = ['lidar', 'lidar2hz', 'radar', 'lidar_cam']
SCENARIOS = ['approach', 'stop_line', 'evasive', 's_curve']
TS = 30                                   # steady state: t > 3 s
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20

for sub in SUBSETS:
    for sc in SCENARIOS:
        try:
            res = pickle.load(open(f'results/{sub}_{sc}_N{N}.pkl', 'rb'))
        
        except FileNotFoundError:
            continue
        lo, hi = chi_square_bound(6, res['N']); lo, hi = lo / 6, hi / 6
        t = res['t']; early = (t >= 0.1) & (t <= 0.5)
        
        print(f'\n{sub} / {sc}  (N={res["N"]}, ASNEES/n band [{lo:.2f}, {hi:.2f}])')
        
        print(f'  {"filter":10s} {"pos RMSE":>9s} {"v RMSE":>8s} {"psi RMSE":>9s} {"ASNEES/n":>9s} {"early NEES/n":>13s} {"diverged":>9s}')
        for c, name in enumerate(res['names']):
            e = res['err'][:, c, TS:, :]
           
            pos = np.sqrt(np.nanmean(e[..., 0] ** 2 + e[..., 1] ** 2))
            v = np.sqrt(np.nanmean(e[..., 3] ** 2))
            psi = np.sqrt(np.nanmean(e[..., 2] ** 2))
            
            asn = np.nanmean(res['nees'][:, c, TS:]) / 6
            early_med = np.median(np.nanmean(res['nees'][:, c, early], axis=1)) / 6
            div = int(np.sum(np.all(np.isnan(res['nees'][:, c, :]), axis=1)))
            print(f'  {name:10s} {pos:9.3f} {v:8.3f} {psi:9.3f} {asn:9.2f} {early_med:13.2f} {div:9d}')