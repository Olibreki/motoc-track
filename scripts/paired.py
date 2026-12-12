import pickle
import numpy as np
TS, N = 30, 200
METRICS = {'pos': lambda e: np.sqrt(np.nanmean(e[:, TS:, 0] ** 2 + e[:, TS:, 1] ** 2, axis=1)),
           'v':   lambda e: np.sqrt(np.nanmean(e[:, TS:, 3] ** 2, axis=1)),
           'psi': lambda e: np.sqrt(np.nanmean(e[:, TS:, 2] ** 2, axis=1))}
COMPARISONS = [('UKF-CTRA', 'EKF-CTRA'), ('IMM', 'EKF-CTRA'), ('EKF-CTRA', 'EKF-CV'),
               ('IMM', 'UKF-CTRA'), ('IMM', 'EKF-CV'), ('UKF-CTRA', 'EKF-CTRV')]
#looks at ereult of run_subset for all configs to see misathcb of models in differencr scenariosusing paried runs over all koten carlo trials
for sub in ['lidar', 'lidar2hz', 'radar', 'lidar_cam']:
    for sc in ['approach', 'stop_line', 'evasive', 's_curve']:
        res = pickle.load(open(f'results/{sub}_{sc}_N{N}.pkl', 'rb'))
        names = res['names']
        for a, b in COMPARISONS:
            ia, ib = names.index(a), names.index(b)
            row = []
            for m, f in METRICS.items():

                fa, fb = f(res['err'][:, ia]), f(res['err'][:, ib])
                d = (fa - fb)[~np.isnan(fa - fb)]

                ci = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
                rel = 100 * d.mean() / np.nanmean(fb)

                sig = '*' if abs(d.mean()) > ci and abs(rel) >= 3 else ' '
                
                
                row.append(f'{m} {d.mean():+.3f}±{ci:.3f}{sig} ({rel:+.0f}%)')
            print(f'{sub:9s} {sc:9s} {a} - {b}:  ' + '   '.join(row))