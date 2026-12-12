
import sys
# gives unused states of cv and ctrv as zero and sees if that fixes imm error - embed test for IMM
import numpy as np

from motortrack.config import Q_SCALE
from motortrack.experiments import run_mc

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
SUBSETS = {'lidar': ['lidar'], 'lidar2hz': ['lidar_2hz'], 'radar': ['radar']}
SCEN = ['approach', 'stop_line', 'evasive', 's_curve']
TS = 30                                               
# alsomc compares to EKF to just hase some baseline next to it
CONFIGS = [
    ('EKF-CTRA',  dict(mode='ctra', qscale=Q_SCALE['ctra'])),
    ('IMM',       dict(filter='imm', qscale=Q_SCALE)),
    ('IMM-zero', dict(filter='imm', qscale=Q_SCALE, zero_state=True)),
]
names = [n for n, _ in CONFIGS]
cfgs = [c for _, c in CONFIGS]


def rmse(res, c, k):
    e = res['err'][:, c, TS:, :]
    if k == 'pos':
        return np.sqrt(np.nanmean(e[..., 0] ** 2 + e[..., 1] ** 2))
    return np.sqrt(np.nanmean(e[..., {'psi': 2, 'v': 3}[k]] ** 2))


print(f'N={N}, steady state t>3 s.  Values are RMSE; "vs CTRA" is the relative difference to EKF-CTRA.\n')
print(f'{"subset":9s} {"scenario":10s} {"filter":10s} {"pos":>7s} {"v":>7s} {"psi":>7s} '
      f'{"pos vs CTRA":>12s} {"v vs CTRA":>10s} {"psi vs CTRA":>12s} {"ASNEES/n":>9s}')
for sub, sens in SUBSETS.items():
    for sc in SCEN:
        res = run_mc(N, sc, sens, cfgs, seed=0)
        ref = {k: rmse(res, 0, k) for k in ('pos', 'v', 'psi')}
        for c, n in enumerate(names):
            r = {k: rmse(res, c, k) for k in ('pos', 'v', 'psi')}
            asn = np.nanmean(res['nees'][:, c, TS:]) / 6
            print(f'{sub:9s} {sc:10s} {n:10s} {r["pos"]:7.3f} {r["v"]:7.3f} {r["psi"]:7.3f} '
                  f'{100 * (r["pos"] / ref["pos"] - 1):+11.1f}% {100 * (r["v"] / ref["v"] - 1):+9.1f}% '
                  f'{100 * (r["psi"] / ref["psi"] - 1):+11.1f}% {asn:9.2f}')
        print()