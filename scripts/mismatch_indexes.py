
import os
import pickle
import sys

import numpy as np
# sees how the scenarios can violate filter model assumtptiosn and how bad it per scenario
from motortrack.config import make_params, dt
from motortrack.scenarios import SCENARIOS
from motortrack.truth import simulate
from motortrack.utils import make_rng, to_filter_order, idx_filter as F

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
T_SS = 3.0                                          # same SS as filters use

rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
out = {}
print(f'N={N}, window t>{T_SS:.0f} s, mean over runs of the per-run RMS\n')

print(f'{"scenario":10s} {"w":>8s} {"a":>8s} {"w_dot":>8s} {"a_dot":>8s}   [rad/s, m/s2, rad/s2, m/s3]')
for sc in SCENARIOS:
    q = []
    for run in range(N):
        rng = make_rng(0, run)

        params = make_params(rng)
        lean, acc, x0, T_end = SCENARIOS[sc](rng, params)
        t, X, w = simulate(lean, acc, x0, params, dt, T_end)
        Xf = to_filter_order(X, w)
        k = t > T_SS

        a = Xf[:, F['a']]
        q.append([rms(w[k]), rms(a[k]), rms(np.gradient(w, t)[k]), rms(np.gradient(a, t)[k])])
    q = np.array(q)
    out[sc] = q

    m = q.mean(axis=0)
    print(f'{sc:10s} {m[0]:8.3f} {m[1]:8.3f} {m[2]:8.3f} {m[3]:8.3f}')

print('\nAssumption each model makes')
print('  CV   : w = 0 and a = 0           -> violated by w, a')

print('  CTRV : w const, a = 0            -> violated by w_dot, a')
print('  CTRA : w const, a const          -> violated by w_dot, a_dot')

os.makedirs('results/mismatch', exist_ok=True)
with open('results/mismatch/mismatch_index.pkl', 'wb') as f:
    pickle.dump(out, f)