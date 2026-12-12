import os
import numpy as np
from motortrack.experiments import run_mc
from motortrack import plotting
 # tests higher values of meaurement noise by multiplying with factor, sweep with varying values
if __name__ == '__main__':
    scenario = 'approach'
    sensors = ['lidar', 'radar', 'camera']
    mode = 'ctra'
    qscale = 1.0                      
    betas = np.array([0.01, 0.1, 1, 10, 100])
    configs = [dict(mode=mode, qscale=qscale, rscale=b) for b in betas]
    N = 100

    res = run_mc(N, scenario, sensors, configs, seed=0)
    os.makedirs('figures', exist_ok=True)
    plotting.plot_sweep(res, betas, r'$\beta$ (R multiplier)', f'figures/r_sweep_{mode}.png')
    for j in range(len(betas)):
        plotting.plot_nis(res, j, f'figures/r_sweep_nis_{j}.png', show=False)