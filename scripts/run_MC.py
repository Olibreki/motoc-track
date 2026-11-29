import os
from motortrack.experiments import run_mc
from motortrack import plotting

if __name__ == '__main__':                       
    scenario = 'approach'
    sensors = ['lidar', 'radar', 'camera']
    configs = [dict(mode='ctra', qscale=1.0)]
    N = 100

    res = run_mc(N, scenario, sensors, configs, seed=0)
    os.makedirs('figures', exist_ok=True)
    plotting.plot_mean_error(res, 0, 'figures/mc_mean_error.png')
    plotting.plot_nees(res, 0, 'figures/mc_nees.png')
    plotting.plot_nis(res, 0, 'figures/mc_nis.png')