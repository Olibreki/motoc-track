import os
from motortrack.experiments import run_mc
from motortrack import plotting
# runs monte carlo trials. was early setup so i mighr have fix this abit later on
if __name__ == '__main__':                       
    scenario = 'approach'
    sensors = ['lidar', 'radar', 'camera']
    configs = [dict(mode='ctra', qscale=1.0)]
    N = 100

    result = run_mc(N, scenario, sensors, configs, seed=0)
    os.makedirs('figuresult', exist_ok=True)
    plotting.plot_mean_error(result, 0, 'figuresult/mc_mean_error.png')
    plotting.plot_nees(result, 0, 'figuresult/mc_nees.png')
    plotting.plot_nis(result, 0, 'figuresult/mc_nis.png')