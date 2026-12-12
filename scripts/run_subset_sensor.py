import os, pickle, sys, time
from motortrack.config import Q_SCALE
from motortrack.experiments import run_mc
# also eith new slow lidar since i just added the congfigs for that
SUBSETS = {'lidar': ['lidar'], 'lidar2hz': ['lidar_2hz'], 'radar': ['radar'],
           'lidar_cam': ['lidar', 'camera']}
SCENARIOS = ['approach', 'stop_line', 'evasive', 's_curve']
# less focus o pf here since it couldnt get as good result as tge others and just had one mode. 
CONFIGS = {'EKF-CV': dict(mode='cv', qscale=Q_SCALE['cv']),
           'EKF-CTRV': dict(mode='ctrv', qscale=Q_SCALE['ctrv']),
           'EKF-CTRA': dict(mode='ctra', qscale=Q_SCALE['ctra']),
           'UKF-CTRA': dict(filter='ukf', mode='ctra', qscale=Q_SCALE['ctra']),
           'IMM': dict(filter='imm', modes=['cv', 'ctrv', 'ctra'])}

if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    os.makedirs('results', exist_ok=True)
    for sub, sensors in SUBSETS.items():
        for sc in SCENARIOS:
            
            t0 = time.perf_counter()
            res = run_mc(N, sc, sensors, list(CONFIGS.values()), seed=1)
            res['names'] = list(CONFIGS)

            with open(f'results/{sub}_{sc}_N{N}.pkl', 'wb') as f:
                pickle.dump(res, f)
            print(sub, sc, f'{time.perf_counter() - t0:.0f} s')