import numpy as np
from motortrack.experiments import run_mc
# finds aritifical digther for particle filtering since it was not giving too good results. is a bonus of the prokect and not main scope
scales = [0.9, 0.7]

cfgs = [dict(filter='pf', mode='ctra', qscale=0.1, n_particles=3000, dither_scale=s) for s in scales]

res = run_mc(20, 'approach', ['lidar', 'radar', 'camera'], cfgs, seed=1)
t = res['t']

for c, s in enumerate(scales):
    pos = np.hypot(res['err'][:, c, :, 0], res['err'][:, c, :, 1])
    fails = int(np.sum(np.nanmax(pos[:, t > 1.0], axis=1) > 1.0))

    print(f'dither x{s:<5} fails {fails:2d}/20  pos RMSE {np.sqrt(np.nanmean(pos[:, t > 3] ** 2)):.3f}  '
          f'ASNEES/n {np.nanmean(res["nees"][:, c, t > 3]) / 6:.2f}')