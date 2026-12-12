
import os
# creates image that shows the geometry of the sensor in each scenario and how one run ca look int eir fov
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Wedge

from motortrack.config import make_params, dt, LIDAR, RADAR, CAMERA
from motortrack.scenarios import SCENARIOS
from motortrack.truth import simulate
from motortrack.utils import make_rng, idx_true as T

os.makedirs('figures', exist_ok=True)
fig, ax = plt.subplots(figsize=(8, 6))

from matplotlib.colors import to_rgba

sensors = [('lidar / radar', LIDAR, '#1f5fbf'), ('camera', CAMERA, '#d9480f')]
if not (LIDAR['fov'] == RADAR['fov'] and LIDAR['r_max'] == RADAR['r_max']):
    sensors = [('lidar', LIDAR, '#1f5fbf'), ('radar', RADAR, '#2f9e44'), ('camera', CAMERA, '#d9480f')]

for label, cfg, col in sensors:
    f = np.degrees(cfg['fov'])

    ax.add_patch(Wedge((0, 0), cfg['r_max'], -f, f, facecolor=to_rgba(col, 0.30), edgecolor=col, lw=2.0,
                       label=f'{label}: +/-{f:.0f} deg, {cfg["r_min"]:.0f}-{cfg["r_max"]:.0f} m'))

for i, sc in enumerate(SCENARIOS):
    rng = make_rng(0, 0)
    params = make_params(rng)
    lean, acc, x0, T_end = SCENARIOS[sc](rng, params)


    t, X, w = simulate(lean, acc, x0, params, dt, T_end)
    ax.plot(X[:, T['x']], X[:, T['y']], lw=1.8, color=f'C{3 + i}', label=f'{sc} (example)')

ax.plot(0, 0, 'k^', ms=9, label='sensor (origin, facing +x)')
ax.set_xlabel('x [m]')
ax.set_ylabel('y [m]')


ax.set_aspect('equal')

ax.grid(alpha=0.3)
ax.legend(loc='upper right')
fig.tight_layout()
fig.savefig('figures/fig_sensor_geometry.png', dpi=200)
fig.savefig('figures/fig_sensor_geometry.pdf')
print('saved figures/fig_sensor_geometry')