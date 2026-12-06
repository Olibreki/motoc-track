import numpy as np
from .utils import idx_filter
from .config import sx, sy
from .config import CAMERA,LIDAR,RADAR
def _range_az(x):
    dx = x[idx_filter['px']] - sx
    dy = x[idx_filter['py']] - sy
    return np.hypot(dx, dy), np.arctan2(dy, dx)

def h_lidar(x):
    r, az = _range_az(x)
    return np.array([r, az])

def h_radar(x):
    r, az = _range_az(x)
    doppler = x[idx_filter['v']] * np.cos(x[idx_filter['psi']] - az)
    return np.array([r, az, doppler])

def h_camera(x):
    _, az = _range_az(x)
    return np.array([az])

def H_lidar(x):
    H = np.zeros((2, 6))
    dx = x[idx_filter['px']] - sx
    dy = x[idx_filter['py']] - sy
    r2 = dx**2 + dy**2
    r = np.sqrt(r2)
    H[0, idx_filter['px']] =  dx / r
    H[0, idx_filter['py']] =  dy / r
    H[1, idx_filter['px']] = -dy / r2
    H[1, idx_filter['py']] =  dx / r2
    return H
def H_camera(x):
    return H_lidar(x)[1:2]
def H_radar(x):
    I = idx_filter
    dx = x[I['px']] - sx
    dy = x[I['py']] - sy
    r2 = dx**2 + dy**2
    az = np.arctan2(dy, dx)
    v, psi = x[I['v']], x[I['psi']]
    s, c = np.sin(psi - az), np.cos(psi - az)

    H = np.zeros((3, 6))
    H[:2] = H_lidar(x)                 # range and azimuth rows
    H[2, I['px']]  = -v * s * dy / r2  # Doppler row
    H[2, I['py']]  =  v * s * dx / r2
    H[2, I['psi']] = -v * s
    H[2, I['v']]   =  c
    return H
R_L = np.diag(LIDAR['sigma'] ** 2)
R_R = np.diag(RADAR['sigma'] ** 2)
R_C = np.diag(CAMERA['sigma'] ** 2)
    
SENSORS = {
    'lidar':  dict(h=h_lidar,  H=H_lidar,  R=R_L,cfg=LIDAR,  angle_rows=[1]),
    'radar':  dict(h=h_radar,  H=H_radar,  R=R_R,cfg=RADAR,  angle_rows=[1]),
    'camera': dict(h=h_camera, H=H_camera, R=R_C, cfg=CAMERA, angle_rows=[0]),
}


# add a slower lidar to the dict since i wanna look at subsets:
SENSORS['lidar_2hz'] = {**SENSORS['lidar'], 'cfg': {**LIDAR, 'rate': 2}}
def simulate_sensor(name, Xf, t, rng):
    sensor = SENSORS[name]
    cfg = sensor['cfg']
    dt = t[1] - t[0]
    stride = int(round(1.0 / (cfg['rate'] * dt)))
    t_meas, z = [], []
    for i in range(stride, len(t), stride):
        x = Xf[i]
        r, az = _range_az(x)
        if not (cfg['r_min'] <= r <= cfg['r_max'] and abs(az) <= cfg['fov']):
            continue
        z_true = sensor['h'](x)
        z.append(z_true + cfg['sigma'] * rng.standard_normal(len(z_true)))
        t_meas.append(t[i])
    return np.array(t_meas), np.array(z).reshape(len(t_meas), -1)