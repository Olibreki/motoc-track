import numpy as np
from .utils import idx_filt
from .config import sx, sy
def _range_az(x):
    dx = x[idx_filt['px']] - sx
    dy = x[idx_filt['py']] - sy
    return np.hypot(dx, dy), np.arctan2(dy, dx)

def h_lidar(x):
    r, az = _range_az(x)
    return np.array([r, az])

def h_radar(x):
    r, az = _range_az(x)
    doppler = x[idx_filt['v']] * np.cos(x[idx_filt['psi']] - az)
    return np.array([r, az, doppler])

def h_camera(x):
    _, az = _range_az(x)
    return np.array([az])

def H_lidar(x):
    H = np.zeros((2, 6))
    dx = x[idx_filt['px']] - sx
    dy = x[idx_filt['py']] - sy
    r2 = dx**2 + dy**2
    r = np.sqrt(r2)
    H[0, idx_filt['px']] =  dx / r
    H[0, idx_filt['py']] =  dy / r
    H[1, idx_filt['px']] = -dy / r2
    H[1, idx_filt['py']] =  dx / r2
    return H
def H_camera(x):
    return H_lidar(x)[1:2]
def H_radar(x):
    I = idx_filt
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


    
SENSORS = {
    'lidar':  dict(h=h_lidar,  H=H_lidar,  R=R_L),
    'radar':  dict(h=h_radar,  H=H_radar,  R=R_R),
    'camera': dict(h=h_camera, H=H_camera, R=R_C),
}