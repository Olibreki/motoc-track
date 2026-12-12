import numpy as np
#------------------------------------------------------------------------truth----------------------------------------------------------------------------------
# fixed constants
dt, t0, t_end = 0.01, 0.0, 30.0
g = 9.81
v_eps = 1.0

def make_params(rng):
    mu = rng.uniform(1.0, 1.2)
    return dict(
        g=g, v_eps=v_eps, mu=mu,
        phi_max=np.deg2rad(rng.uniform(35, 50)),
        a_brake_max=rng.uniform(0.6, 0.9) * g,
        a_accel_max=rng.uniform(0.4, 0.8) * g,
        tau_a=rng.uniform(0.2, 0.5),
        tau_phi=rng.uniform(0.2, 0.5),
    )

#-------------------------------------------------------------------------------------------filter---------------------------------------------------------------------------
P0_std = np.array([1.0, 1.0, 0.3, 2.0, 1.0, 0.2])
Q_BASE = {'cv': [4.0, 0.05], 'ctrv': [4.0, 0.5], 'ctra': [4.0, 0.5]}
Q_SCALE = {'cv':0.3, 'ctrv': 0.3, 'ctra':0.1}



#--------------------------------measurement-----------------------------------------
LIDAR  = dict(rate=10.0, sigma=np.array([0.10, np.deg2rad(0.20)]),
              r_min=2.0, r_max=150.0, fov=np.deg2rad(60))
RADAR  = dict(rate=20.0, sigma=np.array([0.30, np.deg2rad(0.50), 0.10]),
              r_min=2.0, r_max=150.0, fov=np.deg2rad(60))
CAMERA = dict(rate=30.0, sigma=np.array([np.deg2rad(0.15)]),
              r_min=2.0, r_max=100.0, fov=np.deg2rad(45))
sx =0
sy =0

sw_rate = 0.333
#-------pf------- starting avlue, tune if i have time
DITHER =np.array([0.3, 0.3, 0.05, 0.5, 0.0, 0.0])
PF_DITHER_SCALE = 0.8      
PF_N_PARTICLES = 3000