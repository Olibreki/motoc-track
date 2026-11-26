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
sigma_r =
sigma_a
sigma_dopp
sigma_theta
P0
Q
sx =0
sy =5

#--------------------------------measurement-----------------------------------------
lidar_rate = 10
cam_fps = 10
lidar_rate = 10