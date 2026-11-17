import random as rng
import numpy as np
# setup of scenes
dt = 0.01
t0 =0
t_end = 30
g = 9.82
phi_max = rng.uniform(35,50)
mu = rng.uniform(1.0, 1.2)
max_break =rng.uniform(0.8,1)
max_accel = rng.uniform(0.6,0.9)
accel_lag = rng.uniform(0.2,0.5)
lean_lag= rng.uniform(0.5,1)
speed_reg = rng.uniform(1,2)


