from utils import *
from config import *
#first scenario
def make_s_curve(rng):
    phi_amp = np.deg2rad(rng.uniform(20, 35))   # peak lean
    period  = rng.uniform(6, 10)                # seconds per S
    v0      = rng.uniform(10, 20)               # m/s

    def lean_cmd(t):
        return phi_amp * np.sin(2*np.pi*t/period)
    def accel_cmd(t):
        return 0.0

    x0 = np.zeros(6); x0[idx_true['v']] = v0
    return lean_cmd, accel_cmd, x0,t_end