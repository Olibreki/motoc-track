import numpy as np
from motortrack.utils import idx_true
from motortrack.config import g, t_end
from motortrack.utils import  idx_true as T

def make_s_curve(rng, params):
    phi_amp = rng.uniform(0.5, 0.8) * params['phi_max']   # peak lean
    period  = rng.uniform(6, 10)                          # seconds per S
    v0      = rng.uniform(10, 20)                         # m/s
    psi0    = -(g * np.tan(phi_amp) / v0) * (period / (2*np.pi))

    def lean_cmd(t):
        return phi_amp * np.sin(2*np.pi*t/period)
    def accel_cmd(t):
        return 0.0

    x0 = np.zeros(6)
    x0[idx_true['v']]   = v0
    x0[idx_true['psi']] = psi0
    return lean_cmd, accel_cmd, x0,

def make_approach(rng, params):
    phi_amp = rng.uniform(0.3, 0.6) * params['phi_max']
    period = rng.uniform(6, 10)
    v0 = rng.uniform(10, 15)
    x0 = np.zeros(6)
    x0[T['x']] = rng.uniform(100, 130); x0[T['y']] = rng.uniform(-5, 5)
    x0[T['psi']] = np.pi + rng.uniform(-0.1, 0.1); x0[T['v']] = v0
    lean = lambda t: phi_amp * np.sin(2 * np.pi * t / period)
    acc = lambda t: 0.0
    T_end = min(15.0, (x0[T['x']] - 15.0) / v0)
    return lean, acc, x0, T_end


SCENARIOS = {
    'approach': make_approach,
    's_curve': make_s_curve
}