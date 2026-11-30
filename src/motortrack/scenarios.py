import numpy as np
from motortrack.utils import idx_true
from motortrack.config import g
from motortrack.utils import  idx_true as T

def make_s_curve(rng, params):
    phi_amp = rng.uniform(0.5, 0.8) * params['phi_max']   # peak lean
    period  = rng.uniform(6, 10)                          # seconds per S
    v0      = rng.uniform(10, 20)                         # m/s
    sgn     = rng.choice([-1.0, 1.0])
    K = (g * np.tan(phi_amp) / v0) * (period / (2 * np.pi))

    def lean_cmd(t):
        return sgn*phi_amp * np.sin(2*np.pi*t/period)
    def accel_cmd(t):
        return 0.0

    x0 = np.zeros(6)
    x0[idx_true['x']]   = rng.uniform(100, 130)           # far from the sensor at the origin
    x0[idx_true['y']]   = rng.uniform(-3, 3)
    x0[idx_true['psi']] = np.pi - sgn * K                 #  "toward the sensor"
    x0[idx_true['v']]   = v0
    T_end = min(15.0, (x0[idx_true['x']] - 15.0) / v0) 
    
    return lean_cmd, accel_cmd, x0, T_end
def make_approach(rng, params):
    phi_amp = rng.uniform(0.3, 0.6) * params['phi_max']
    period = rng.uniform(6, 10)
    v0 = rng.uniform(10, 15)
    x0 = np.zeros(6)
    x0[idx_true['x']] = rng.uniform(100, 130); x0[idx_true['y']] = rng.uniform(-5, 5)
    x0[idx_true['psi']] = np.pi + rng.uniform(-0.1, 0.1); x0[idx_true['v']] = v0
    lean = lambda t: phi_amp * np.sin(2 * np.pi * t / period)
    acc = lambda t: 0.0
    T_end = min(15.0, (x0[idx_true['x']] - 15.0) / v0)
    return lean, acc, x0, T_end

def _ramp(t, t0, width=0.3):
    # used to have command contionous and smooth when takung of or stipping
    s = np.clip((t - t0) / width, 0.0, 1.0)
    return s * s * (3 - 2 * s)


def make_stop_line(rng, params):
    # dimulating a bike approaching but then braking smootly to stop in front of it in a routine way
    v0 = rng.uniform(11, 16)
    a_b = rng.uniform(0.25, 0.5) * params['a_brake_max']
    t_b = rng.uniform(1.5, 3.0)                       # start brake
    d_stop = rng.uniform(20, 40)                      # final distance from the sensor [m]
    x0 = np.zeros(6)
    x0[idx_true['x']] = d_stop + v0**2 / (2 * a_b) + v0 * t_b
    x0[idx_true['y']] = rng.uniform(-3, 3)
    x0[idx_true['psi']] = np.pi + rng.uniform(-0.05, 0.05)
    x0[idx_true['v']] = v0
    t_stop = t_b + v0 / a_b
    lean = lambda t: 0.0
    acc = lambda t: -a_b * _ramp(t, t_b) * (1.0 - _ramp(t, t_stop))
    return lean, acc, x0, t_stop + 2.0


def make_evasive(rng, params):
    # evasive turn with short brake so its more of a pulse rather than smmooth like the other situation
    v0 = rng.uniform(12, 18)
    A = rng.uniform(0.7, 0.95) * params['phi_max']
    t_e = rng.uniform(1.5, 3.0)
    T_s = rng.uniform(1.4, 2.2)                       # duration of the fast braking
    x0 = np.zeros(6)
    x0[idx_true['x']] = rng.uniform(110, 140)
    x0[idx_true['y']] = rng.uniform(-3, 3)
    x0[idx_true['psi']] = np.pi + rng.uniform(-0.05, 0.05)
    x0[idx_true['v']] = v0
    sgn = rng.choice([-1.0, 1.0])
    lean = lambda t: sgn * A * np.sin(2 * np.pi * (t - t_e) / T_s) if t_e <= t <= t_e + T_s else 0.0
    acc = lambda t: -0.15 * params['a_brake_max'] * _ramp(t, t_e) * (1.0 - _ramp(t, t_e + T_s))
    return lean, acc, x0, min(12.0, (x0[T['x']] - 20.0) / v0)
SCENARIOS = {
    'approach': make_approach,
    's_curve': make_s_curve,
    'stop_line': make_stop_line,
    'evasive': make_evasive
}