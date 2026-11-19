import numpy as np
from .utils import idx_true
from .config import g, v_eps
def yaw_rate(phi,v,params):
    w = params['g']*np.tan(phi)* (v/(v**2+params['v_eps']**2))
    return w

def f_true(x, t, lean_cmd, accel_cmd, params):
    I = idx_true
    v, psi, phi, a = x[I['v']], x[I['psi']], x[I['phi']], x[I['a']]
    w = yaw_rate(phi, v,params)
    dx = np.zeros(6)
    dx[I['x']]   = v*np.cos(psi)
    dx[I['y']]   = v*np.sin(psi)
    dx[I['psi']] = w
    dx[I['v']]   = a
    dx[I['phi']] = (lean_cmd - phi)/params['tau_phi']
    dx[I['a']]   = (accel_cmd - a)/params['tau_a']
    return dx
    
def physical_limits(lean_cmd, accel_cmd, phi, v, params):
    # lean limit
    lean_cmd = np.clip(lean_cmd, -params['phi_max'], params['phi_max'])

    # hardware accel / brake limits
    accel_cmd = np.clip(accel_cmd, -params['a_brake_max'], params['a_accel_max'])

    # friction circle, using the actual (lagged) lean
    lat = v * yaw_rate(phi, v,params)
    a_avail = np.sqrt(max(0.0, (params['mu']*params['g'])**2 - lat**2))
    accel_cmd = np.sign(accel_cmd) * min(abs(accel_cmd), a_avail)

    return lean_cmd, accel_cmd

def rk4_step(x, t, dt, lean_cmd, accel_cmd, params):
    k1 = f_true(x,               t,          lean_cmd, accel_cmd, params)
    k2 = f_true(x + 0.5*dt*k1,   t + 0.5*dt, lean_cmd, accel_cmd, params)
    k3 = f_true(x + 0.5*dt*k2,   t + 0.5*dt, lean_cmd, accel_cmd, params)
    k4 = f_true(x + dt*k3,       t + dt,     lean_cmd, accel_cmd, params)
    return x + dt/6 * (k1 + 2*k2 + 2*k3 + k4)

def simulate(lean_fn, accel_fn, x0, params, dt, T):
    n = int(T/dt)
    t = dt * np.arange(n+1)
    X = np.zeros((n+1, 6))
    X[0] = x0
    I = idx_true
    for k in range(n):
        x = X[k]
        phi_c, a_c = physical_limits(lean_fn(t[k]), accel_fn(t[k]),
            x[I['phi']], x[I['v']], params)
        x_next = rk4_step(x, t[k], dt, phi_c, a_c, params)
        if x_next[I['v']] < 0.0:            # no reversing
            x_next[I['v']] = 0.0
            x_next[I['a']] = max(x_next[I['a']], 0.0)
        X[k+1] = x_next

    w = yaw_rate(X[:, I['phi']], X[:, I['v']], params)
    return t, X, w

