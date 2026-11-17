from config import *
from utils import *
def lean_cmd(t):
    return phi
def accel_cmd(t):
    return a
def yaw_rate(phi,v):
    w = g*np.tan(phi)* (v/(v**2+speed_reg))
    return w

def f_true(x, t, lean_cmd, accel_cmd, params):
    I = idx_true
    v, psi, phi, a = x[I['v']], x[I['psi']], x[I['phi']], x[I['a']]
    w = yaw_rate(phi, v)
    dx = np.zeros(6)
    dx[I['x']]   = v*np.cos(psi)
    dx[I['y']]   = v*np.sin(psi)
    dx[I['psi']] = w
    dx[I['v']]   = a
    dx[I['phi']] = (lean_cmd - phi)/params['tau_phi']
    dx[I['a']]   = (accel_cmd - a)/params['tau_a']
    return dx
    
def physical_limits(lean_cmd,accel_cmd,v):
    if lean_cmd >phi_max:
        lean_cmd =phi_max
    elif -lean_cmd<-phi_max:
        lean_cmd = -phi_max

    vw = g*np.tan(lean_lag)
    a_avail = np.sqrt((mu*g)**2-(vw)**2)
    accel_cmd = np.sign(accel_cmd)*np.min( np.abs(accel_cmd) , a_avail )
    return lean_cmd,accel_cmd

