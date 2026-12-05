import numpy as np
from ..models import f_filter, A_filter, G_filter, Q_filter
from scipy.integrate import solve_ivp
from ..metrics import wrap_angle, nees
from ..sensors import SENSORS
from ..metrics import nis
def _rhs(t, y,mode,G,Q):
    x = y[:6]
    P = y[6:].reshape(6, 6)
    F =A_filter(x,mode)
    P_dot = F @ P + P @ F.T + G @ Q @ G.T
    return np.concatenate([f_filter(x,t,mode),P_dot.ravel()])

def predict(x,P,t0,t1,mode,Q):
    #continios proopgation for one timestep for both mean and covaraince
    if t1<= t0:
        return x,P
    y0 = np.concatenate([x, P.ravel()])
    sol = solve_ivp(_rhs, (t0, t1), y0, args=(mode, G_filter(mode), Q),
                    rtol=1e-6, atol=1e-9)
    if (not sol.success) or (not np.all(np.isfinite(sol.y))):
        raise RuntimeError(f'EKF diverged between t={t0:.2f} and {t1:.2f}: {sol.message}')
    y = sol.y[:, -1]
    P = y[6:].reshape(6, 6)
    return y[:6], 0.5*(P.T+P)# P is mathematically symmetric but solve ip solves as independent numbers so this removes rounding error or atleast minimizes
def update(x,P,z,sensor,R_scale = 1.0):
    H = sensor['H'](x)
    R = sensor['R']*R_scale
    innovat = z - sensor['h'](x)
    W = H@P@H.T+R
    C = P@H.T
    K = np.linalg.solve(W,C.T).T
    x_n = x+K@innovat
    A = np.eye(len(x))-K@H
    P_n = A@P@A.T+ K@R@K.T
    P_n = 0.5*(P_n.T+P_n)
    d = nis(innovat,W)
    loglik = -0.5 * (d + np.linalg.slogdet(2 * np.pi * W)[1])
    return x_n, P_n, innovat, W, d, loglik
    
def build_events(sensor_n,t_est):
    event = [] #[timer,order,kind,name,k]
    for name, (tm,_) in sensor_n.items():    ### have to process everythig in chronologial order and the sensor have different rates. 
        for k ,tk in enumerate(tm):
            event.append((round(float(tk),9),0,'upd',name,k))
    for t_out in t_est:
        event.append((round(float(t_out), 9), 1, 'out', None, None))
    event.sort(key=lambda e: (e[0],e[1]))
    return event

def run_ekf(X,t,sensor_n,mode,x0_h,P0,t_est,Q= None,R_scale =1): 
    
    Q = Q_filter(mode) if Q is None else Q
    dt = t[1]- t[0]
    
    event = build_events(sensor_n,t_est)
    x,P,t_cur = x0_h.copy(), P0.copy(), 0.0
    N = len(t_est)
    xh = np.zeros((N, 6)); sig = np.zeros((N, 6))
    err = np.zeros((N, 6)); nees_o = np.zeros(N)
    upd = {name: dict(t=[], innov=[], W=[], nis=[]) for name in sensor_n}
    j = 0
    for te, _, kind, name, k in event:
        x, P = predict(x, P, t_cur, te, mode, Q)
        t_cur = max(t_cur, te)
        if kind == 'upd':
            z = sensor_n[name][1][k]
            rs = R_scale.get(name, 1.0) if isinstance(R_scale, dict) else R_scale
            x, P, innov, W, d, _ = update(x, P, z, SENSORS[name],rs)
            u = upd[name]
            u['t'].append(te); u['innov'].append(innov); u['W'].append(W); u['nis'].append(d)
        else:
            i = int(round(te / dt))
            e = X[i] - x
            e[2] = wrap_angle(e[2])
            xh[j], sig[j], err[j] = x, np.sqrt(np.diag(P)), e
            nees_o[j] = nees(e, P)
            j += 1
    return dict(t=np.asarray(t_est), x=xh, sig=sig, err=err, nees=nees_o, upd=upd)

    