import numpy as np
from ..models import G_filter, Q_filter
from ..sensors import SENSORS
from ..metrics import nees, nis
from ..utils import wrap_angle, idx_filter
from .ekf import build_events
I = idx_filter
MODES = ('cv', 'ctrv', 'ctra')

def _f_pts(X, mode):
    if mode not in MODES:
        raise ValueError(f'unknown mode {mode!r}')
    F = np.zeros_like(X)
    v, psi = X[:, I['v']], X[:, I['psi']]
    F[:, I['px']] = v * np.cos(psi)
    F[:, I['py']] = v * np.sin(psi)
    if mode in ('ctrv', 'ctra'):
        F[:, I['psi']] = X[:, I['w']]
    if mode == 'ctra':
        F[:, I['v']] = X[:, I['a']]
    return F

#another function than the one in truth since i there are different states fir truth so to not hcngae whole codebase i make another her
def _rk4_pts(X, h, mode):
    k1 = _f_pts(X, mode)
    k2 = _f_pts(X + 0.5 * h * k1, mode)
    k3 = _f_pts(X + 0.5 * h * k2, mode)
    k4 = _f_pts(X + h * k3, mode)
    return X + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
def weights(n, alpha=1.0, beta=2.0, kappa=0.0):
    lam = alpha**2 * (n + kappa) - n
    Wm = np.full(2 * n + 1, 0.5 / (n + lam))
    Wc = Wm.copy()
    Wm[0] = lam / (n + lam)
    Wc[0] = lam / (n + lam) + 1 - alpha**2 + beta
    return lam, Wm, Wc




def _sqrt(P):
    try:
        return np.linalg.cholesky(P)
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(0.5 * (P + P.T))
        return V @ np.diag(np.sqrt(np.clip(w, 1e-12, None)))
def sigma_points(x, P, lam):
    n = len(x)
    L = _sqrt((n + lam) * P)
    X = np.empty((2 * n + 1, n))
    X[0] = x
    X[1:n + 1] = x + L.T
    X[n + 1:] = x - L.T
    return X
def predict(x, P, t0, t1, mode, Q, alpha=1.0, beta=2.0, kappa=0.0, max_dt=0.05):
    if t1 <= t0:
        return x, P
    n = len(x)
    lam, Wm, Wc = weights(n, alpha, beta, kappa)
    G = G_filter(mode)
    GQG = G @ Q @ G.T

    n_sub = int(np.ceil((t1 - t0) / max_dt))
    h = (t1 - t0) / n_sub
    for _ in range(n_sub):
        Xp = _rk4_pts(sigma_points(x, P, lam), h, mode)
        x = Wm @ Xp
       
        D = Xp - x
        P = (Wc[:, None] * D).T @ D + GQG * h
        P = 0.5 * (P + P.T)
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(P))):
        raise RuntimeError(f'UKF diverged between t={t0:.2f} and {t1:.2f}')
    return x, P

def update(x, P, z, sensor, R_scale=1.0, alpha=1.0, beta=2.0, kappa=0.0):
   
    # returns the same things as the ekf.update so the its easier to swap out the filters
    n = len(x)
    lam, Wm, Wc = weights(n, alpha, beta, kappa)
    ar = sensor['angle_rows']
    R = sensor['R'] * R_scale
    X = sigma_points(x, P, lam)
    Z = np.array([sensor['h'](p) for p in X])                
    
    dZ = Z - Z[0]                                            
    dZ[:, ar] = wrap_angle(dZ[:, ar])
    zbar = Z[0] + Wm @ dZ
    Dz = dZ - (zbar - Z[0])                                    
    Dz[:, ar] = wrap_angle(Dz[:, ar])
    Dx = X - x

    W = (Wc[:, None] * Dz).T @ Dz + R
    Pxz = (Wc[:, None] * Dx).T @ Dz
    K = np.linalg.solve(W, Pxz.T).T

    innov = z - zbar
    innov[ar] = wrap_angle(innov[ar])
    x_new = x + K @ innov
    P_new = P - K @ W @ K.T
    P_new = 0.5 * (P_new + P_new.T)
    
    d = nis(innov, W)
    loglik = -0.5 * (d + np.linalg.slogdet(2 * np.pi * W)[1])
    return x_new, P_new, innov, W, d, loglik
def run_ukf(Xf, t, meas, mode, x0_hat, P0, t_out, Q=None, R_scale=1.0,
            alpha=1.0, beta=2.0, kappa=0.0, max_dt=0.05):
    # as with update takes same inputas ekf counterpart and same with output so i ca  just swap out filters. has same setup as ekf just swapped for the ukf meachanis needed
    Q = Q_filter(mode) if Q is None else Q
    dt = t[1] - t[0]
    events = build_events(meas, t_out)
    x, P, t_cur = x0_hat.copy(), P0.copy(), 0.0
    n_out = len(t_out)
    
    xh = np.zeros((n_out, 6)); sig = np.zeros((n_out, 6))
    err = np.zeros((n_out, 6)); nees_o = np.zeros(n_out)
    
    upd = {name: dict(t=[], innov=[], S=[], nis=[]) for name in meas}
    
    
    
    j = 0
    for te, _, kind, name, k in events:
        x, P = predict(x, P, t_cur, te, mode, Q, alpha, beta, kappa, max_dt)
        t_cur = max(t_cur, te)
        if kind == 'upd':
            z = meas[name][1][k]
            rs = R_scale.get(name, 1.0) if isinstance(R_scale, dict) else R_scale
            x, P, innov, W, d, _ = update(x, P, z, SENSORS[name], rs, alpha, beta, kappa)
            u = upd[name]
            u['t'].append(te); u['innov'].append(innov); u['W'].append(W); u['nis'].append(d)
        else:
            i = int(round(te / dt))
            e = Xf[i] - x
            e[2] = wrap_angle(e[2])
            xh[j], sig[j], err[j] = x, np.sqrt(np.diag(P)), e
            nees_o[j] = nees(e, P)
            j += 1
    return dict(t=np.asarray(t_out), x=xh, sig=sig, err=err, nees=nees_o, upd=upd)