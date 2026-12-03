import numpy as np
from ..models import G_filter, Q_filter
from ..sensors import SENSORS
from ..metrics import nees, nis
from ..utils import wrap_angle, idx_filt
from .ekf import build_events
I = idx_filt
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