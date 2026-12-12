import numpy as np

from ..models import G_filter, Q_filter
from ..sensors import SENSORS
from ..config import sx, sy
from ..metrics import nees
from ..utils import wrap_angle, idx_filter
from .ekf import build_events
from .ukf import _rk4_pts
from ..config import DITHER

def _h_pts(name, X):
    
    dx = X[:, idx_filter['px']] - sx
    dy = X[:, idx_filter['py']] - sy
    r = np.hypot(dx, dy)
    az = np.arctan2(dy, dx)

    if name == 'lidar':
        return np.column_stack([r, az])
    if name == 'radar':
        return np.column_stack([r, az, X[:, idx_filter['v']] * np.cos(X[:, idx_filter['psi']] - az)])
    if name == 'camera':
        return az[:, None]
    raise ValueError(f'unknown sensor {name!r}')
def init_particles(x0_hat, P0, n_particles, rng):
    L = np.linalg.cholesky(P0)
    X = x0_hat + rng.standard_normal((n_particles, len(x0_hat))) @ L.T
    return X, np.full(n_particles, 1.0 / n_particles)





def update(X, w, z, name, R_scale=1.0):
    s = SENSORS[name]
    Rinv = np.linalg.inv(s['R'] * R_scale)
    res = z - _h_pts(name, X)

    res[:, s['angle_rows']] = wrap_angle(res[:, s['angle_rows']])
    
    md = np.einsum('ij,jk,ik->i', res, Rinv, res)            # squared Mahalanobis
    logw = np.log(np.maximum(w, 1e-300)) - 0.5 * md

    m = logw.max()
    if not np.isfinite(m):
        raise RuntimeError("no particle explains the measurement")
    w_new = np.exp(logw - m)


    return w_new / w_new.sum()

def predict(X, t0, t1, mode, Q, rng, max_dt=0.05,dither = DITHER):
    if t1 <= t0:
        return X
    G = G_filter(mode)

    sq = np.sqrt(np.diag(Q))
    n_sub = int(np.ceil((t1 - t0) / max_dt))
    h = (t1 - t0) / n_sub

    for _ in range(n_sub):
        X = _rk4_pts(X, h, mode)
        X = X + (rng.standard_normal((len(X), 2)) * sq * np.sqrt(h)) @ G.T
        if dither is not None:
            X = X + rng.standard_normal(X.shape) * (dither * np.sqrt(h))
    return X
def ess(w):
    return 1.0 / np.sum(w**2)





def systematic(w, rng):
    N = len(w)
    pos = (rng.random() + np.arange(N)) / N
    cum_sum = np.cumsum(w)
    cum_sum[-1] = 1.0
    return np.searchsorted(cum_sum, pos)


def estimate(X, w):
    mean = w @ X
    D = X - mean
    P = (w[:, None] * D).T @ D
    return mean, P + 1e-12 * np.eye(X.shape[1])


def resample(X, w, rng, bw_scale=0.3):
    N, n = X.shape
    _, P = estimate(X, w)
    idx = systematic(w, rng)
    L = np.linalg.cholesky(P)

    bw = bw_scale * (4.0 / ((n + 2) * N)) ** (1.0 / (n + 4))
    Xn = X[idx] + bw * (rng.standard_normal((N, n)) @ L.T)
    return Xn, np.full(N, 1.0 / N)
#same infra as the other filters to keei modular and easily called on.
def run_pf(Xf, t, meas, mode, x0_hat, P0, t_out, Q=None, R_scale=1.0, rng=None,
           n_particles=3000, ess_frac=0.5, bw_scale=0.3, max_dt=0.05,dither=DITHER):
    Q = Q_filter(mode) if Q is None else Q
    rng = np.random.default_rng(0) if rng is None else rng
    dt = t[1] - t[0]

    events = build_events(meas, t_out)

    X, w = init_particles(x0_hat, P0, n_particles, rng)
    t_cur = 0.0
    n_out = len(t_out)

    xh = np.zeros((n_out, 6)); sig = np.zeros((n_out, 6))
    err = np.zeros((n_out, 6)); nees_o = np.zeros(n_out); ess_o = np.zeros(n_out)
    upd = {name: dict(t=[], innov=[], S=[], nis=[]) for name in meas}

    j = 0
    for te, _, kind, name, k in events:
        X = predict(X, t_cur, te, mode, Q, rng, max_dt,dither)
        t_cur = max(t_cur, te)
        if kind == 'upd':
            z = meas[name][1][k]

            rs = R_scale.get(name, 1.0) if isinstance(R_scale, dict) else R_scale
            w = update(X, w, z, name, rs)
            
            if ess(w) < ess_frac * n_particles:
                X, w = resample(X, w, rng, bw_scale)
        else:
            x, P = estimate(X, w)
            i = int(round(te / dt))
            e = Xf[i] - x
            e[2] = wrap_angle(e[2])
            
            
            xh[j], sig[j], err[j] = x, np.sqrt(np.diag(P)), e
            nees_o[j] = nees(e, P)
            
            
            ess_o[j] = ess(w)
            j += 1
    return dict(t=np.asarray(t_out), x=xh, sig=sig, err=err, nees=nees_o, upd=upd, ess=ess_o)