import numpy as np
from scipy.linalg import expm

from ..models import Q_filter
from ..sensors import SENSORS
from ..metrics import nees, nis
from ..utils import wrap_angle
from ..config import sw_rate
from .ekf import predict, update, build_events
from ..utils import wrap_angle, idx_filter as idx_filt

floor = 1e-4

def markov(rate,dt,m):
    l = np.full((m,m),rate/(m-1))
    np.fill_diagonal(l,-rate)
    return expm(l*dt)

def mix(x,p,mu,Pi): # mixing step for the imm using every of rthe 3 mdeos and the moe probability
    m = len(x)
    c = Pi.T@mu
    w = (Pi*mu[:,None])/c[None,:]
    x0,p0 = [],[]
    for j in range(m):
        xj = sum(w[i, j] * x[i] for i in range(m))
        Pj = sum(w[i, j] * (p[i] + np.outer(x[i] - xj, x[i] - xj)) for i in range(m))
        x0.append(xj)
        p0.append(0.5 * (Pj + Pj.T))
    return x0, p0, c

UNUSED = {'cv': ['a', 'w'], 'ctrv': ['a'], 'ctra': []}




def combine(x,p,mu):
    #making the moments match between mode
    xo = sum(m*xi for m,xi in zip(mu,x))
    po = sum(m * (Pi + np.outer(xi - xo, xi - xo)) for m, xi, Pi in zip(mu, x, p))
    return xo, 0.5 * (po + po.T)


def run_imm(xf,t,meas,modes,x0_h,p0,t_o,qscales=None, R_scale =1,switch_rate=sw_rate, mu0=None,zero_state = False):
    
    M = len(modes)
    qscales = qscales or {}
    Qs = [Q_filter(m, qscales.get(m, 1.0)) for m in modes]
    dt = t[1] - t[0]
    events = build_events(meas, t_o)

    xs = [x0_h.copy() for _ in range(M)]
    Ps = [p0.copy() for _ in range(M)]
    mu = np.full(M, 1.0 / M) if mu0 is None else np.asarray(mu0, float)
    t_cur = 0.0

    n_out = len(t_o)
    xh = np.zeros((n_out, 6)); sig = np.zeros((n_out, 6))
    err = np.zeros((n_out, 6)); nees_o = np.zeros(n_out); mu_o = np.zeros((n_out, M))
    upd = {name: dict(t=[], innov=[], W=[], nis=[]) for name in meas}
    j_out = 0
    for te, _, kind, name, k in events:
        c = mu
        if te > t_cur:                                          
            Pi = markov(switch_rate, te - t_cur, M)
            x0, P0m, c = mix(xs, Ps, mu, Pi)
            if zero_state:
                pairs = [state_unused(x0[j], P0m[j], modes[j]) for j in range(M)]
                x0 = [p[0] for p in pairs]
                P0m = [p[1] for p in pairs]
            for j in range(M):
                xs[j], Ps[j] = predict(x0[j], P0m[j], t_cur, te, modes[j], Qs[j])
            mu = c
            t_cur = te

        if kind == 'upd':
            z = meas[name][1][k]
            rs = R_scale.get(name, 1.0) if isinstance(R_scale, dict) else R_scale
            innovs, Ws, loglik = [], [], np.zeros(M)
            for j in range(M):
                xs[j], Ps[j], innov, W, _, loglik[j] = update(xs[j], Ps[j], z, SENSORS[name], rs)
                innovs.append(innov); Ws.append(W)
            w = mu.copy()                                         # predicted probabilities weight the innovations
            logmu = np.log(mu) + loglik
            mu = np.exp(logmu - logmu.max())
            mu = np.maximum(mu / mu.sum(), floor)
            mu = mu / mu.sum()
            innov_c = sum(wi * v for wi, v in zip(w, innovs))
            W_c = sum(wi * (Wi + np.outer(v - innov_c, v - innov_c)) for wi, v, Wi in zip(W, innovs, Ws))
            u = upd[name]
            u['t'].append(te); u['innov'].append(innov_c); u['W'].append(W_c); u['nis'].append(nis(innov_c, W_c))
        else:
            x, P = combine(xs, Ps, mu)
            i = int(round(te / dt))
            e = xf[i] - x
            e[2] = wrap_angle(e[2])
            xh[j_out], sig[j_out], err[j_out] = x, np.sqrt(np.diag(P)), e
            nees_o[j_out] = nees(e, P)
            mu_o[j_out] = mu
            j_out += 1
    return dict(t=np.asarray(t_o), x=xh, sig=sig, err=err, nees=nees_o, upd=upd, mu=mu_o, modes=list(modes))
#sets states to zero,needed for pipleine to run script for zero state error using imm
def state_unused(x, P, mode, var=1e-6):
    x = x.copy()
    P = P.copy()
    for s in UNUSED[mode]:
        i = idx_filt[s]
        x[i] = 0.0
        P[i, :] = 0.0
        P[:, i] = 0.0
        P[i, i] = var
    return x, P