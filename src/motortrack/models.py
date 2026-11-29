import numpy as np
from .utils import idx_filter
from .config import Q_BASE

def f_filter(x,t,mode):
    v, psi,w,a = x[idx_filter['v']], x[idx_filter['psi']],x[idx_filter['w']],x[idx_filter['a']]
    f = np.zeros(6)
    f[idx_filter['px']] = v*np.cos(psi)
    f[idx_filter['py']] = v*np.sin(psi)
    if mode in('ctrv','ctra'):
        f[idx_filter['psi']] =w
    if mode =='ctra':
        f[idx_filter['v']] =a
    return f 
def A_filter(x, mode):
    
    v, psi = x[idx_filter['v']], x[idx_filter['psi']]
    A = np.zeros((6, 6))

    # position rows: same in every mode
    A[idx_filter['px'], idx_filter['psi']] = -v*np.sin(psi)
    A[idx_filter['px'], idx_filter['v']]   =  np.cos(psi)
    A[idx_filter['py'], idx_filter['psi']] =  v*np.cos(psi)
    A[idx_filter['py'], idx_filter['v']]   =  np.sin(psi)

    if mode in ('ctrv', 'ctra'):
        A[idx_filter['psi'], idx_filter['w']] = 1.0      # psi_dot = omega
    if mode == 'ctra':
        A[idx_filter['v'], idx_filter['a']] = 1.0        # v_dot = a
    return A

def G_filter(mode):
    """Noise input matrix (6x2): which states the two white-noise channels drive."""
    G = np.zeros((6, 2))
    if mode == 'cv':
        G[idx_filter['v'], 0] = 1.0
        G[idx_filter['psi'], 1] = 1.0
    elif mode == 'ctrv':
        G[idx_filter['v'], 0] = 1.0
        G[idx_filter['w'], 1] = 1.0
    elif mode == 'ctra':
        G[idx_filter['a'], 0] = 1.0
        G[idx_filter['w'], 1] = 1.0
    else:
        raise ValueError(f'unknown mode {mode!r}')
    return G

def Q_filter(mode, scale=1.0):
    return scale * np.diag(Q_BASE[mode])

