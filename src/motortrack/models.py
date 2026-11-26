import numpy as np
from .utils import idx_filt

def f_filter(x,t,mode):
    v, psi,w,a = x[idx_filt['v']], x[idx_filt['psi']],x[idx_filt['w']],x[idx_filt['a']]
    f = np.zeros((1,6))
    f[idx_filt['px']] = v*np.cos(psi)
    f[idx_filt['py']] = v*np.sin(psi)
    if mode in('ctrv','ctra'):
        f[idx_filt['psi']] =w
    if mode =='ctra':
        f[idx_filt['v']] =a
    return f 
def A_filter(x, mode):
    
    v, psi = x[idx_filt['v']], x[idx_filt['psi']]
    A = np.zeros((6, 6))

    # position rows: same in every mode
    A[idx_filt['px'], idx_filt['psi']] = -v*np.sin(psi)
    A[idx_filt['px'], idx_filt['v']]   =  np.cos(psi)
    A[idx_filt['py'], idx_filt['psi']] =  v*np.cos(psi)
    A[idx_filt['py'], idx_filt['v']]   =  np.sin(psi)

    if mode in ('ctrv', 'ctra'):
        A[idx_filt['psi'], idx_filt['w']] = 1.0      # psi_dot = omega
    if mode == 'ctra':
        A[idx_filt['v'], idx_filt['a']] = 1.0        # v_dot = a
    return A

def G_filter(mode):
    return 2

def Q_filter(mode):
    return 1

