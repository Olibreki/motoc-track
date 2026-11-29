import numpy as np
from .utils import idx_filter,wrap_angle
import scipy.stats as stats 

def nis(innov, W):
    return float(innov @ np.linalg.solve(W,innov))


def nees(err, P):
    e = np.array(err, dtype=float)                       
    e[idx_filter['psi']] = wrap_angle(e[idx_filter['psi']])  
    return float(e @ np.linalg.solve(P, e))

def chi_square_bound(dof,num_trials, level=0.95):
    lo,hi = stats.chi2.ppf([1-level,level],num_trials*dof)/num_trials
    return lo,hi


def stitch(pr, po,n):
    out = np.empty((2*n+1, 4)); out[0] = po[0]; out[1::2] = pr[1:]; out[2::2] = po[1:]
    return out