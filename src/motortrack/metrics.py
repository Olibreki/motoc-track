import numpy as np
from .utils import idx_filt,wrap_angle
import scipy.stats as stats 

def nis(innov, W):
    return innov @ np.linalg.inv(W) @ innov


def nees(err,P):
    nees = err@np.linalg.solve(P,err)@err
    angle = nees[idx_filt['psi']]
    nees[idx_filt['psi']] = wrap_angle(angle)
    return nees

def chi_square_bound(dof,num_trials, level=0.95):
    lo,hi = stats.chi2.ppf([1-level,level],num_trials*dof)/num_trials
    return lo,hi


def stitch(pr, po,n):
    out = np.empty((2*n+1, 4)); out[0] = po[0]; out[1::2] = pr[1:]; out[2::2] = po[1:]
    return out