# functions that make it easier to have overview and mimize errors
import numpy as np
def wrap_angle(angle):
    return(np.arctan2(np.sin(angle),np.cos(angle)))

idx_filter = dict(px=0,py=1,psi=2,v=3,a=4,w=5)
idx_true = dict(x=0,y=1,psi=2,v=3,phi=4,a=5)



def to_filter_order(X, w):
    """Truth array (steps, 6) + yaw rate (steps,) -> filter-order array [px,py,psi,v,a,w]."""
    I = idx_true
    return np.column_stack([X[:, I['x']], X[:, I['y']], X[:, I['psi']],
                            X[:, I['v']], X[:, I['a']], w])

def make_rng(seed, run=0):
    """One independent, reproducible stream per Monte Carlo run."""
    return np.random.default_rng([seed, run])