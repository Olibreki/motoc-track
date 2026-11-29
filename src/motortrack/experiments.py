import numpy as np
from joblib import Parallel, delayed

from .config import make_params, dt, P0_std
from .utils import make_rng, to_filter_order
from .scenarios import SCENARIOS
from .truth import simulate
from .sensors import simulate_sensor
from .models import Q_filter
from .filters.ekf import run_ekf

# used for monte carlo but is modular and reusuaable for many other parts like q sweep , rsweep , comparing filters and seeting a singular monte carlo run

def one_run(seed,run,scenario,sensors,config,t_est_dt=0.1): # meausements and truth only generated once so when comparing its on the same data and then config uses that to get the different modes and etc
    rng = make_rng(seed, run)
    params = make_params(rng)
    lean, acc, x0, T_end = SCENARIOS[scenario](rng, params)
    t, X, w = simulate(lean, acc, x0, params, dt, T_end)
    Xf = to_filter_order(X, w)
    meas = {s: simulate_sensor(s, Xf, t, rng) for s in sensors}
    x0_hat = Xf[0] + P0_std * rng.standard_normal(6)
    t_out =np.arange(0.0,t[-1]-1e-9,t_est_dt)
    P0 = np.diag(P0_std**2)
    outs = []
    for cfg in config:
        mode = cfg['mode']
        try:
            r = run_ekf(Xf, t, meas, mode, x0_hat, P0, t_out,
                        Q=Q_filter(mode, cfg.get('qscale', 1.0)),
                        R_scale=cfg.get('rscale', 1.0))
        except RuntimeError:                         
            n = len(t_out)
            r = dict(t=t_out, x=np.full((n, 6), np.nan), sig=np.full((n, 6), np.nan),
                     err=np.full((n, 6), np.nan), nees=np.full(n, np.nan),
                     upd={s: dict(t=[], innov=[], S=[], nis=[]) for s in sensors})
        outs.append(r)
    return outs

def run_mc(n_trials, scenarios,sensors,cfg,seed,n_jobs=-1): # ton beba ble to run monte carlo trial in paralelell so it goes fasater and then stack it
    outs = Parallel(n_jobs=n_jobs)(
        delayed(one_run)(seed, r, scenarios, sensors, cfg) for r in range(n_trials))
    C = len(cfg)
    L = min(len(o[0]['t']) for o in outs)
    stack = lambda key: np.array([[o[c][key][:L] for c in range(C)] for o in outs])
    nis = [{s: np.concatenate([o[c]['upd'][s]['nis'] for o in outs]) for s in sensors}
           for c in range(C)]
    return dict(t=outs[0][0]['t'][:L], nees=stack('nees'), err=stack('err'),
                sig=stack('sig'), nis=nis, configs=cfg, N=n_trials,
                scenario=scenarios, sensors=sensors)