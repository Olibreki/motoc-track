import numpy as np
from joblib import Parallel, delayed

from .config import make_params, dt, P0_std,sw_rate
from .utils import make_rng, to_filter_order
from .scenarios import SCENARIOS
from .truth import simulate
from .sensors import simulate_sensor
from .models import Q_filter
from .filters.ekf import run_ekf
from .filters.ukf import run_ukf
from .filters.imm import run_imm
from .filters.pf import run_pf
from .config import Q_SCALE
from .config import DITHER,PF_DITHER_SCALE,PF_N_PARTICLES
from .config import v_eps
from.utils import idx_true
from .config import g
# used for monte carlo but is modular and reusuaable for many other parts like q sweep , rsweep , comparing filters and seeting a singular monte carlo run

def one_run(seed,run,scenario,sensors,config,t_est_dt=0.1): # meausements and truth only generated once so when comparing its on the same data and then config uses that to get the different modes and etc
    rng = make_rng(seed, run)
    name, _, sev = scenario.partition('@')
    params = make_params(rng)
    params['phi_max'] *= float(sev) if sev else 1.0
    lean, acc, x0, T_end = SCENARIOS[name](rng, params)
    t, X, w = simulate(lean, acc, x0, params, dt, T_end)
    Xf = to_filter_order(X, w)
    meas = {s: simulate_sensor(s, Xf, t, rng) for s in sensors}
    x0_hat = Xf[0] + P0_std * rng.standard_normal(6)
    t_out =np.arange(0.0,t[-1]-1e-9,t_est_dt)
    P0 = np.diag(P0_std**2)
    outs = []
    timestep = np.round(t_out/dt).astype(int)
    lean_t = X[timestep,idx_true['phi']]
    v_true = X[timestep,idx_true['v']]

    for c,cfg in enumerate(config):
        setup = cfg.get('filter','ekf')
        try:
            if setup =='imm':
                modes = cfg.get('modes',['cv','ctrv','ctra'])
                q_scaler = {m: cfg.get('qscale', Q_SCALE).get(m, 1.0) if isinstance(cfg.get('qscale', Q_SCALE), dict)
                      else cfg.get('qscale', 1.0) for m in modes}
                r = run_imm(Xf,t,meas,modes,x0_hat,P0,t_out,qscales=q_scaler,R_scale= cfg.get('rscale',1),switch_rate=cfg.get('switch_rate',sw_rate),zero_state = cfg.get('zero_state', False))
            elif setup =='pf':
                mode = cfg['mode']
                r = run_pf(Xf,t,meas,mode,x0_hat,P0,t_out,Q=Q_filter(mode,cfg.get('qscale',1.0)),R_scale=cfg.get('rscale', 1.0),
                           rng=np.random.default_rng([seed, run, 7, c]),
                           n_particles=cfg.get('n_particles', PF_N_PARTICLES),dither=cfg.get('dither_scale', PF_DITHER_SCALE) * DITHER)
            
            elif setup == 'ukf':
                mode = cfg['mode']
                r = run_ukf(Xf,t,meas,mode,x0_hat,P0,t_out,Q=Q_filter(mode, cfg.get('qscale', 1.0)),
                            R_scale=cfg.get('rscale', 1.0))
            else:
                mode = cfg['mode']
                r = run_ekf(Xf,t,meas,mode,x0_hat,P0,t_out,Q=Q_filter(mode, cfg.get('qscale', 1.0)),
                            R_scale=cfg.get('rscale', 1.0))
        except RuntimeError:                         
            n = len(t_out)
            r = dict(t=t_out, x=np.full((n, 6), np.nan), sig=np.full((n, 6), np.nan),
                     err=np.full((n, 6), np.nan), nees=np.full(n, np.nan),
                     upd={s: dict(t=[], innov=[], W=[], nis=[]) for s in sensors})
        r['lean_err'] = lean_t - lean_from_state(r['x'])
        r['v_true'] = v_true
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
    mu = [np.array([o[c]['mu'][:L] for o in outs]) if 'mu' in outs[0][c] else None for c in range(C)]

    return dict(t=outs[0][0]['t'][:L], nees=stack('nees'), err=stack('err'),mu = mu,lean_err=stack('lean_err'), v_true=stack('v_true')
                ,sig=stack('sig'), nis=nis, configs=cfg, N=n_trials,
                scenario=scenarios, sensors=sensors)


# since filter does niot have the lean a as a state but turth has it we make the reverse of the truth . calculates lean from speed and yaw rate so we can compare it

def lean_from_state(Xh):
    v = np.maximum(Xh[..., 3], 0.0)
    w = Xh[..., 5]
    return np.arctan(w * (v**2 + v_eps**2) / (g * np.maximum(v, 0.5)))