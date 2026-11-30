import numpy as np
from motortrack.config import make_params, dt, t_end
from motortrack.scenarios import make_s_curve
from motortrack.truth import simulate
from motortrack.plotting import create_fig_truth_scenario 
seed = np.random.default_rng(29)
params = make_params(seed)
lean_cmd,accel_cmd,x0,t_out = make_s_curve(seed,params)
t_step,state_matrix,yaw = simulate(lean_cmd,accel_cmd,x0,params,dt,t_end)
create_fig_truth_scenario(state_matrix,t_step,yaw,'S_curve')