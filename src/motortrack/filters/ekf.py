import numpy as np
from ..models import f_filter, A_filter, G_filter, Q_filter
from scipy.integrate import solve_ivp
from ..sensors import SENSORS
from ..metrics import nis
def _rhs(t, y,Q,mode,G):
    x = y[:6]
    P = y[6:].reshape(6, 6)
    F =A_filter(x,mode)
    P_dot = F @ P + P @ F.T + G @ Q @ G.T
    return np.concatenate([f_filter(x,t,mode),P_dot.ravel()])

def predict(x,P,t0,t1,mode,Q):
    #continios proopgation for one timestep for both mean and covaraince
    if t1<= t0:
        return x,P
    y0 = np.concatenate([x, P.ravel()])
    sol = solve_ivp(_rhs, (t0, t1), y0, args=(mode, G_filter(mode), Q),
                    rtol=1e-6, atol=1e-9)
    if (not sol.success) or (not np.all(np.isfinite(sol.y))):
        raise RuntimeError(f'EKF diverged between t={t0:.2f} and {t1:.2f}: {sol.message}')
    y = sol.y[:, -1]
    P = y[6:].reshape(6, 6)
    return y[:6], 0.5*(P.T+P)# P is mathematically symmetric but solve ip solves as independent numbers so this removes rounding error or atleast minimizes
def update(x,P,z,sensor):
    H = sensor['H'](x)
    R = sensor['R'](x)
    innovat = z - sensor('h')(x)
    W = H@P@H.T+R
    C = P@H.T
    K = np.linalg.solve(W,C)
    x_n = x+K@innovat
    A = np.eye(len(x))-K@H
    P_n = A@P@A.T+ K@R@K.T
    P_n = 0.5(P_n.T+P_n)
    d = nis(innovat,W)
    loglik = -0.5 * (d + np.linalg.slogdet(2 * np.pi * S)[1])
    return x_n, P_n, innovat, W, d, loglik
    



def run_ekf(x_true, z,Qf=Q,R_f = R): # make Q and R be input for artificial Q and R mismatch tests
    y0 = np.concatenate([x0_hat, P0.ravel()])     
    t_prev = 0

    err_pr = np.zeros((n+1, 4)); err_po = np.zeros((n+1, 4))
    sig_pr = np.zeros((n+1, 4)); sig_po = np.zeros((n+1, 4))
    innov_all = np.full(n+1, np.nan); W_all = np.full(n+1, np.nan); nis_all = np.full(n+1, np.nan)

    nees_all =np.full(n+1, np.nan)
    x_pr = np.full((len(t_sim), 4), np.nan); x_pr[0] = x0_hat

    err_pr[0] = err_po[0] = x_true[:, 0] - x0_hat

    sig_pr[0] = sig_po[0] = np.sqrt(np.diag(P0))

    for k, index in enumerate(idx):
        t_seg = t_sim[t_prev:index+1]
        sol = solve_ivp(rhs, (t_seg[0], t_seg[-1]), y0, t_eval=t_seg, rtol=1e-6, atol=1e-9,args=(Qf,))
        
        if (not sol.success) or (not np.all(np.isfinite(sol.y))):
            raise RuntimeError(f'diverged at t = {t_seg[0]:.0f} s: {sol.message}')
        x_pr[t_prev:index+1] = sol.y[:4].T
        x_hat_m = sol.y[:4, -1]
        
        P_hat_m = sol.y[4:, -1].reshape(4, 4)
        W = H @ P_hat_m @ H.T + R_f
        C = P_hat_m @ H.T
        K = C @ np.linalg.inv(W)


        innov = z[k] - H @ x_hat_m
        x_hat_p = x_hat_m + K @ innov
        A = np.eye(4) - K @ H  # joseph from
        P_hat_p = A @ P_hat_m @ A.T + K @ R_f @ K.T      
        P_hat_p = 0.5*(P_hat_p + P_hat_p.T)

        innov_all[k+1] = innov.item()
        W_all[k+1] = W.item()
        nis_all[k+1] = (innov @ np.linalg.inv(W) @ innov).item()
        err_pr[k+1] = x_true[:, index] - x_hat_m
        err_po[k+1] = x_true[:, index] - x_hat_p

        nees_all[k+1] = err_po[k+1]@np.linalg.inv(P_hat_p)@err_po[k+1]        
        sig_pr[k+1] = np.sqrt(np.diag(P_hat_m))
        sig_po[k+1] = np.sqrt(np.diag(P_hat_p))

        y0 = np.concatenate([x_hat_p, P_hat_p.ravel()])
        t_prev = index

    return dict(x_pr=x_pr, err_pr=err_pr, err_po=err_po, sig_pr=sig_pr, sig_po=sig_po,
                innov=innov_all, W=W_all, nis=nis_all,nees=nees_all)

