import numpy as np
import pytest
from motortrack.utils import idx_true as I
from motortrack.truth import simulate, physical_limits, yaw_rate

DT = 0.01


@pytest.fixture
def params():
    return dict(g=9.81, v_eps=1.0, mu=1.1, phi_max=np.deg2rad(45),
                a_brake_max=0.8*9.81, a_accel_max=0.6*9.81,
                tau_phi=0.3, tau_a=0.3)


def make_x0(v=15.0, psi=0.0):
    x0 = np.zeros(6)
    x0[I['v']] = v
    x0[I['psi']] = psi
    return x0


def fit_circle(x, y):
    A = np.c_[2*x, 2*y, np.ones_like(x)]
    b = x**2 + y**2
    cx, cy, c = np.linalg.lstsq(A, b, rcond=None)[0]
    return np.sqrt(c + cx**2 + cy**2)


def test_straight_line(params):
    v0, psi0, T = 15.0, 0.3, 10.0
    t, X, w = simulate(lambda t: 0.0, lambda t: 0.0, make_x0(v0, psi0), params, DT, T)
    assert np.allclose(X[:, I['v']], v0)
    assert np.allclose(X[:, I['psi']], psi0)
    assert np.isclose(X[-1, I['x']], v0*np.cos(psi0)*T, atol=1e-6)
    assert np.isclose(X[-1, I['y']], v0*np.sin(psi0)*T, atol=1e-6)


def test_steady_turn_radius(params):
    v0, phi_c = 15.0, 0.3
    t, X, w = simulate(lambda t: phi_c, lambda t: 0.0, make_x0(v0), params, DT, 40.0)
    settled = t > 10.0                      # lean lag has died out (tau = 0.3 s)
    R = fit_circle(X[settled, I['x']], X[settled, I['y']])
    R_expected = v0**2/(params['g']*np.tan(phi_c))
    assert R == pytest.approx(R_expected, rel=0.02)   # 2%: regularizer adds ~0.4%


def test_lean_limit_function(params):
    big = 1.5                               # rad, far beyond the limit
    up, _ = physical_limits(+big, 0.0, 0.0, 10.0, params)
    dn, _ = physical_limits(-big, 0.0, 0.0, 10.0, params)
    assert up == pytest.approx(+params['phi_max'])
    assert dn == pytest.approx(-params['phi_max'])


def test_lean_never_exceeds_limit_in_sim(params):
    for sign in (+1, -1):
        t, X, w = simulate(lambda t: sign*1.5, lambda t: 0.0, make_x0(10.0), params, DT, 20.0)
        assert np.max(np.abs(X[:, I['phi']])) <= params['phi_max'] + 1e-9
        assert abs(X[-1, I['phi']]) == pytest.approx(params['phi_max'], abs=1e-3)


def test_friction_circle(params):
    p = dict(params, mu=0.9)                # small mu so the grip budget binds
    phi, v = 0.7, 15.0                      # about 40 deg lean
    lat = v*yaw_rate(phi, v, p)
    budget = np.sqrt((p['mu']*p['g'])**2 - lat**2)
    for sign in (+1, -1):                   # accelerating and braking
        _, a = physical_limits(0.0, sign*100.0, phi, v, p)
        assert np.sqrt(a**2 + lat**2) <= p['mu']*p['g'] + 1e-9
        assert abs(a) == pytest.approx(budget)
        assert np.sign(a) == sign


def test_friction_circle_over_budget_gives_zero_accel(params):
    p = dict(params, mu=0.5)                # lateral demand alone exceeds the budget
    _, a = physical_limits(0.0, 5.0, 0.7, 15.0, p)
    assert a == 0.0


def test_braking_to_a_stop(params):
    t, X, w = simulate(lambda t: 0.0, lambda t: -10.0, make_x0(10.0), params, DT, 15.0)
    assert np.all(np.isfinite(X)) and np.all(np.isfinite(w))
    assert np.min(X[:, I['v']]) >= 0.0
    assert X[-1, I['v']] == 0.0


def test_yaw_rate_is_finite_and_zero_at_standstill(params):
    assert yaw_rate(0.5, 0.0, params) == 0.0
    v = np.linspace(0.0, 30.0, 1000)
    assert np.all(np.isfinite(yaw_rate(0.5, v, params)))


def test_heading_matches_integrated_yaw_rate(params):
    lean = lambda t: 0.4*np.sin(2*np.pi*t/8.0)
    t, X, w = simulate(lean, lambda t: 0.0, make_x0(12.0), params, DT, 30.0)
    w_check = np.gradient(X[:, I['psi']], t)
    assert np.max(np.abs(w_check[5:-5] - w[5:-5])) < 1e-3