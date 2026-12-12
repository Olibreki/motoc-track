import numpy as np
import pytest
from motortrack.utils import num_jac, idx_filt as I
from motortrack.models import f_filter, A_filter, G_filter, Q_filter
from motortrack.sensors import (h_lidar, H_lidar, h_radar, H_radar, h_camera, H_camera)
from motortrack.metrics import nees, nis, chi2_bounds


def rand_state(rng):
    return np.array([rng.uniform(20, 80), rng.uniform(-15, 15), rng.uniform(-3, 3),
                     rng.uniform(3, 25), rng.uniform(-3, 3), rng.uniform(-0.5, 0.5)])


@pytest.mark.parametrize('mode', ['cv', 'ctrv', 'ctra'])
def test_A_matches_numeric(mode):
    rng = np.random.default_rng(1)
    for _ in range(5):
        x = rand_state(rng)
        assert np.allclose(A_filter(x, mode), num_jac(lambda s: f_filter(s, 0.0, mode), x), atol=1e-6)


@pytest.mark.parametrize('h,H', [(h_lidar, H_lidar), (h_radar, H_radar), (h_camera, H_camera)])
def test_H_matches_numeric(h, H):
    rng = np.random.default_rng(2)
    for _ in range(5):
        x = rand_state(rng)
        assert np.allclose(H(x), num_jac(h, x), atol=1e-6)


def test_h_known_point():
   
    x = np.array([30.0, 40.0, 0.0, 10.0, 0.0, 0.0])
    assert np.allclose(h_lidar(x), [50.0, np.arctan2(40, 30)])


def test_doppler_signs():
    az = np.arctan2(40, 30)
    x = np.array([30.0, 40.0, az, 10.0, 0, 0])            # moving straight away
    assert h_radar(x)[2] == pytest.approx(+10.0)
    x[2] = az + np.pi                                      # straight toward the sensor
    
    
    assert h_radar(x)[2] == pytest.approx(-10.0)
    x[2] = az + np.pi / 2                                  # perpendicular
    assert h_radar(x)[2] == pytest.approx(0.0, abs=1e-9)


def test_G_Q_shapes():
    for m in ('cv', 'ctrv', 'ctra'):
        assert G_filter(m).shape == (6, 2) and Q_filter(m).shape == (2, 2)
        
        
        
        def test_nees_average_is_n_x():
    rng = np.random.default_rng(3)
    P = np.diag([1.0, 2.0, 0.1, 4.0, 1.0, 0.2])
    
    
    errs = rng.multivariate_normal(np.zeros(6), P, size=4000)
    assert np.mean([nees(e, P) for e in errs]) == pytest.approx(6.0, rel=0.05)


def test_nees_wraps_heading():
   
    P = np.eye(6)
    e = np.zeros(6); e[I['psi']] = 2 * np.pi
    assert nees(e, P) == pytest.approx(0.0, abs=1e-12)
def test_nis_and_bounds():
    assert nis(np.array([1.0, 1.0]), np.eye(2)) == pytest.approx(2.0)
    lo, hi = chi2_bounds(6, N=100)
    assert lo < 6 < hi