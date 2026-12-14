"""ContractAwareEKF(mode='passthrough'): PX4's own estimate as the state (W4-08 T7, decision D7).

In pass-through mode the GPS measurements are PX4's position and velocity
estimate (the node sends vehicle_local_position). They are taken as they are,
when flagged valid, with a covariance from eph / epv (evh / evv for the
velocity); the IMU is still fused. The default mode stays 'fusion'.
"""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("core_package")

DT = 0.02
IMU = {'calibrated': True, 'temperature': 25.0, 'valid': True}


def make_ekf(**kw):
    from contract_uav_core.contracts.monitor import HierarchicalContractMonitor
    from contract_uav_core.estimation.ekf import ContractAwareEKF
    monitor = HierarchicalContractMonitor()
    monitor.define_contracts()
    return ContractAwareEKF(monitor, **kw)


def px4(pos, vel, **gps):
    meas = {'gps_position': np.array(pos, dtype=float), 'gps_velocity': np.array(vel, dtype=float),
            'imu_attitude': np.array([0.01, -0.02, 2.0]), 'imu_rates': np.zeros(3)}
    sensors = {'gps': {'satellites': 12, 'hdop': 0.8, 'valid': True, **gps}, 'imu': dict(IMU)}
    return meas, sensors


def step(ekf, meas, sensors, t=1.0):
    ekf.predict(DT)
    return ekf.update(meas, sensors, t)


def test_default_mode_is_fusion():
    assert make_ekf().mode == 'fusion'
    with pytest.raises(ValueError, match="mode"):
        make_ekf(mode='px4')


def test_mode_is_keyword_only():
    from contract_uav_core.contracts.monitor import HierarchicalContractMonitor
    from contract_uav_core.estimation.ekf import ContractAwareEKF
    with pytest.raises(TypeError):
        ContractAwareEKF(HierarchicalContractMonitor(), 'passthrough')


def test_passthrough_returns_px4_estimate_with_its_covariance():
    ekf = make_ekf(mode='passthrough')
    pos, vel = [12.5, -3.25, -7.0], [0.75, -0.5, 0.125]
    meas, sensors = px4(pos, vel, eph=1.5, epv=2.5, evh=0.3, evv=0.2)
    state, _ = step(ekf, meas, sensors)
    assert np.array_equal(state[0:3], pos) and np.array_equal(state[3:6], vel)
    assert np.array_equal(ekf.get_state()['position'], pos)
    assert np.array_equal(ekf.get_state()['velocity'], vel)
    P = ekf.get_covariance()
    assert np.allclose(np.diag(P)[0:6], [1.5 ** 2 / 2, 1.5 ** 2 / 2, 2.5 ** 2, 0.3 ** 2 / 2, 0.3 ** 2 / 2, 0.2 ** 2])
    assert not P[0:6, 6:].any() and not P[6:, 0:6].any()
    off = P[0:6, 0:6] - np.diag(np.diag(P[0:6, 0:6]))
    assert not off.any()
    status = ekf.get_status()
    assert status['eph'] == pytest.approx(1.5) and status['epv'] == pytest.approx(2.5)
    assert status['position_trusted']


def test_passthrough_still_fuses_the_imu():
    ekf = make_ekf(mode='passthrough')
    meas, sensors = px4([1.0, 2.0, -3.0], [0.0, 0.0, 0.0], eph=1.0, epv=1.0)
    for k in range(200):
        step(ekf, meas, sensors, k * DT)
    assert np.allclose(ekf.get_state()['attitude'], [0.01, -0.02, 2.0], atol=1e-3)
    assert set(ekf.last_fused) == {'gps_position', 'gps_velocity', 'imu_attitude', 'imu_rates'}


def test_missing_accuracies_fall_back_to_nominal_noise():
    ekf = make_ekf(mode='passthrough')
    meas, sensors = px4([1.0, 2.0, -3.0], [0.1, 0.2, 0.3], eph=float('nan'), evv=-1.0)
    step(ekf, meas, sensors)
    P = ekf.get_covariance()
    assert np.allclose(np.diag(P)[0:6], np.diag(ekf.R_nominal)[0:6])


def test_passthrough_does_not_use_an_invalid_estimate():
    """valid=False with zeros (A-F7): not used; the state is predicted on from the last estimate."""
    ekf = make_ekf(mode='passthrough')
    meas, sensors = px4([10.0, -4.0, -5.0], [1.0, 0.0, 0.0], eph=0.5, epv=0.5, evh=0.1, evv=0.1)
    step(ekf, meas, sensors)
    bad, bad_sensors = px4([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], eph=0.5, epv=0.5)
    bad_sensors['gps']['valid'] = False
    for k in range(50):
        step(ekf, bad, bad_sensors)
    assert np.allclose(ekf.get_state()['position'], [10.0 + 50 * DT, -4.0, -5.0])
    assert 'gps_position' not in ekf.last_fused
    assert ekf.get_covariance()[0, 0] > 0.5 ** 2 / 2


def test_passthrough_axis_flags():
    ekf = make_ekf(mode='passthrough')
    meas, sensors = px4([10.0, -4.0, -5.0], [0.0, 0.0, 0.0], eph=0.5, epv=0.5)
    step(ekf, meas, sensors)
    meas, sensors = px4([0.0, 0.0, -6.0], [0.0, 0.0, 0.0], eph=0.5, epv=0.5, xy_valid=False)
    step(ekf, meas, sensors)
    assert ekf.last_fused['gps_position'] == (2,)
    assert np.allclose(ekf.get_state()['position'], [10.0, -4.0, -6.0])


def test_passthrough_ignores_the_satellite_contract_but_reports_it():
    """PX4's estimate can be valid without a good GPS (e.g. vision); gps_ok is still reported."""
    ekf = make_ekf(mode='passthrough')
    meas, sensors = px4([3.0, 4.0, -5.0], [0.0, 0.0, 0.0], eph=0.8, epv=0.8)
    sensors['gps']['satellites'] = 3
    step(ekf, meas, sensors)
    assert np.array_equal(ekf.get_state()['position'], [3.0, 4.0, -5.0])
    assert ekf.check_sensor_contracts(1.0) == (False, True)


def test_passthrough_flags_a_poor_estimate_untrusted():
    ekf = make_ekf(mode='passthrough')
    meas, sensors = px4([3.0, 4.0, -5.0], [0.0, 0.0, 0.0], eph=6.0, epv=1.0)
    step(ekf, meas, sensors)
    assert ekf.position_trusted is False


def test_passthrough_glides_back_after_an_outage():
    ekf = make_ekf(mode='passthrough')
    meas, sensors = px4([0.0, 0.0, -5.0], [1.0, 0.0, 0.0], eph=0.5, epv=0.5, evh=0.1, evv=0.1)
    step(ekf, meas, sensors)
    lost = dict(sensors['gps'], valid=False)
    for k in range(200):                       # 4 s dead-reckoned at 1 m/s: x = 4 m (W4-08b: 5 m
                                               # now resets, RESET_OFFSET; this was 5 s)
        step(ekf, meas, {'gps': lost, 'imu': IMU})
    back, back_sensors = px4([0.0, 0.0, -5.0], [0.0, 0.0, 0.0], eph=0.5, epv=0.5, evh=0.1, evv=0.1)
    before = ekf.get_state()['position']
    step(ekf, back, back_sensors)
    assert np.array_equal(ekf.x[0:3], [0.0, 0.0, -5.0])          # the state is PX4's again ...
    moved = ekf.get_state()['position'] - before - np.array([1.0, 0.0, 0.0]) * DT
    assert np.linalg.norm(moved) == pytest.approx(ekf.MAX_RECOVERY_SPEED * DT)   # ... published: glides
    assert ekf.get_status()['gliding']


def test_passthrough_without_a_valid_key_uses_nothing():
    """S-4 (R-08 mutation M4): a GPS dict without 'valid' counts as invalid in pass-through."""
    ekf = make_ekf(mode='passthrough')
    meas, sensors = px4([10.0, -4.0, -5.0], [1.0, 0.0, 0.0], eph=0.5, epv=0.5)
    step(ekf, meas, sensors)
    later, later_sensors = px4([50.0, 50.0, -20.0], [0.0, 0.0, 0.0], eph=0.5, epv=0.5)
    del later_sensors['gps']['valid']
    step(ekf, later, later_sensors)
    assert 'gps_position' not in ekf.last_fused and 'gps_velocity' not in ekf.last_fused
    assert np.allclose(ekf.get_state()["position"], [10.0 + DT, -4.0, -5.0])   # predicted on at 1 m/s


def test_passthrough_a_measured_height_is_trusted_whatever_its_epv():
    """Round 3 (review R-08B R2-SF-2): the epv test (POSITION_UNTRUSTED_EPV, 3.5 m) is for the
    estimator's own dead-reckoned height. A height PX4 reports valid is trusted with any epv (at
    883c9cd, epv 4 m made a valid estimate untrusted on every step); eph > 5 m still flags it
    (test_passthrough_flags_a_poor_estimate_untrusted), as PX4's own position failsafe does."""
    for epv in (3.0, 3.6, 10.0):
        ekf = make_ekf(mode='passthrough')
        meas, sensors = px4([3.0, 4.0, -5.0], [0.0, 0.0, 0.0], eph=0.5, epv=epv)
        for k in range(5):
            step(ekf, meas, sensors, k * DT)
            assert ekf.position_trusted, (epv, k)
            assert ekf.get_status()['epv'] == pytest.approx(epv)


def test_passthrough_an_unmeasured_height_is_untrusted_beyond_the_epv_limit():
    """When PX4 flags its height invalid (z_valid False, the rest valid), the height is predicted on
    from PX4's last one, with the variance of PX4's last epv: the epv test applies again, at once from
    4 m, and from 3 m once the variance has grown past 3.5 m. (NB-1's case in fusion mode, the GPS lost
    at take-off: test_untrusted_flag_follows_epv_too and the G1.6 take-off tests.)"""
    for epv, trusted_at_first in ((4.0, False), (3.0, True)):
        ekf = make_ekf(mode='passthrough')
        meas, sensors = px4([3.0, 4.0, -5.0], [0.0, 0.0, 0.0], eph=0.5, epv=epv, evh=0.1, evv=0.1)
        step(ekf, meas, sensors)
        assert ekf.position_trusted
        sensors['gps']['z_valid'] = False
        step(ekf, meas, sensors)
        assert ekf.last_fused['gps_position'] == (0, 1)
        assert ekf.position_trusted is trusted_at_first, epv
        for k in range(600):                       # 12 s
            step(ekf, meas, sensors, 1.0 + k * DT)
        assert not ekf.position_trusted and ekf.get_status()['eph'] < 1.0, epv


def test_passthrough_a_vertical_glide_beyond_the_epv_limit_is_untrusted():
    """With the height measured again, the estimator's own part still counts: the published height's
    glide offset from the estimate. PX4's height is invalid for 2 s while the estimate dead-reckons a
    2 m/s descent that did not happen; back, 4 m off, the published height glides at 2 m/s and the
    position is untrusted while the vertical offset exceeds POSITION_UNTRUSTED_EPV (3.5 m: 0.25 s),
    as eph counts a horizontal glide."""
    ekf = make_ekf(mode='passthrough')
    meas, sensors = px4([3.0, 4.0, -5.0], [0.0, 0.0, 2.0], eph=0.5, epv=0.5, evh=0.1, evv=0.1)
    step(ekf, meas, sensors)
    sensors['gps'].update(z_valid=False, v_z_valid=False)
    for k in range(100):                             # 2 s: the estimate descends 4 m
        step(ekf, meas, sensors, 1.0 + k * DT)
    assert ekf.x[2] == pytest.approx(-1.0, abs=0.05) and ekf.get_status()['epv'] < 3.5
    meas, sensors = px4([3.0, 4.0, -5.0], [0.0, 0.0, 0.0], eph=0.5, epv=0.5, evh=0.1, evv=0.1)
    offsets, trusted = [], []
    for k in range(150):
        step(ekf, meas, sensors, 3.0 + k * DT)
        offsets.append(abs(ekf.get_status()['glide_offset'][2]))
        trusted.append(ekf.position_trusted)
        assert ekf.last_fused['gps_position'] == (0, 1, 2)
    offsets, trusted = np.array(offsets), np.array(trusted)
    assert offsets[0] > 3.9 and not trusted[0]
    assert np.array_equal(trusted, offsets <= ekf.POSITION_UNTRUSTED_EPV)
    assert trusted[-1] and ekf.get_status()['z_reset_counter'] == 0
