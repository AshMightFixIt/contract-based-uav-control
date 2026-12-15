"""W4-06b (review R-06 SF-2): on the ground (IDLE, LANDED) nothing acts on a runaway estimate.

At 17c8294, after an open-loop landing with the GPS still lost, the estimator kept the velocity its
dead reckoning had at touchdown (-7.55 m/s up, or +11.9 m/s down) and the estimate ran away (-256 m
after 32 s, OBSERVED by the review). The safety filter still ran in LANDED: its ceiling rule then
sent min_thrust 0.12 instead of 0 on 1400 of 1593 LANDED steps, and an estimated 15 m/s descent in
IDLE or LANDED turned the thrust 0 into the hover thrust.

Now: the filter passes the command unchanged in IDLE and LANDED (CBFSafetyFilter.PASS_PHASES), and,
a declared exception in estimation/ekf.py, the estimator fuses zero velocity while set_landed(True)
on each component without a GPS velocity (LANDED_VELOCITY_SIGMA), as PX4's EKF2 does at rest.
"""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("core_package")


def runaway(z, vz):
    return {'position': np.array([0.0, 0.0, z]), 'velocity': np.array([0.0, 0.0, vz]),
            'attitude': np.zeros(3), 'rates': np.zeros(3)}


@pytest.mark.parametrize('phase', ['idle', 'landed'])
@pytest.mark.parametrize('z, vz', [(-49.5, -7.55), (-256.0, -7.55), (600.0, 11.9), (-1.0, 15.0), (0.0, -20.0)])
def test_the_filter_passes_thrust_0_unchanged_on_the_ground_whatever_the_estimate(phase, z, vz):
    """A runaway estimate (near or beyond the ceiling, under the ground, at 15-20 m/s, beyond the speed
    limit) in IDLE or LANDED: the command (thrust 0, level) comes back unchanged, no rule acts."""
    from contract_uav_core.safety.cbf import CBFSafetyFilter
    cbf = CBFSafetyFilter(airframe=type('X500', (), {'hover_thrust': 0.6, 'min_thrust': 0.12, 'max_thrust': 1.0}))
    cbf.set_flight_phase(phase)
    command = {'thrust': 0.0, 'torques': np.zeros(3), 'desired_attitude': np.array([0.0, 0.0, 0.3]),
               'desired_rates': np.zeros(3)}
    control, intervened = cbf.filter_control(runaway(z, vz), command, 1.0)
    assert not intervened and cbf.last_rules == ()
    assert control['thrust'] == 0.0 and np.array_equal(control['desired_attitude'], command['desired_attitude'])
    cbf.set_flight_phase('hover')                                          # in the air the rules act
    assert cbf.filter_control(runaway(z, vz), command, 1.0)[1]


def ekf():
    from contract_uav_core.contracts.monitor import HierarchicalContractMonitor
    from contract_uav_core.estimation.ekf import ContractAwareEKF
    monitor = HierarchicalContractMonitor()
    monitor.define_contracts()
    return ContractAwareEKF(monitor)


IMU = {'imu_attitude': np.zeros(3), 'imu_rates': np.zeros(3)}


def sensors(gps):
    return {'gps': {'valid': gps, 'satellites': 12 if gps else 2, 'hdop': 0.8 if gps else 10.0},
            'imu': {'valid': True, 'calibrated': True, 'temperature': 25.0}}


def test_the_estimator_fuses_zero_velocity_while_landed_without_gps():
    """set_landed(True), no GPS, the velocity left at (1, -2, -7.55) m/s by a dead-reckoned landing:
    the first update brings it within 0.05 m/s of zero, and over 10 s on the ground the position
    moves less than 0.2 m (it ran 7.55 m/s away before)."""
    f = ekf()
    f.set_landed(True)
    f.x[3:6] = [1.0, -2.0, -7.55]
    for i in range(3, 6):
        f._cov[i - 3][2] = 25.0
    start = f.x[0:3].copy()
    f.predict(0.02)
    f.update(dict(IMU), sensors(False), 0.0)
    assert np.all(np.abs(f.x[3:6]) < 0.05)
    for k in range(500):
        f.predict(0.02)
        f.update(dict(IMU), sensors(False), 0.02 * (k + 1))
    assert np.linalg.norm(f.x[0:3] - start) < 0.2


def test_with_gps_velocity_or_in_the_air_the_velocity_is_not_zeroed():
    """Landed but with a GPS velocity (the lift-off, below 0.5 m): the GPS velocity is fused, not
    zero (the estimate follows the 1 m/s climb). In the air without GPS: the velocity is kept, as
    before (dead reckoning)."""
    f = ekf()
    f.set_landed(True)
    for k in range(100):
        f.predict(0.02)
        f.update(dict(IMU, gps_position=np.array([0.0, 0.0, -0.02 * k]), gps_velocity=np.array([0.0, 0.0, -1.0])),
                 sensors(True), 0.02 * k)
    assert f.x[5] == pytest.approx(-1.0, abs=0.1)
    g = ekf()
    g.set_landed(False)
    g.x[3:6] = [1.0, -2.0, -0.5]
    g.predict(0.02)
    g.update(dict(IMU), sensors(False), 0.0)
    assert np.allclose(g.x[3:6], [1.0, -2.0, -0.5])
