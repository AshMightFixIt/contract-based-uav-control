"""T7 (W4-06): the estimator mode, and an untrusted position treated like a GPS loss.

AdaptiveDroneController(estimator_mode=...) passes mode= to ContractAwareEKF ('fusion' by default,
'passthrough' for PX4's own estimate). When the estimator says the position is untrusted
(position_trusted: eph > 5 m, or epv > 3.5 m while no height is measured) the supervisor and the
switching policy act as on a GPS loss: HOVER with H-inf at EMERGENCY priority, resumption after
2 s of a trusted position (T2), and the T2 time limit. With GPS, position_trusted never dropped in
either benchmark mission (largest eph 4.42 m, sensor mission) or in G1.3 (OBSERVED).
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("core_package")

DT = 0.02
CALM = {'wind_speed': 0.5, 'disturbance': 0.0}
WPS = [np.array([10.0, 0.0, -5.0]), np.array([10.0, 10.0, -5.0])]
GOOD = {'gps_satellites': 12.0, 'gps_hdop': 0.8, 'imu_temperature': 25.0, 'imu_calibrated': 1.0,
        'battery_voltage': 15.6, 'motor_temperature': 30.0, 'wind_speed': 0.5, 'disturbance': 0.2}


def at(position):
    return {'position': np.array(position, dtype=float), 'velocity': np.zeros(3),
            'attitude': np.zeros(3), 'rates': np.zeros(3)}


def test_an_untrusted_position_hovers_with_hinf_at_emergency_priority_and_resumes():
    from contract_uav_core.control.supervisor import FlightModeSupervisor
    from contract_uav_core.interfaces import SwitchPriority
    supervisor = FlightModeSupervisor(0.02)
    supervisor.set_waypoints(WPS)
    supervisor.update(at([2.0, 0.0, -5.0]), CALM, 'PID', True, 3.0, estimator_status={'position_trusted': True})
    _, controller = supervisor.update(at([2.0, 0.0, -5.0]), CALM, 'PID', True, 3.02,
                                      estimator_status={'position_trusted': False})
    status = supervisor.get_status()
    assert status['mode'] == 'hover' and status['hover_reason'] == 'position_untrusted'
    assert controller == 'Hinf' and supervisor.selection_priority is SwitchPriority.EMERGENCY
    t = 3.04
    for _ in range(100):
        _, controller = supervisor.update(at([2.0, 0.0, -5.0]), CALM, 'PID', True, t,
                                          estimator_status={'position_trusted': True})
        t += 0.02
    assert supervisor.get_mode().value == 'hover' and controller == 'PID'      # trusted: the recommendation
    supervisor.update(at([2.0, 0.0, -5.0]), CALM, 'PID', True, t, estimator_status={'position_trusted': True})
    assert supervisor.get_mode().value == 'track'


def test_the_estimator_mode_is_passed_through():
    from contract_uav_core.core import AdaptiveDroneController
    assert AdaptiveDroneController(dt=DT).ekf.mode == 'fusion'
    assert AdaptiveDroneController(dt=DT, estimator_mode='passthrough').ekf.mode == 'passthrough'
    with pytest.raises(ValueError):
        AdaptiveDroneController(dt=DT, estimator_mode='kalman')


def test_the_policy_counts_an_untrusted_position_as_no_gps():
    """Dual sensor failure (no GPS and no IMU) forces H-inf in the policy; an untrusted position with
    the GPS contract still met counts as no GPS there."""
    from contract_uav_core.core import AdaptiveDroneController
    ctrl = AdaptiveDroneController(dt=DT, use_horizon_planner=False)
    target = np.array([10.0, 0.0, -5.0])
    good = dict(GOOD, battery_voltage=12.4)
    assert ctrl.pre_flight_check(good, {'target_position': target, 'waypoints': [target]})[0]
    ctrl.start_mission()
    seen = []
    original = ctrl._recommend_controller
    ctrl._recommend_controller = lambda conditions, gps, imu, *a: (seen.append((gps, imu)), original(conditions, gps, imu, *a))[1]
    raw = {'gps': {'position': np.array([0.0, 0.0, -5.0]), 'velocity': np.zeros(3), 'valid': True,
                   'satellites': 12, 'hdop': 0.8},
           'imu': {'attitude': np.zeros(3), 'rates': np.zeros(3), 'valid': True, 'calibrated': True,
                   'temperature': 25.0}}
    logging.disable(logging.WARNING)
    try:
        ctrl.control_step(raw)
        ctrl.ekf.position_trusted = False                 # as after an update that dropped the flag
        ctrl.ekf.update = lambda *a, **kw: (ctrl.ekf.x, True)
        ctrl.control_step(raw)
    finally:
        logging.disable(logging.NOTSET)
    assert seen == [(True, True), (False, True)]
    assert original({'position_error': 0.1, 'velocity_error': 0.0, 'wind_speed': 0.5, 'disturbance': 0.0,
                     'control_effort': 0.0}, False, False, False, None) == 'Hinf'


def test_closed_loop_passthrough_with_a_poor_px4_eph_hovers_on_that_step_and_resumes():
    """T7 closed loop (x500, estimator_mode='passthrough', PX4's estimate valid throughout): in the
    middle of a 30 m leg PX4 reports eph 6 m for 3 s from t = 2.5 s, so the position is untrusted
    (eph > 5 m): HOVER and H-inf on that very step (EMERGENCY priority), back to TRACK 2 s after eph
    is good again, and the mission completes."""
    from contract_uav_core.config.airframe import load_airframe
    from contract_uav_core.core import AdaptiveDroneController
    from contract_uav_core.interfaces import AttitudeThrustCommand, SwitchPriority
    from contract_uav_core.sim.quadrotor import QuadrotorParams, QuadrotorPlant
    logging.disable(logging.WARNING)
    try:
        ctrl = AdaptiveDroneController(dt=DT, airframe='x500_sitl', use_horizon_planner=False,
                                       estimator_mode='passthrough')
        wps = [np.array([30.0, 0.0, -5.0]), np.array([30.0, 10.0, -5.0])]
        assert ctrl.pre_flight_check(GOOD, {'target_position': wps[0], 'waypoints': wps})[0]
        ctrl.start_mission()
        plant = QuadrotorPlant(QuadrotorParams.from_airframe(load_airframe('x500_sitl')), position=(0, 0, -5))
        rng = np.random.default_rng(2)
        s, rows = plant.state, []
        for k in range(int(round(40.0 / DT))):
            t = k * DT
            poor = 2.5 - 1e-9 <= t < 5.5 - 1e-9
            raw = {'gps': {'position': s.position + rng.normal(0, 0.01, 3),
                           'velocity': s.velocity + rng.normal(0, 0.01, 3),
                           'valid': True, 'satellites': 12, 'hdop': 0.8,
                           'eph': 6.0 if poor else 0.5, 'epv': 0.8, 'evh': 0.1, 'evv': 0.1},
                   'imu': {'attitude': s.attitude + rng.normal(0, 0.001, 3),
                           'rates': s.rates + rng.normal(0, 0.001, 3),
                           'valid': True, 'calibrated': True, 'temperature': 25.0},
                   'battery': {'voltage': 15.6}, 'motors': {'temperature': 30.0}}
            control, tel = ctrl.control_step(raw)
            rows.append((t, tel['flight_mode'], tel['active_controller'], ctrl.ekf.position_trusted))
            s = plant.step(AttitudeThrustCommand.from_legacy(control), DT)
    finally:
        logging.disable(logging.NOTSET)
    k = next(i for i, r in enumerate(rows) if not r[3])
    assert rows[k][0] == pytest.approx(2.5) and rows[k - 1][1] == 'track' and rows[k - 1][2] != 'Hinf'
    assert rows[k][1] == 'hover' and rows[k][2] == 'Hinf'
    hinf = [r for r in ctrl.controller_switcher.switch_history if r.to_controller == 'Hinf']
    assert hinf and hinf[0].time == pytest.approx(2.5) and hinf[0].priority is SwitchPriority.EMERGENCY
    k_track = next(i for i in range(k, len(rows)) if rows[i][1] == 'track')
    assert rows[k_track][0] == pytest.approx(7.5, abs=1.5 * DT)              # 2 s after eph is good
    assert ctrl.supervisor.get_status()['mission_complete']
