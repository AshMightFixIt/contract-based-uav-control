"""W4-06 (T4 follow-up): an EMERGENCY switch does not hand over the outgoing tier's integral state.

A NORMAL switch keeps the bumpless transfer. An EMERGENCY one comes with a new setpoint (HOVER,
LAND, EMERGENCY), and the MPC's "integral state" is its last acceleration command, i.e. its push
toward the old setpoint: handed to the H-infinity integral after a GPS loss in a 4.8 m/s cruise
(G1.6, plant drag 0.3) it kept pushing 0.8 m/s^2 forward and the vehicle crept on at 0.65 m/s,
never stopping.

The core's horizon-planner target: the setpoint at most PLANNER_TARGET_RANGE (15 m) away, since
the planner reads a farther target as lost tracking and goes to emergency (G1.6's 80 m waypoint
turned the 10.4 m/s cruise into a 9.7 m/s H-infinity one once that emergency switched at once).
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("core_package")

STATE = {'position': np.array([0.0, 0.0, -5.0]), 'velocity': np.array([3.0, 0.0, 0.0]),
         'attitude': np.zeros(3), 'rates': np.zeros(3)}
FAR = {'position': np.array([80.0, 0.0, -5.0]), 'velocity': np.zeros(3), 'yaw': 0.0}


@pytest.mark.parametrize('priority, transferred', [('normal', True), ('emergency', False)])
def test_integral_transfer_only_on_normal_switches(priority, transferred):
    from contract_uav_core.control.switcher import ControllerSwitcher
    switcher = ControllerSwitcher(0.02)
    switcher.switch_to('MPC', 0.0)
    for _ in range(10):
        switcher.compute_control(STATE, FAR)
    push = switcher.controllers['MPC'].get_integral_state()
    assert push[0] > 1.0                                   # its push toward the far setpoint
    assert switcher.switch_to('Hinf', 10.0, priority=priority)
    held = switcher.controllers['Hinf'].get_integral_state()
    if transferred:
        assert held[0] == pytest.approx(min(push[0], 0.10 * 8.0))   # k_int * clip(push / k_int, 8)
    else:
        assert np.array_equal(held, np.zeros(3))


def test_the_planner_sees_the_setpoint_at_most_15_m_away():
    from contract_uav_core.core import AdaptiveDroneController
    ctrl = AdaptiveDroneController(dt=0.02)
    position = np.array([1.0, 2.0, -5.0])
    assert ctrl.PLANNER_TARGET_RANGE == 15.0
    near = np.array([11.0, 2.0, -5.0])
    assert np.array_equal(ctrl._planner_target(position, near), near)
    far = ctrl._planner_target(position, np.array([81.0, 2.0, -5.0]))
    assert np.allclose(far, [16.0, 2.0, -5.0])
    seen = []
    ctrl.horizon_planner.update = lambda t, state, env, target: (seen.append(target), ('pid', False, {}))[1]
    target = np.array([80.0, 0.0, -5.0])
    good = {'gps_satellites': 12.0, 'gps_hdop': 0.8, 'imu_temperature': 25.0, 'imu_calibrated': 1.0,
            'battery_voltage': 12.4, 'motor_temperature': 30.0, 'wind_speed': 0.5, 'disturbance': 0.2}
    assert ctrl.pre_flight_check(good, {'target_position': target, 'waypoints': [target]})[0]
    ctrl.start_mission()
    raw = {'gps': {'position': np.array([0.0, 0.0, -5.0]), 'velocity': np.zeros(3), 'valid': True,
                   'satellites': 12, 'hdop': 0.8},
           'imu': {'attitude': np.zeros(3), 'rates': np.zeros(3), 'valid': True, 'calibrated': True,
                   'temperature': 25.0}}
    logging.disable(logging.WARNING)
    try:
        for _ in range(20):
            ctrl.control_step(raw)
    finally:
        logging.disable(logging.NOTSET)
    estimate = ctrl.ekf.get_state()['position']
    assert np.linalg.norm(seen[-1] - estimate) == pytest.approx(15.0, abs=0.2)
