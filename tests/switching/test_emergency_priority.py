"""T4 (W4-06, P1.5, K14): safety switches are never blocked.

- The supervisor's forced H-infinity cases (EMERGENCY, LAND, HOVER without GPS) come with
  SwitchPriority.EMERGENCY (selection_priority); the recommendation with NORMAL.
- Its safety mode changes (EMERGENCY on wind, HOVER on a GPS loss in TRACK) happen on the step
  their condition appears, also within its 1 s mode cooldown (they used to wait for it).
- The core passes that priority to switch_to, and EMERGENCY for the planner's emergency, so the
  switch happens on that step whatever the switcher's 5 s cooldown.
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("core_package")

STATE = {'position': np.array([0.0, 0.0, -5.0]), 'velocity': np.zeros(3),
         'attitude': np.zeros(3), 'rates': np.zeros(3)}
CALM = {'wind_speed': 0.5, 'disturbance': 0.0}


def tracking_supervisor():
    from contract_uav_core.control.supervisor import FlightModeSupervisor
    supervisor = FlightModeSupervisor(0.02)
    supervisor.set_waypoints([np.array([10.0, 0.0, -5.0])])
    return supervisor


def test_recommendation_is_normal_and_overrides_are_emergency():
    from contract_uav_core.control.supervisor import FlightMode
    from contract_uav_core.interfaces import SwitchPriority
    supervisor = tracking_supervisor()
    assert supervisor.update(STATE, CALM, 'MPC', True, 2.0)[1] == 'MPC'
    assert supervisor.selection_priority is SwitchPriority.NORMAL
    for mode in (FlightMode.EMERGENCY, FlightMode.LAND):
        supervisor = tracking_supervisor()
        supervisor.mode = mode
        assert supervisor.update(STATE, {'wind_speed': 6.0, 'disturbance': 0.0}, 'PID', True, 2.0)[1] == 'Hinf'
        assert supervisor.selection_priority is SwitchPriority.EMERGENCY, mode


@pytest.mark.parametrize('t', [0.02, 0.5, 2.0])
def test_gps_loss_hovers_with_hinf_on_that_step_even_inside_the_mode_cooldown(t):
    """The mode cooldown (1 s from the last transition, initially from t = 0) used to delay it."""
    from contract_uav_core.interfaces import SwitchPriority
    supervisor = tracking_supervisor()
    assert supervisor.update(STATE, CALM, 'PID', False, t)[1] == 'Hinf'
    assert supervisor.get_mode().value == 'hover'
    assert supervisor.selection_priority is SwitchPriority.EMERGENCY


@pytest.mark.parametrize('t', [0.02, 0.5, 2.0])
def test_wind_above_the_threshold_is_emergency_on_that_step(t):
    from contract_uav_core.interfaces import SwitchPriority
    supervisor = tracking_supervisor()
    wind = supervisor.emergency_wind + 0.5
    assert supervisor.update(STATE, {'wind_speed': wind, 'disturbance': 0.0}, 'MPC', True, t)[1] == 'Hinf'
    assert supervisor.get_mode().value == 'emergency'
    assert supervisor.selection_priority is SwitchPriority.EMERGENCY


def test_recovery_from_emergency_still_waits_for_the_mode_cooldown():
    supervisor = tracking_supervisor()
    supervisor.update(STATE, {'wind_speed': 20.0, 'disturbance': 0.0}, 'Hinf', True, 3.0)
    supervisor.update(STATE, CALM, 'PID', True, 3.98)
    assert supervisor.get_mode().value == 'emergency'
    supervisor.update(STATE, CALM, 'PID', True, 4.0)
    assert supervisor.get_mode().value == 'hover'


GOOD = {'gps_satellites': 12.0, 'gps_hdop': 0.8, 'imu_temperature': 25.0, 'imu_calibrated': 1.0,
        'battery_voltage': 12.4, 'motor_temperature': 30.0, 'wind_speed': 0.5, 'disturbance': 0.2}


def raw(gps=True, wind=0.5):
    return {'gps': {'position': np.array([0.0, 0.0, -5.0]), 'velocity': np.zeros(3), 'valid': gps,
                    'satellites': 12 if gps else 2, 'hdop': 0.8 if gps else 10.0},
            'imu': {'attitude': np.zeros(3), 'rates': np.zeros(3), 'valid': True, 'calibrated': True,
                    'temperature': 25.0},
            'battery': {'voltage': 12.4}, 'motors': {'temperature': 30.0},
            'wind': {'speed': wind, 'direction': 0.0}}


def core(planner=False):
    from contract_uav_core.core import AdaptiveDroneController
    ctrl = AdaptiveDroneController(dt=0.02, use_horizon_planner=planner)
    target = np.array([10.0, 0.0, -5.0])
    assert ctrl.pre_flight_check(GOOD, {'target_position': target, 'waypoints': [target]})[0]
    ctrl.start_mission()
    return ctrl


def test_core_switches_to_hinf_on_the_gps_loss_step_inside_the_cooldown():
    from contract_uav_core.interfaces import SwitchPriority
    logging.disable(logging.WARNING)
    try:
        ctrl = core()
        for _ in range(100):                                   # 2 s
            ctrl.control_step(raw())
        ctrl.controller_switcher.switch_to('MPC', ctrl.time)    # a normal switch, then 1 s on
        t_switch = ctrl.time
        for _ in range(50):
            ctrl.control_step(raw())
        _, tel = ctrl.control_step(raw(gps=False))
    finally:
        logging.disable(logging.NOTSET)
    assert tel['active_controller'] == 'Hinf' and tel['flight_mode'] == 'hover'
    last = ctrl.controller_switcher.switch_history[-1]
    assert last.to_controller == 'Hinf' and last.priority is SwitchPriority.EMERGENCY
    assert last.time - t_switch == pytest.approx(1.0)


def test_core_uses_emergency_priority_for_the_planners_emergency():
    from contract_uav_core.interfaces import SwitchPriority
    logging.disable(logging.WARNING)
    try:
        ctrl = core(planner=True)
        for _ in range(10):
            ctrl.control_step(raw())
        ctrl.controller_switcher.switch_to('MPC', ctrl.time)
        ctrl.horizon_planner.update = lambda *a, **kw: ('hinf', True, {})   # the planner's emergency
        _, tel = ctrl.control_step(raw())
    finally:
        logging.disable(logging.NOTSET)
    assert tel['active_controller'] == 'Hinf'
    assert ctrl.controller_switcher.switch_history[-1].priority is SwitchPriority.EMERGENCY
