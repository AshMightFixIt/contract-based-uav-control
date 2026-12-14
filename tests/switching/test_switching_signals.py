"""T3 (W4-06, K13): switching signals that mean something.

Before W4-06 (OBSERVED at 5482283, benchmark_controllers' Adaptive run): the policy was given a
fixed thrust of 0.5 as control_effort, above the PID's bound of 0.375 at 0.5 m/s of wind, so the
"guarantee violation" fired whenever the error trend was up; the trend was differentiated from a
zero start (24.4 m/s on the first step: PID -> MPC at t = 0) and jumped at waypoint changes
(33.3 m/s: MPC -> H-inf at 42.88 s); the disturbance was the tier's own torques (0 in the policy).
After: the effort is the tier's thrust demand normalised by its thrust model and low-passed, the
trend is low-passed and restarts at each change of target, the disturbance is not estimated (0),
and the controller monitor gets the estimator's error and the MPC's solve time. In that benchmark
run the switches are now PID -> MPC at 25.00 s (the wind, 4.92 m/s, above the PID's 3 m/s) and
MPC -> H-inf at 45.00 s (the planner, at 9.85 m/s).
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("core_package")

DT = 0.02
STATE = {'position': np.array([0.0, 0.0, -5.0]), 'velocity': np.zeros(3),
         'attitude': np.zeros(3), 'rates': np.zeros(3)}
SETPOINT = {'position': np.array([0.0, 0.0, -5.0]), 'velocity': np.zeros(3), 'yaw': 0.0}
GOOD = {'gps_satellites': 12.0, 'gps_hdop': 0.8, 'imu_temperature': 25.0, 'imu_calibrated': 1.0,
        'battery_voltage': 15.6, 'motor_temperature': 30.0, 'wind_speed': 0.5, 'disturbance': 0.2}


def test_normalised_effort():
    from contract_uav_core.conditions import normalised_effort
    assert normalised_effort(0.6, 0.6, 0.12, 1.0) == 0.0
    assert normalised_effort(0.8, 0.6, 0.12, 1.0) == pytest.approx(0.5)
    assert normalised_effort(1.0, 0.6, 0.12, 1.0) == pytest.approx(1.0)
    assert normalised_effort(0.36, 0.6, 0.12, 1.0) == pytest.approx(0.5)
    assert normalised_effort(0.36, 0.22, 0.025, 0.5) == pytest.approx(0.5)      # DEXI
    assert normalised_effort(0.5, 0.5, 0.0, 1.0) == 0.0                        # no airframe: hover 0.5


def test_conditions_normalise_with_the_active_tiers_model_and_have_no_disturbance():
    from contract_uav_core.core import AdaptiveDroneController
    ctrl = AdaptiveDroneController(dt=DT, airframe='x500_sitl')
    torques = np.array([2.0, -1.5, 0.7])
    conditions = ctrl.estimate_system_conditions(STATE, SETPOINT, {'thrust': 0.8, 'torques': torques})
    assert conditions['control_effort'] == pytest.approx(0.5) and conditions['disturbance'] == 0.0
    legacy = AdaptiveDroneController(dt=DT)
    assert legacy.estimate_system_conditions(STATE, SETPOINT, {'thrust': 0.5})['control_effort'] == 0.0


def test_the_trend_starts_at_zero_is_filtered_and_restarts_at_a_target_change():
    from contract_uav_core.core import AdaptiveDroneController
    ctrl = AdaptiveDroneController(dt=DT)
    ctrl.supervisor.set_waypoints([np.array([10.0, 0.0, -5.0]), np.array([10.0, 10.0, -5.0])])
    assert ctrl._error_trend(5.0) == 0.0                               # first error: no trend
    assert ctrl._error_trend(5.1) == pytest.approx(0.1)                # 5 m/s raw, filtered dt / 1 s
    assert ctrl._error_trend(5.2) == pytest.approx(0.1 + 0.02 * (5.0 - 0.1))
    ctrl.supervisor.current_waypoint_idx = 1                            # new target: the measure jumps
    assert ctrl._error_trend(9.0) == 0.0
    ctrl.supervisor.mode = ctrl.supervisor.mode.__class__.HOVER         # mode change alike
    assert ctrl._error_trend(1.0) == 0.0


def policy_core(active='PID'):
    from contract_uav_core.core import AdaptiveDroneController
    ctrl = AdaptiveDroneController(dt=DT, airframe='x500_sitl', use_horizon_planner=False)
    if active != 'PID':
        ctrl.controller_switcher.switch_to(active, 0.0)
    return ctrl


def conditions(effort, wind=0.5):
    return {'position_error': 0.1, 'velocity_error': 0.1, 'wind_speed': wind, 'disturbance': 0.0,
            'control_effort': effort}


def test_a_sustained_effort_above_the_contract_escalates_and_a_spike_or_hover_does_not():
    """B: the PID's control_effort_max is 0.3 + 0.15 x wind = 0.375 at 0.5 m/s. A sustained demand of
    half the authority escalates to the MPC after the low-pass has risen past the bound; one step at
    full authority does not; hovering (effort 0, below the contract's 0.1 floor) does not."""
    ctrl = policy_core()
    assert ctrl._recommend_controller(conditions(1.0), True, True, False, None) == 'PID'      # a spike
    for _ in range(5):
        assert ctrl._recommend_controller(conditions(0.0), True, True, False, None) == 'PID'  # hover
    ctrl = policy_core()
    picks = [ctrl._recommend_controller(conditions(0.5), True, True, False, None) for _ in range(150)]
    first = picks.index('MPC')
    assert 'PID' == picks[0] and 50 < first < 150                       # after ~1.4 s of 0.5
    assert all(p == 'MPC' for p in picks[first:])


def test_the_controller_monitor_gets_the_policys_values():
    """The controller contract is monitored with the estimator's error sqrt(trace P) as
    position_error (it was the distance to the target), the MPC's solve time, and the normalised
    effort of the tier's demand (before the safety filter)."""
    from contract_uav_core.core import AdaptiveDroneController
    ctrl = AdaptiveDroneController(dt=DT, airframe='x500_sitl', use_horizon_planner=False)
    target = np.array([30.0, 0.0, -5.0])
    assert ctrl.pre_flight_check(GOOD, {'target_position': target, 'waypoints': [target]})[0]
    ctrl.start_mission()
    seen = []
    original = ctrl.contract_monitor.monitor_runtime
    def recording(*args, **kwargs):
        name = kwargs.get('component', args[0] if args else None)
        values = kwargs.get('values', args[1] if len(args) > 1 else None)
        seen.append((name, dict(values)))
        return original(*args, **kwargs)
    ctrl.contract_monitor.monitor_runtime = recording
    raw = {'gps': {'position': np.array([0.0, 0.0, -5.0]), 'velocity': np.zeros(3), 'valid': True,
                   'satellites': 12, 'hdop': 0.8},
           'imu': {'attitude': np.zeros(3), 'rates': np.zeros(3), 'valid': True, 'calibrated': True,
                   'temperature': 25.0}}
    logging.disable(logging.WARNING)
    try:
        for _ in range(3):
            control, _ = ctrl.control_step(raw)
    finally:
        logging.disable(logging.NOTSET)
    name, values = [v for v in seen if v[0].startswith('controller_')][-1]
    assert name == 'controller_PID'
    assert values['position_error'] == pytest.approx(float(np.sqrt(np.trace(ctrl.ekf.get_covariance()[0:3, 0:3]))))
    assert values['position_error'] < 2.0                                 # not the 30 m to the target
    assert values['computation_time'] == ctrl.controller_switcher.controllers['MPC'].last_solve_time
    assert 0.0 <= values['control_effort'] <= 1.0 and values['disturbance'] == 0.0


def test_closed_loop_no_switch_at_the_start_and_the_wind_drives_the_first():
    """x500 core and plant, a 60 m leg in calm air: no switch in the first 6 s (at base the first step
    switched PID -> MPC on the trend artefact); a wind reading of 4 m/s from 6 s (above the PID's
    3 m/s) makes the first switch, PID -> MPC, on that step."""
    from contract_uav_core.config.airframe import load_airframe
    from contract_uav_core.core import AdaptiveDroneController
    from contract_uav_core.interfaces import AttitudeThrustCommand
    from contract_uav_core.sim.quadrotor import QuadrotorParams, QuadrotorPlant
    logging.disable(logging.WARNING)
    try:
        ctrl = AdaptiveDroneController(dt=DT, airframe='x500_sitl')
        target = np.array([60.0, 0.0, -5.0])
        assert ctrl.pre_flight_check(GOOD, {'target_position': target, 'waypoints': [target]})[0]
        ctrl.start_mission()
        plant = QuadrotorPlant(QuadrotorParams.from_airframe(load_airframe('x500_sitl')), position=(0, 0, -5))
        rng = np.random.default_rng(9)
        s = plant.state
        for k in range(int(round(8.0 / DT))):
            t = k * DT
            raw = {'gps': {'position': s.position + rng.normal(0, 0.01, 3),
                           'velocity': s.velocity + rng.normal(0, 0.01, 3), 'valid': True,
                           'satellites': 12, 'hdop': 0.8},
                   'imu': {'attitude': s.attitude + rng.normal(0, 0.001, 3),
                           'rates': s.rates + rng.normal(0, 0.001, 3), 'valid': True,
                           'calibrated': True, 'temperature': 25.0},
                   'battery': {'voltage': 15.6}, 'motors': {'temperature': 30.0},
                   'wind': {'speed': 4.0 if t >= 6.0 - 1e-9 else 0.5, 'direction': 0.0}}
            control, _ = ctrl.control_step(raw)
            s = plant.step(AttitudeThrustCommand.from_legacy(control), DT, wind=np.array([0.5, 0.0, 0.0]))
    finally:
        logging.disable(logging.NOTSET)
    history = list(ctrl.controller_switcher.switch_history)
    assert history and history[0].time == pytest.approx(6.0)
    assert (history[0].from_controller, history[0].to_controller) == ('PID', 'MPC')
