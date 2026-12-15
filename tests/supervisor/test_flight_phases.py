"""T1 (W4-06; K07, A-R3): the supervisor's flight phases and mission status.

K07 before W4-06: the scripts counted "complete" as flight_mode == 'hover' and waypoint_idx >=
N - 1, so a hover after a GPS loss on the way to the last waypoint counted, and the waypoint index
stops at N - 1 (the sensor benchmark "completed" 3/4 at 30.02 s, at its GPS loss).
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("core_package")

CALM = {'wind_speed': 0.5, 'disturbance': 0.0}
WPS = [np.array([5.0, 0.0, -5.0]), np.array([5.0, 5.0, -5.0])]


def at(position, velocity=(0.0, 0.0, 0.0)):
    return {'position': np.array(position, dtype=float), 'velocity': np.array(velocity, dtype=float),
            'attitude': np.zeros(3), 'rates': np.zeros(3)}


def sup(on_ground=False):
    from contract_uav_core.control.supervisor import FlightModeSupervisor
    return FlightModeSupervisor(0.02, on_ground=on_ground)


def fly_to(supervisor, position, t, steps=10, gps=True):
    for _ in range(steps):
        setpoint, controller = supervisor.update(at(position), CALM, 'PID', gps, t)
        t += 0.02
    return t


def test_mission_complete_only_when_the_last_waypoint_is_reached():
    supervisor = sup()
    supervisor.set_waypoints(WPS)
    status = supervisor.get_status()
    assert (status['mode'], status['waypoints_reached'], status['mission_complete']) == ('track', 0, False)
    t = fly_to(supervisor, WPS[0], 1.0)
    assert supervisor.get_status()['waypoints_reached'] == 1 and supervisor.get_status()['waypoint_idx'] == 1
    t = fly_to(supervisor, WPS[1], t)
    status = supervisor.get_status()
    assert status['waypoints_reached'] == 2 == status['waypoint_count'] and status['mission_complete']
    assert status['mode'] == 'hover' and status['hover_reason'] == 'mission_complete'


def test_a_gps_loss_hover_on_the_way_to_the_last_waypoint_is_not_complete():
    supervisor = sup()
    supervisor.set_waypoints(WPS)
    t = fly_to(supervisor, WPS[0], 1.0)
    t = fly_to(supervisor, [5.0, 2.0, -5.0], t, steps=1, gps=False)
    status = supervisor.get_status()
    assert status['mode'] == 'hover' and status['hover_reason'] == 'gps_loss'
    assert status['waypoint_idx'] == len(WPS) - 1                 # what the scripts counted as complete
    assert not status['mission_complete'] and status['waypoints_reached'] == 1


def test_the_legacy_start_in_the_air_is_kept():
    supervisor = sup()
    assert supervisor.get_mode().value == 'hover' and not supervisor.landed and not supervisor.ground_tracking
    assert not supervisor.command_takeoff()                       # not on the ground: ignored
    supervisor.set_waypoints(WPS)
    assert supervisor.get_mode().value == 'track'


def test_on_the_ground_a_mission_waits_for_the_takeoff():
    supervisor = sup(on_ground=True)
    assert supervisor.get_mode().value == 'idle' and supervisor.landed and supervisor.on_the_ground()
    supervisor.set_waypoints(WPS)
    assert supervisor.get_mode().value == 'idle'
    setpoint, _ = supervisor.update(at([1.0, 2.0, 0.0]), {'wind_speed': 20.0, 'disturbance': 9.0}, 'PID', False, 1.0)
    assert supervisor.get_mode().value == 'idle'                  # nothing changes by itself on the ground
    assert supervisor.command_takeoff(4.0) and supervisor.get_mode().value == 'takeoff'
    setpoint, _ = supervisor.update(at([1.0, 2.0, 0.0]), CALM, 'PID', True, 1.02)
    assert supervisor.ground_z == 0.0 and supervisor.takeoff_target_z == -4.0
    assert np.allclose(setpoint['position'], [1.0, 2.0, -0.02]) and setpoint['velocity'][2] == -1.0


def test_the_takeoff_ramp_and_its_end():
    supervisor = sup(on_ground=True)
    supervisor.set_waypoints(WPS)
    supervisor.command_takeoff(2.0)
    z, t, status = 0.0, 0.0, {'bias_learned': False}
    for k in range(300):
        setpoint, _ = supervisor.update(at([0.0, 0.0, z]), CALM, 'PID', True, t, estimator_status=status)
        if supervisor.get_mode().value != 'takeoff':
            break
        z, t = setpoint['position'][2], t + 0.02                  # a vehicle that follows exactly
        if k == 200:
            status = {'bias_learned': True}
    assert supervisor.get_mode().value == 'track' and k == 201      # held at 2 m until learned
    assert z == pytest.approx(-2.0) and not supervisor.landed


def test_the_landing_descends_past_the_old_floor_to_touchdown():
    supervisor = sup()
    supervisor.command_land()
    z, vz, t, history = -2.0, 0.0, 0.0, []
    for _ in range(1000):                       # a vehicle that follows the setpoint down to the ground
        on_ground = z >= 0.0
        setpoint, controller = supervisor.update(at([0.0, 0.0, min(z, 0.0)], [0.0, 0.0, 0.0 if on_ground else vz]),
                                                 CALM, 'PID', True, t)
        history.append((supervisor.get_mode().value, setpoint['position'][2], setpoint['velocity'][2], controller,
                        on_ground))
        if supervisor.get_mode().value == 'landed':
            break
        z, vz, t = setpoint['position'][2], setpoint['velocity'][2], t + 0.02
    modes = [h[0] for h in history]
    assert modes[-1] == 'landed' and supervisor.landed and supervisor.ground_tracking
    # past the ground, and on down at the crawl until touchdown (W4-06b: no stop 0.5 m under it)
    assert 0.0 < max(h[1] for h in history) <= supervisor.LAND_CRAWL_SPEED * (supervisor.LAND_DETECT_TIME + 0.1)
    assert {h[3] for h in history[:-1]} == {'Hinf'}
    for _, z_sp, v_sp, _, _ in history[:-1]:      # 0.5 m/s above 1.5 m, then the crawl to touchdown
        expected = supervisor.LAND_SPEED if -z_sp > supervisor.LAND_CRAWL_HEIGHT else supervisor.LAND_CRAWL_SPEED
        assert v_sp == expected
    # LANDED is LAND_DETECT_TIME after the estimate is on the ground and still
    t_ground = next(k for k, h in enumerate(history) if h[4]) * 0.02
    assert t - t_ground == pytest.approx(supervisor.LAND_DETECT_TIME, abs=0.03)


GOOD = {'gps_satellites': 12.0, 'gps_hdop': 0.8, 'imu_temperature': 25.0, 'imu_calibrated': 1.0,
        'battery_voltage': 12.4, 'motor_temperature': 30.0, 'wind_speed': 0.5, 'disturbance': 0.2}


def test_the_core_runs_no_tier_on_the_ground():
    from contract_uav_core.core import AdaptiveDroneController
    ctrl = AdaptiveDroneController(dt=0.02, on_ground=True)
    assert ctrl.pre_flight_check(GOOD, {'target_position': WPS[0], 'waypoints': WPS})[0]
    ctrl.start_mission()
    calls = []
    ctrl.controller_switcher.compute_control = lambda *a: calls.append(a)
    raw = {'gps': {'position': np.zeros(3), 'velocity': np.zeros(3), 'valid': True, 'satellites': 12, 'hdop': 0.8},
           'imu': {'attitude': np.array([0.0, 0.0, 0.7]), 'rates': np.zeros(3), 'valid': True,
                   'calibrated': True, 'temperature': 25.0}}
    logging.disable(logging.WARNING)
    try:
        for _ in range(20):
            control, tel = ctrl.control_step(raw)
    finally:
        logging.disable(logging.NOTSET)
    assert tel['flight_mode'] == 'idle' and not calls
    assert control['thrust'] == 0.0 and control['desired_attitude'][0:2].tolist() == [0.0, 0.0]
    assert control['desired_attitude'][2] == pytest.approx(0.7, abs=0.01)
    assert ctrl.ekf._landed is True and not ctrl.ekf.get_status()['command']
    assert not ctrl.controller_switcher.switch_history


@pytest.mark.parametrize('altitude', [1.0, 1.99])
def test_nit5_a_takeoff_below_the_safety_filters_floor_is_refused(altitude):
    """W4-06b (NIT-5): command_takeoff(1.0) ended in HOVER 1 m up, inside the filter's 2 m floor band,
    where the filter pushed up (0.60 -> 0.66). The core refuses an altitude below the floor
    (ValueError naming it) and changes nothing; 2 m and above are taken."""
    from contract_uav_core.core import AdaptiveDroneController
    ctrl = AdaptiveDroneController(dt=0.02, airframe='x500_sitl', on_ground=True)
    with pytest.raises(ValueError, match="below the safety filter's floor, 2 m"):
        ctrl.command_takeoff(altitude)
    assert ctrl.supervisor.get_mode().value == 'idle'
    assert ctrl.command_takeoff(2.0) and ctrl.supervisor.get_mode().value == 'takeoff'


def test_nit4_command_hover_on_the_ground_lifts_off_without_the_takeoff_phase(caplog):
    """W4-06b (NIT-4), documented: command_hover from IDLE goes straight to HOVER at the point (no
    ramp, no bias wait, a GPS loss handled as in HOVER), with a warning that command_takeoff is the
    take-off. In the air it logs nothing."""
    supervisor = sup(on_ground=True)
    with caplog.at_level(logging.WARNING, logger='contract_uav_core.control.supervisor'):
        supervisor.command_hover(np.array([0.0, 0.0, -5.0]))
    assert supervisor.get_mode().value == 'hover' and supervisor.hover_reason == 'commanded'
    assert any('without the take-off phase' in r.getMessage() for r in caplog.records)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='contract_uav_core.control.supervisor'):
        supervisor.command_hover(np.array([1.0, 0.0, -5.0]))
    assert not any('without the take-off phase' in r.getMessage() for r in caplog.records)
