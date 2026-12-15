"""T2 (W4-06, K08): back to the mission after a GPS-loss hover; the HOVER time limit; resets.

- A HOVER after a GPS loss resumes what it interrupted (TRACK, or the take-off) on its own once the
  GPS has been good, with a trusted position, for RESUME_DWELL (2 s); resume_mission() at once.
  Before W4-06 nothing left HOVER: the sensor benchmark and demo wrote supervisor.mode = TRACK.
- A HOVER whose position is untrusted for UNTRUSTED_HOVER_LIMIT (20 s, counted from
  position_trusted dropping) lands. W4-06b (B-2): with a measured height (pass-through, PX4's z) the
  landing is closed loop and touches down on that height; without one (fusion without GPS) it lands
  open loop on the thrust measured before the loss, with a timed LANDED, and the closed-loop landing
  takes over when the height is measured again (tests/supervisor/test_landing_without_gps.py).
- A reset of the estimate: the setpoint keeps its intended point and returns at
  RESET_RETURN_SPEED_XY (1.5 m/s). G1.6's 6 m/s gust (12.99 m reset): the setpoint jumps with the
  reset, the vehicle is back within 0.5 m after 11.4 s at a peak 2.97 m/s; without the reaction the
  12.99 m error reached the controller at once: 15.0 s, peak 4.42 m/s; at 2 m/s the PID's overshoot
  (3.69 m/s) broke the tiers' 2 m/s velocity assumption and the H-inf took 15.5 s (OBSERVED).
"""
from __future__ import annotations

import importlib.util
import logging
import re
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("core_package")

DT = 0.02
ROOT = Path(__file__).resolve().parents[2]
CALM = {'wind_speed': 0.5, 'disturbance': 0.0}
WPS = [np.array([10.0, 0.0, -5.0]), np.array([10.0, 10.0, -5.0]), np.array([0.0, 10.0, -5.0])]
GOOD = {'gps_satellites': 12.0, 'gps_hdop': 0.8, 'imu_temperature': 25.0, 'imu_calibrated': 1.0,
        'battery_voltage': 15.6, 'motor_temperature': 30.0, 'wind_speed': 0.5, 'disturbance': 0.2}


def at(position, velocity=(0.0, 0.0, 0.0)):
    return {'position': np.array(position, dtype=float), 'velocity': np.array(velocity, dtype=float),
            'attitude': np.zeros(3), 'rates': np.zeros(3)}


def hovering_after_a_gps_loss():
    from contract_uav_core.control.supervisor import FlightModeSupervisor
    supervisor = FlightModeSupervisor(0.02)
    supervisor.set_waypoints(WPS)
    supervisor.update(at([2.0, 0.0, -5.0]), CALM, 'PID', True, 1.0)
    supervisor.update(at([2.0, 0.0, -5.0]), CALM, 'PID', False, 1.02)
    assert supervisor.get_status()['hover_reason'] == 'gps_loss'
    return supervisor


def tick(supervisor, t, gps=True, trusted=True, n=1):
    for _ in range(n):
        supervisor.update(at([2.0, 0.0, -5.0]), CALM, 'PID', gps, t,
                          estimator_status={'position_trusted': trusted, 'bias_learned': True})
        t += 0.02
    return t


def test_a_gps_loss_hover_resumes_after_the_dwell():
    supervisor = hovering_after_a_gps_loss()
    t = tick(supervisor, 1.04, gps=False, n=50)
    t = tick(supervisor, t, n=int(round(supervisor.RESUME_DWELL / DT)))   # 2 s minus one step
    assert supervisor.get_mode().value == 'hover'
    tick(supervisor, t)
    assert supervisor.get_mode().value == 'track' and supervisor.get_status()['waypoint_idx'] == 0


@pytest.mark.parametrize('interruption', ['gps', 'untrusted'])
def test_the_dwell_restarts_when_the_gps_or_the_trust_drops(interruption):
    supervisor = hovering_after_a_gps_loss()
    t = tick(supervisor, 1.04, n=80)                                       # 1.6 s good
    t = tick(supervisor, t, gps=interruption != 'gps', trusted=interruption != 'untrusted')
    t = tick(supervisor, t, n=100)                                         # 1.98 s since good again
    assert supervisor.get_mode().value == 'hover'
    tick(supervisor, t)
    assert supervisor.get_mode().value == 'track'


def test_no_automatic_resumption_when_switched_off_and_resume_mission_at_once():
    supervisor = hovering_after_a_gps_loss()
    supervisor.auto_resume = False
    t = tick(supervisor, 1.04, n=300)
    assert supervisor.get_mode().value == 'hover'
    assert supervisor.resume_mission(t) and supervisor.get_mode().value == 'track'
    assert not supervisor.resume_mission(t)                                # not in HOVER


def test_resume_mission_needs_something_to_resume():
    from contract_uav_core.control.supervisor import FlightModeSupervisor
    supervisor = FlightModeSupervisor(0.02)
    supervisor.command_hover(np.array([0.0, 0.0, -5.0]))
    assert not supervisor.resume_mission()                                 # no mission loaded
    supervisor.set_waypoints(WPS[:1])
    supervisor.command_hover(np.array([0.0, 0.0, -5.0]))
    assert supervisor.resume_mission() and supervisor.get_mode().value == 'track'
    supervisor.mission_complete = True
    supervisor.command_hover(np.array([0.0, 0.0, -5.0]))
    assert not supervisor.resume_mission()                                 # complete


def test_a_commanded_hover_is_not_resumed_on_its_own():
    from contract_uav_core.control.supervisor import FlightModeSupervisor
    supervisor = FlightModeSupervisor(0.02)
    supervisor.set_waypoints(WPS)
    supervisor.command_hover(np.array([0.0, 0.0, -5.0]))
    tick(supervisor, 1.0, n=300)
    assert supervisor.get_mode().value == 'hover'


@pytest.mark.parametrize('reason', ['gps_loss', 'commanded'])
def test_an_untrusted_hover_lands_after_the_limit(reason):
    """The limit, then (W4-06b, B-2) without a measured height the open-loop landing: its profile
    starts on the limit's step, the H-inf is forced, and LANDED comes when its time is up (here with
    no thrust measured, the profile is flown closed loop on the estimate; the closed-loop flights
    are in test_landing_without_gps.py). At 17c8294 this landing never ended without GPS."""
    supervisor = hovering_after_a_gps_loss()
    if reason == 'commanded':
        supervisor.command_hover(np.array([2.0, 0.0, -5.0]))
    assert supervisor.UNTRUSTED_HOVER_LIMIT == 20.0
    t = tick(supervisor, 2.0, gps=False, n=10)
    t = tick(supervisor, t, gps=False, trusted=False, n=1000)
    assert supervisor.get_mode().value == 'hover'                           # 19.98 s untrusted
    t = tick(supervisor, t, gps=False, trusted=False)
    assert supervisor.get_mode().value == 'land'
    profile = supervisor.blind_landing
    assert profile is not None and profile['start'] == pytest.approx(t - 0.02)
    landed_at = profile['start'] + profile['landed_after']
    while t < landed_at - 0.03:
        setpoint, controller = supervisor.update(at([2.0, 0.0, -5.0]), CALM, 'PID', False, t,
                                                 estimator_status={'position_trusted': False})
        t += 0.02
    assert supervisor.get_mode().value == 'land' and controller == 'Hinf'
    supervisor.update(at([2.0, 0.0, -5.0]), CALM, 'PID', False, t + 0.02, estimator_status={'position_trusted': False})
    assert supervisor.get_mode().value == 'landed' and supervisor.landed


def test_with_a_measured_height_the_limit_lands_closed_loop_on_it():
    """W4-06b (B-2 a): the position untrusted (pass-through, eph 6 m) but the height measured
    (height_trusted): the time limit's landing is closed loop, and touchdown follows the measured
    height, whatever position_trusted says (at 17c8294 it waited for position_trusted for ever)."""
    supervisor = hovering_after_a_gps_loss()
    status = {'position_trusted': False, 'height_trusted': True, 'bias_learned': True}
    t = 2.0
    for _ in range(1012):
        supervisor.update(at([2.0, 0.0, -5.0]), CALM, 'PID', True, t, estimator_status=status)
        t += 0.02
    assert supervisor.get_mode().value == 'land' and supervisor.blind_landing is None
    steps = 0
    while supervisor.get_mode().value == 'land' and steps < 1000:          # on the ground, still
        supervisor.update(at([2.0, 0.0, 0.0]), CALM, 'PID', True, t, estimator_status=status)
        t, steps = t + 0.02, steps + 1
    assert supervisor.get_mode().value == 'landed'
    # once the descending setpoint has reached the ground (5 m: 7 s at 0.5 m/s, 5 s at the crawl),
    # plus the detector's 1 s
    assert steps * 0.02 == pytest.approx(13.0, abs=0.5)


def test_the_closed_loop_landing_takes_over_when_the_height_is_measured_again():
    """W4-06b (B-2 c): a landing without a measured height is the open-loop one; on the first step the
    height is measured again (here 3 m up) the closed-loop landing takes over from where the vehicle
    is, at the scheduled speed, and its touchdown detector decides (not the open-loop timer)."""
    from contract_uav_core.control.supervisor import FlightModeSupervisor
    supervisor = FlightModeSupervisor(0.02)
    supervisor.command_land()
    t = 0.0
    for _ in range(100):                                                     # 2 s without a height
        supervisor.update(at([0.0, 0.0, -3.0]), CALM, 'PID', False, t, estimator_status={'position_trusted': False})
        t += 0.02
    assert supervisor.blind_landing is not None
    setpoint, _ = supervisor.update(at([0.0, 0.0, -3.0]), CALM, 'PID', True, t,
                                    estimator_status={'position_trusted': True})
    assert supervisor.blind_landing is None and 'thrust' not in setpoint
    assert setpoint['position'][2] == pytest.approx(-3.0 + supervisor.LAND_SPEED * 0.02)
    assert setpoint['velocity'][2] == supervisor.LAND_SPEED


def test_trust_regained_before_the_limit_restarts_its_clock():
    supervisor = hovering_after_a_gps_loss()
    supervisor.auto_resume = False
    t = tick(supervisor, 2.0, gps=False, trusted=False, n=900)
    t = tick(supervisor, t, gps=False, trusted=True)
    t = tick(supervisor, t, gps=False, trusted=False, n=900)
    assert supervisor.get_mode().value == 'hover'


def test_no_script_writes_the_supervisors_mode():
    """K08: the scripts wrote controller.supervisor.mode = FlightMode.TRACK to leave HOVER."""
    offenders = [str(path.relative_to(ROOT)) for folder in ('benchmarks', 'demos')
                 for path in sorted((ROOT / folder).glob('*.py'))
                 if re.search(r'supervisor\.mode\s*=[^=]', path.read_text(encoding='utf-8'))]
    assert offenders == []


class Flight:
    """The core (x500_sitl) on the x500 plant from 5 m up, in the air (the legacy start): a mission
    (WPS) or a commanded hover, the GPS off during gps_off [(start, end)], with or without a wind
    sensor. Per step: t, mode, true position and velocity, the estimator's position_trusted."""

    def __init__(self, seconds, gps_off=(), mission=True, wind_sensor=True):
        from contract_uav_core.config.airframe import load_airframe
        from contract_uav_core.core import AdaptiveDroneController
        from contract_uav_core.interfaces import AttitudeThrustCommand
        from contract_uav_core.sim.quadrotor import QuadrotorParams, QuadrotorPlant
        start = np.array([0.0, 0.0, -5.0])
        logging.disable(logging.WARNING)
        try:
            ctrl = AdaptiveDroneController(dt=DT, airframe='x500_sitl', use_horizon_planner=False)
            wps = WPS if mission else [start]
            assert ctrl.pre_flight_check(GOOD, {'target_position': wps[0], 'waypoints': wps})[0]
            ctrl.start_mission()
            if not mission:
                ctrl.command_hover(start)
            plant = QuadrotorPlant(QuadrotorParams.from_airframe(load_airframe('x500_sitl')), position=start)
            rng = np.random.default_rng(4)
            s, self.rows = plant.state, []
            for k in range(int(round(seconds / DT))):
                t = k * DT
                gps = not any(a - 1e-9 <= t < b - 1e-9 for a, b in gps_off)
                raw = {'gps': {'position': s.position + rng.normal(0, 0.01, 3),
                               'velocity': s.velocity + rng.normal(0, 0.01, 3),
                               'valid': gps, 'satellites': 12 if gps else 2, 'hdop': 0.8 if gps else 10.0},
                       'imu': {'attitude': s.attitude + rng.normal(0, 0.001, 3),
                               'rates': s.rates + rng.normal(0, 0.001, 3),
                               'valid': True, 'calibrated': True, 'temperature': 25.0},
                       'battery': {'voltage': 15.6}, 'motors': {'temperature': 30.0}}
                if wind_sensor:
                    raw['wind'] = {'speed': 0.0, 'direction': 0.0}
                control, tel = ctrl.control_step(raw)
                self.rows.append((t, tel['flight_mode'], s.position.copy(), s.velocity.copy(),
                                  ctrl.ekf.get_status()['position_trusted'], float(control['thrust']),
                                  ctrl.supervisor.get_status()))
                s = plant.step(AttitudeThrustCommand.from_legacy(control), DT)
        finally:
            logging.disable(logging.NOTSET)
        self.t = np.array([r[0] for r in self.rows])
        self.mode = [r[1] for r in self.rows]

    def first(self, mode, after=0.0):
        return next(i for i, (t, m) in enumerate(zip(self.t, self.mode)) if m == mode and t >= after - 1e-9)


def test_closed_loop_the_mission_resumes_and_completes_after_a_gps_loss():
    """T2 closed loop (x500): GPS lost 3-6 s on the first leg. HOVER from the loss step; TRACK again
    2 s after the position is good again; the mission completes with all three waypoints."""
    flight = Flight(40.0, gps_off=[(3.0, 6.0)])
    k = flight.first('hover')
    assert flight.t[k] == pytest.approx(3.0) and flight.rows[k][6]['hover_reason'] == 'gps_loss'
    good = next(i for i in range(k, len(flight.t)) if flight.t[i] >= 6.0 - 1e-9 and all(
        flight.rows[j][4] for j in range(i, i + 5)))
    k_track = flight.first('track', after=flight.t[k])
    assert flight.t[k_track] - flight.t[good] == pytest.approx(2.0, abs=DT * 1.5)
    final = flight.rows[-1][6]
    assert final['mission_complete'] and final['waypoints_reached'] == len(WPS)


def test_closed_loop_an_untrusted_hover_lands_and_touches_down_once_trusted():
    """T2/T7 closed loop (x500, no wind sensor, so position_trusted drops about 1.7 s after the loss):
    a commanded hover, GPS lost for 30 s from 6 s (the bias learned). LAND 20 s after the flag
    dropped; W4-06b (B-2): without a measured height, open loop on the thrust measured before the loss
    (no free fall: |vz| < 1.2 m/s; the ground at 1.05 m/s, OBSERVED); its timer (from the estimate's
    3 epv) is still running when the GPS returns at 36 s. The vehicle is on the ground then, so the
    open-loop thrust stays and the touchdown detector decides on the measured height once the
    published height has glided back to it: LANDED 2.08 s after the return, thrust 0, one contact.
    At 17c8294 the landing followed the dead-reckoned estimate down with no floor and touched down at
    0.4 m/s once the GPS was back."""
    flight = Flight(70.0, gps_off=[(6.0, 36.0)], mission=False, wind_sensor=False)
    dropped = next(i for i, r in enumerate(flight.rows) if not r[4])
    assert 1.0 < flight.t[dropped] - 6.0 < 2.5
    k_land = flight.first('land')
    assert flight.t[k_land] - flight.t[dropped] == pytest.approx(20.0, abs=DT * 1.5)
    assert all(m == 'land' for m in flight.mode[k_land:flight.first('landed')])
    z = np.array([r[2][2] for r in flight.rows])
    vz = np.array([r[3][2] for r in flight.rows])
    assert np.max(np.abs(vz)) < 1.2
    contacts = [i for i in range(1, len(z)) if z[i] >= -1e-9 and z[i - 1] < -1e-9]
    assert len(contacts) == 1 and vz[contacts[0] - 1] < 1.2
    assert 36.0 < flight.t[flight.first('landed')] < 38.5                   # on the detector, not the timer
    assert flight.mode[-1] == 'landed' and flight.rows[-1][5] == 0.0


def load_g16():
    spec = importlib.util.spec_from_file_location('_g16', ROOT / 'tests' / 'gate1' / 'test_g1_6_closed_loop_gps_outage.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_closed_loop_after_a_reset_the_vehicle_returns_to_the_intended_point_at_a_limited_speed():
    """T2 (W4-08b handoff), G1.6's 6 m/s gust in an 8 s hover outage: the estimate is reset by
    12.99 m at the return. The setpoint jumps with the reset (no step for the controller) and moves
    back to the intended hover point at no more than 1.5 m/s; the vehicle follows at a peak 2.97 m/s
    (bound 3.5; it was 4.42 without the reaction), is within 0.5 m of it after 11.4 s (bound 13 s;
    15.0 s without) and ends on it."""
    run = load_g16().Run(8.0, gust=(6.0, 0.0, 0.0))
    b = run.back
    delta = run.status[b]['delta_xy']
    assert np.linalg.norm(delta) > 10.0
    jump = run.setpoint[b, 0:2] - run.setpoint[b - 1, 0:2]
    assert np.linalg.norm(jump - delta) < 0.1
    speeds = np.linalg.norm(np.diff(run.setpoint[b:, 0:2], axis=0), axis=1) / DT
    assert speeds.max() <= 1.5 + 1e-6
    assert np.max(np.linalg.norm(run.true_vel[b:, 0:2], axis=1)) < 3.5
    away = np.linalg.norm(run.true_pos[b:, 0:2] - run.setpoint[b - 1, 0:2], axis=1) > 0.5
    assert (np.flatnonzero(away)[-1] + 1) * DT < 13.0
    assert np.linalg.norm(run.true_pos[-1, 0:2] - run.setpoint[b - 1, 0:2]) < 0.5
