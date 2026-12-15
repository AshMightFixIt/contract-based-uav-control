"""W4-06b (B-2, review R-06): landings that end without a trusted position.

At 17c8294 the T2 time limit landed on the dead-reckoned estimate and declared no touchdown until the
position was trusted again, so with a GPS that does not come back it never ended (OBSERVED by the
review): in fusion the vehicle hovered 0.02-0.49 m above the ground at its hover thrust until the run
ended, the estimate 17.9 m underground; in pass-through with PX4's height good (epv 0.8 m) and eph
6 m it stayed in LAND at min_thrust 0.12 for ever; and a GPS loss in TAKEOFF just after bias_learned
was a HOVER on dead reckoning that climbed 112 m in 34 s (plant 0.60, core 0.728).

Now (supervisor.py):
- touchdown needs a measured height (the core's height_trusted), not a trusted position: in
  pass-through PX4's z valid with epv <= 3.5 m, in fusion a GPS height fused;
- a GPS loss in TAKEOFF always lands open loop (the BLIND_* profile on the thrust measured in the
  last second with GPS), with or without bias_learned;
- any landing without a measured height (the time limit in fusion without GPS) lands open loop on
  the thrust measured over the last second with GPS, LANDED when the profile's time is up (from the
  estimated height plus 3 epv); with the height measured again the closed-loop landing and its
  touchdown detector take over.

Closed loop: the core (x500_sitl) on the x500 plant, the GPS lost for good (or until `back`).
"""
from __future__ import annotations

import contextlib
import io
import logging

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("core_package")

DT = 0.02
T_ARM = 2.0
GOOD = {'gps_satellites': 12.0, 'gps_hdop': 0.8, 'imu_temperature': 25.0, 'imu_calibrated': 1.0,
        'battery_voltage': 15.6, 'motor_temperature': 30.0, 'wind_speed': 0.5, 'disturbance': 0.2}
WAYPOINTS = [np.array([5.0, 0.0, -5.0]), np.array([5.0, 5.0, -5.0])]


class Flight:
    """takeoff: start on the ground, command_takeoff(5) at T_ARM and a two-waypoint mission; else a
    commanded hover at 5 m from the start in the air. loss: when the GPS is lost (absolute s), back:
    when it returns (None: never). passthrough: the estimator in pass-through, PX4's estimate valid
    with its height good (epv 0.8 m) and eph 6 m from `loss` on (the GPS itself never fails).
    Per step: t, mode, thrust sent, true position and velocity, plant on the ground, the profile of
    the open-loop landing (or None), the core's status."""

    def __init__(self, seconds, *, plant=0.6, core=None, takeoff=False, loss=20.0, back=None,
                 passthrough=False):
        from contract_uav_core.config.airframe import load_airframe
        from contract_uav_core.core import AdaptiveDroneController
        from contract_uav_core.interfaces import AttitudeThrustCommand
        from contract_uav_core.sim.quadrotor import QuadrotorParams, QuadrotorPlant
        logging.disable(logging.WARNING)
        try:
            with contextlib.redirect_stdout(io.StringIO()):      # the planner prints its emergencies
                ctrl = AdaptiveDroneController(dt=DT, airframe='x500_sitl', hover_thrust=core, on_ground=takeoff,
                                               estimator_mode='passthrough' if passthrough else 'fusion')
                wps = WAYPOINTS if takeoff else [np.array([0.0, 0.0, -5.0])]
                assert ctrl.pre_flight_check(GOOD, {'target_position': wps[0], 'waypoints': wps})[0]
                assert ctrl.start_mission()
                if takeoff:
                    ctrl.set_waypoint_mission(wps)
                else:
                    ctrl.command_hover(wps[0])
                plant_model = QuadrotorPlant(QuadrotorParams.from_airframe(
                    load_airframe('x500_sitl').with_overrides(hover_thrust=plant)),
                    position=(0.0, 0.0, 0.0 if takeoff else -5.0))
                rng = np.random.default_rng(11)
                s, self.rows = plant_model.state, []
                for k in range(int(round(seconds / DT))):
                    t = k * DT
                    if takeoff and k == int(round(T_ARM / DT)):
                        assert ctrl.command_takeoff(5.0)
                    lost = t >= loss - 1e-9 and (back is None or t < back - 1e-9)
                    gps = passthrough or not lost
                    raw = {'gps': {'position': s.position + rng.normal(0, 0.01, 3),
                                   'velocity': s.velocity + rng.normal(0, 0.01, 3),
                                   'valid': gps, 'satellites': 12 if gps else 2, 'hdop': 0.8 if gps else 10.0},
                           'imu': {'attitude': s.attitude + rng.normal(0, 0.001, 3),
                                   'rates': s.rates + rng.normal(0, 0.001, 3),
                                   'valid': True, 'calibrated': True, 'temperature': 25.0},
                           'battery': {'voltage': 15.6}, 'motors': {'temperature': 30.0},
                           'wind': {'speed': 0.5, 'direction': 0.0}}
                    if passthrough:
                        raw['gps'].update(eph=6.0 if lost else 0.5, epv=0.8, evh=0.1, evv=0.1)
                    control, tel = ctrl.control_step(raw)
                    blind = ctrl.supervisor.blind_landing
                    self.rows.append((t, tel['flight_mode'], float(control['thrust']), s.position.copy(),
                                      s.velocity.copy(), s.on_ground, None if blind is None else dict(blind),
                                      ctrl.get_status()))
                    s = plant_model.step(AttitudeThrustCommand.from_legacy(control), DT)
        finally:
            logging.disable(logging.NOTSET)
        self.ctrl = ctrl
        self.t = np.array([r[0] for r in self.rows])
        self.mode = [r[1] for r in self.rows]
        self.thrust = np.array([r[2] for r in self.rows])
        self.height = np.array([-r[3][2] for r in self.rows])
        self.vz = np.array([r[4][2] for r in self.rows])
        self.k_loss = int(np.searchsorted(self.t, loss - 1e-9))

    def first(self, mode, after=0.0):
        return next(i for i, (t, m) in enumerate(zip(self.t, self.mode)) if m == mode and t >= after - 1e-9)

    def contacts(self):
        """(index, speed) of each step that reaches the ground from the air."""
        return [(i, float(self.vz[i - 1])) for i in range(1, len(self.rows))
                if self.rows[i][5] and not self.rows[i - 1][5]]

    def assert_landed_for_good(self):
        """LANDED to the end, thrust 0 on every LANDED step, on the ground."""
        k = self.first('landed')
        assert all(m == 'landed' for m in self.mode[k:])
        assert np.all(self.thrust[k:] == 0.0) and all(r[5] for r in self.rows[k:])
        return k


def test_a_permanent_loss_in_a_steady_hover_lands_open_loop_and_ends():
    """B-2 (c, d), fusion: hovering at 5 m with the hover thrust learned (plant = core 0.60), the GPS
    lost for good at 20 s. The position is untrusted from 22.96 s; 20 s later the time limit lands,
    open loop: the hover thrust measured before the loss (0.598), the estimate's 5 m and its bound
    with 3 epv (epv 24.7 m after 25 s of dead reckoning). The vehicle (4.35 m up after drifting
    0.65 m during the hover) reaches the ground once at 1.09 m/s (bound 1.5) and is LANDED, thrust 0,
    2 s after the bound's predicted touchdown (37.5 s after the start, OBSERVED). At 17c8294 it hovered
    0.02-0.49 m above the ground at hover thrust until the end of the run."""
    flight = Flight(100.0)
    k_land = flight.first('land')
    profile = flight.rows[k_land][6]
    assert profile is not None and profile['hover'] == pytest.approx(0.6, abs=0.01)
    assert profile['height_bound'] > profile['h0'] + 30.0
    assert flight.t[k_land] == pytest.approx(45.42, abs=0.1)
    contacts = flight.contacts()
    assert len(contacts) == 1 and 0.0 < contacts[0][1] < 1.5
    k = flight.assert_landed_for_good()
    assert flight.t[k] - flight.t[k_land] == pytest.approx(profile['landed_after'], abs=DT)
    assert np.max(flight.height[flight.k_loss:]) <= flight.height[flight.k_loss] + 0.1


@pytest.mark.parametrize('plant, core, after, highest, contact', [
    (0.6, 0.728, 4.0, 0.77, 0.97), (0.728, 0.6, 4.6, 0.35, 0.79)])
def test_a_permanent_loss_during_the_takeoff_lands_open_loop_even_with_the_bias_learned(
        plant, core, after, highest, contact):
    """B-2 (b, d): the review's flyaways. The GPS lost for good `after` s after the take-off command,
    in TAKEOFF with bias_learned already True (17c8294: HOVER on dead reckoning, 112 m up at 40 s with
    plant 0.60 / core 0.728). Now the open-loop landing: at most `highest` m above the height at the
    loss (+1.2 m bound), one ground contact at `contact` m/s (bound 1.2), LANDED with thrust 0 within
    15 s of the loss (OBSERVED)."""
    flight = Flight(40.0, plant=plant, core=core, takeoff=True, loss=T_ARM + after)
    k = flight.k_loss
    assert flight.rows[k - 1][1] == 'takeoff' and flight.ctrl.ekf.BIAS_LEARNED_TIME
    assert flight.mode[k] == 'land' and flight.rows[k][6] is not None
    assert np.max(flight.height[k:]) - flight.height[k] == pytest.approx(highest, abs=0.3)
    assert np.max(flight.height[k:]) - flight.height[k] < 1.2
    contacts = flight.contacts()
    assert len(contacts) == 1 and contacts[0][1] == pytest.approx(contact, abs=0.2) and contacts[0][1] < 1.2
    landed = flight.assert_landed_for_good()
    assert flight.t[landed] - flight.t[k] < 15.0


@pytest.mark.parametrize('plant, core, climbed, contact', [(0.6, 0.728, 0.0, 0.88), (0.728, 0.6, 5.5, 1.08)])
def test_a_permanent_loss_after_the_takeoff_lands_after_the_limit(plant, core, climbed, contact):
    """B-2 (c, d): the GPS lost for good 12 s after the take-off command, the take-off over (TRACK),
    the hover thrust learned. HOVER on dead reckoning, then the time limit's open-loop landing. The
    dead-reckoned hover drifts (`climbed` m up with plant 0.728: its learned bias's residual), but the
    timed LANDED counts the estimate's 3 epv: one ground contact at `contact` m/s (bound 1.5), and
    LANDED with thrust 0 (OBSERVED)."""
    flight = Flight(90.0, plant=plant, core=core, takeoff=True, loss=T_ARM + 12.0)
    k = flight.k_loss
    assert flight.mode[k - 1] == 'track' and flight.mode[k] == 'hover'
    assert np.max(flight.height[k:]) - flight.height[k] == pytest.approx(climbed, abs=1.0)
    assert flight.rows[flight.first('land')][6] is not None                 # open loop
    contacts = [c for c in flight.contacts() if c[0] > k]
    assert len(contacts) == 1 and contacts[0][1] == pytest.approx(contact, abs=0.2) and contacts[0][1] < 1.5
    flight.assert_landed_for_good()


def test_passthrough_with_only_eph_bad_lands_on_the_measured_height():
    """B-2 (a, d): pass-through (the ROS node's mode), PX4's estimate valid with its height good
    (epv 0.8 m) and eph 6 m from 10 s on. HOVER (position untrusted), the time limit lands at 30 s,
    closed loop on the measured height (not open loop: the height is measured), touchdown at
    0.31 m/s, LANDED with thrust 0 1.0 s after the contact (OBSERVED). At 17c8294: LAND for ever at
    min_thrust 0.12, the setpoint 23 m under the ground, as touchdown waited for eph."""
    flight = Flight(60.0, loss=10.0, passthrough=True)
    k_land = flight.first('land')
    assert flight.t[k_land] == pytest.approx(30.0, abs=0.1)
    assert all(r[6] is None for r in flight.rows)                           # never open loop
    contacts = flight.contacts()
    assert len(contacts) == 1 and 0.0 < contacts[0][1] < 0.5
    k = flight.assert_landed_for_good()
    assert flight.t[k] - flight.t[contacts[0][0]] == pytest.approx(1.0, abs=0.2)


def test_the_gps_back_during_the_open_loop_landing_hands_over_to_the_closed_loop():
    """B-2 (c): the steady hover's loss at 20 s, the GPS back at 50 s, during the time limit's open-loop
    landing (from 45.42 s). Once the published height is back on the measurement (50.48 s, 0.4 m up)
    the open-loop profile ends and the closed-loop landing takes over from where the vehicle is: one
    contact at 0.18 m/s (54.92 s), LANDED 55.68 s by its touchdown detector, long before the
    open-loop timer (37.5 s), thrust 0 to the end (OBSERVED)."""
    flight = Flight(70.0, back=50.0)
    k_land = flight.first('land')
    assert flight.rows[k_land][6] is not None
    k_back = int(np.searchsorted(flight.t, 50.0 - 1e-9))
    handed = next(i for i in range(k_land, len(flight.rows)) if flight.rows[i][6] is None)
    assert flight.t[handed] - 50.0 < 0.5
    assert all(m == 'land' for m in flight.mode[k_land:flight.first('landed')])
    k = flight.assert_landed_for_good()
    assert flight.t[k] - flight.t[k_land] < 20.0
    contacts = flight.contacts()
    assert len(contacts) == 1 and contacts[0][1] < 1.5
    assert k_back <= handed


@pytest.mark.parametrize('mode, used, epv, glide, trusted', [
    ('fusion', (0, 1, 2), 0.3, 0.0, True), ('fusion', (0, 1), 0.3, 0.0, False),
    ('fusion', (), 0.3, 0.0, False), ('fusion', (0, 1, 2), 0.3, 0.31, False), ('fusion', (0, 1, 2), 9.0, 0.29, True),
    ('passthrough', (0, 1, 2), 0.8, 0.0, True), ('passthrough', (0, 1, 2), 3.6, 0.0, False),
    ('passthrough', (0, 1), 0.8, 0.0, False), ('passthrough', (0, 1, 2), 0.8, 2.0, False)])
def test_the_height_is_trusted_when_it_is_measured(mode, used, epv, glide, trusted):
    """B-2 (a): height_trusted, whatever eph: the GPS (in pass-through PX4's) z used in this update;
    in pass-through with PX4's epv <= 3.5 m; and the published height glided back to the measurement
    within 0.3 m (the filter's own epv does not count once the height is measured)."""
    from contract_uav_core.core import AdaptiveDroneController
    ctrl = AdaptiveDroneController(dt=DT, airframe='x500_sitl', estimator_mode=mode, use_horizon_planner=False)
    status = {'fused': {'gps_position': used}, 'reset': {}, 'epv': epv, 'glide_offset': np.array([0.0, 0.0, glide])}
    assert ctrl._height_trusted(status) is trusted


def test_the_open_loop_thrust_counts_the_tilt():
    """B-2: the thrust measured for the open-loop landing is its vertical component (thrust x
    cos(roll) cos(pitch): a 0.3 rad cruise tilt read as 4.6 % more hover thrust), and the landing's
    thrust is divided by the measured tilt's, so it gives the same vertical force tilted."""
    from contract_uav_core.control.supervisor import FlightModeSupervisor
    supervisor = FlightModeSupervisor(0.02)
    tilted = {'position': np.array([0.0, 0.0, -5.0]), 'velocity': np.zeros(3),
              'attitude': np.array([0.3, 0.0, 0.0]), 'rates': np.zeros(3)}
    t = 0.0
    for _ in range(60):
        supervisor.update(tilted, {'wind_speed': 0.5, 'disturbance': 0.0}, 'PID', True, t)
        supervisor.note_thrust(0.6 / np.cos(0.3), tilted['attitude'])
        t += 0.02
    supervisor.command_land()
    setpoint, _ = supervisor.update(tilted, {'wind_speed': 0.5, 'disturbance': 0.0}, 'PID', False, t)
    assert supervisor.blind_landing['hover'] == pytest.approx(0.6, abs=1e-6)
    level = dict(tilted, attitude=np.zeros(3))
    tilted_thrust = setpoint['thrust']
    setpoint, _ = supervisor.update(level, {'wind_speed': 0.5, 'disturbance': 0.0}, 'PID', False, t + 0.02)
    assert tilted_thrust * np.cos(0.3) == pytest.approx(setpoint['thrust'], rel=1e-3)


def test_sf1_the_safety_filter_leaves_the_open_loop_landing_alone():
    """W4-06b (review R-06 SF-1): plant 0.60, core 0.80 (a 33 % hover error), the GPS lost for good 2 s
    after the take-off command. The open-loop landing's estimate is dead reckoning (it reaches a
    14.9 m/s descent); at 17c8294 the filter's speed rule replaced the landing thrust with the core's
    hover, 0.80, 0.77 m up, the vehicle climbed, LANDED cut the thrust 2.35 m up and it hit the ground
    at 6.88 m/s. Now the core tells the filter 'land_blind' and no vertical rule acts: the thrust sent
    is the profile's on every open-loop step, one contact at 0.54 m/s (bound 1.0), LANDED on the
    ground (OBSERVED: contact 15.60 s, LANDED 15.70 s)."""
    flight = Flight(30.0, plant=0.6, core=0.8, takeoff=True, loss=T_ARM + 2.0)
    blind = [i for i, r in enumerate(flight.rows) if r[6] is not None]
    assert len(blind) > 500 and flight.rows[blind[0]][6]['hover'] == pytest.approx(0.6, abs=0.03)
    for i in blind:            # the profile's thrust, at most hover / cos(30 deg) x (1 + 0.1 / g)
        assert flight.thrust[i] <= flight.rows[i][6]['hover'] * 1.2         # never the core's 0.80 hover
    contacts = flight.contacts()
    assert len(contacts) == 1 and 0.0 < contacts[0][1] < 1.0
    k = flight.assert_landed_for_good()
    assert flight.height[k] == 0.0


def test_sf1_no_vertical_rule_in_land_blind_but_the_tilt_limit_stays():
    """W4-06b (SF-1), the filter alone: in 'land_blind' a runaway estimate (14.9 m/s down 0.8 m up,
    or near the ceiling) changes no thrust; in 'land' the same estimate does; the tilt limit acts in
    both."""
    from contract_uav_core.safety.cbf import CBFSafetyFilter
    cbf = CBFSafetyFilter(airframe=type('X500', (), {'hover_thrust': 0.6, 'min_thrust': 0.12, 'max_thrust': 1.0}))
    command = {'thrust': 0.55, 'torques': np.zeros(3), 'desired_attitude': np.array([0.0, 0.0, 0.0])}
    for z, vz in [(-0.8, 14.9), (-49.0, -3.0)]:
        state = {'position': np.array([0.0, 0.0, z]), 'velocity': np.array([0.0, 0.0, vz]),
                 'attitude': np.zeros(3), 'rates': np.zeros(3)}
        cbf.set_flight_phase('land_blind')
        control, _ = cbf.filter_control(state, command, 1.0)
        assert control['thrust'] == 0.55
        cbf.set_flight_phase('land')
        assert cbf.filter_control(state, command, 1.0)[0]['thrust'] != 0.55
    tilted = dict(command, desired_attitude=np.array([0.8, 0.0, 0.0]))
    cbf.set_flight_phase('land_blind')
    state = {'position': np.array([0.0, 0.0, -3.0]), 'velocity': np.zeros(3), 'attitude': np.zeros(3),
             'rates': np.zeros(3)}
    control, intervened = cbf.filter_control(state, tilted, 1.0)
    assert intervened and control['desired_attitude'][0] == pytest.approx(cbf.tilt_max)


def landing_supervisor(z=-0.2):
    """A supervisor in a closed-loop LAND whose vehicle is at z (the estimate), height measured."""
    from contract_uav_core.control.supervisor import FlightModeSupervisor
    supervisor = FlightModeSupervisor(0.02)
    supervisor.command_land()
    return supervisor


def land_step(supervisor, t, z, vz, measured=True):
    state = {'position': np.array([0.0, 0.0, z]), 'velocity': np.array([0.0, 0.0, vz]),
             'attitude': np.zeros(3), 'rates': np.zeros(3)}
    return supervisor.update(state, {'wind_speed': 0.5, 'disturbance': 0.0}, 'PID', measured, t,
                             estimator_status={'position_trusted': measured, 'height_trusted': measured})


def test_touchdown_needs_the_vehicle_pressed_down_and_not_sinking():
    """B-2: the touchdown detector (height <= 0.3 m, |vz| <= 0.2 m/s for 1 s) also needs the closed-loop
    setpoint at or under the ground, and the height not dropping more than 0.05 m during the dwell.
    Handed over 0.44 m up in a 1 m/s descent, the H-inf held the vehicle 0.22 m up with the setpoint
    still above the ground, then crept down at 0.05-0.13 m/s: LANDED cut the thrust 0.22 and 0.15 m up.
    Here: still at 0.2 m with the setpoint 1 m up for 3 s: no touchdown; then creeping at 0.1 m/s:
    none while it sinks; on the ground and still: LANDED after 1 s."""
    supervisor = landing_supervisor()
    t = 0.0
    land_step(supervisor, t, -1.0, 0.0)                            # the landing starts 1 m up
    for _ in range(150):                                           # 3 s: setpoint still above the ground
        t += 0.02
        land_step(supervisor, t, -0.2, 0.0)
        if supervisor.landing_setpoint_z >= supervisor.ground_z:
            break
        assert supervisor.get_mode().value == 'land'
    z = -0.2
    while z < 0.0:                                                 # creeping down at 0.1 m/s
        t += 0.02
        z = min(z + 0.1 * 0.02, 0.0)
        land_step(supervisor, t, z, 0.1)
    assert supervisor.get_mode().value == 'land'
    for k in range(60):
        t += 0.02
        land_step(supervisor, t, 0.0, 0.0)
        if supervisor.get_mode().value == 'landed':
            break
    assert supervisor.get_mode().value == 'landed' and k < 50          # the dwell may begin in the last 5 cm


def test_at_the_ground_the_measured_height_does_not_hand_over_to_a_tier():
    """B-2 (c): the height measured again during the open-loop landing with the vehicle within 0.3 m
    of the ground: the open-loop thrust stays (a tier there, with a hover thrust above the vehicle's,
    lifted it off again: a second contact 8 s later, plant 0.5 / core 0.6) and the touchdown
    detector decides on the measured height: LANDED after 1 s, well before the open-loop timer."""
    supervisor = landing_supervisor()
    t = 0.0
    for _ in range(50):                                            # 1 s without a height, 3 m up
        land_step(supervisor, t, -3.0, 0.5, measured=False)
        t += 0.02
    assert supervisor.blind_landing is not None
    timer = supervisor.blind_landing['start'] + supervisor.blind_landing['landed_after']
    for k in range(60):                                            # measured again, on the ground
        setpoint, _ = land_step(supervisor, t, -0.02, 0.0)
        t += 0.02
        if supervisor.get_mode().value == 'landed':
            break
        assert supervisor.blind_landing is not None                    # the open-loop profile stays
    assert supervisor.get_mode().value == 'landed' and t < timer - 1.0
