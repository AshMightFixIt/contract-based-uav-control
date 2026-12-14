"""G1.3 (gate 1, docs/ROADMAP.md): a whole flight from the ground and back, and the take-off's
reactions.

W4-06 (T1, T5; A-R3, K07). The whole core (AdaptiveDroneController.control_step), built with
airframe='x500_sitl' and on_ground=True, flies the reference plant sim/quadrotor.py built from
the same file, closed loop at dt = 0.02 s, starting at rest on the ground (z = 0): 2 s in IDLE,
command_takeoff(5), a two-waypoint mission at 5 m, command_land once mission_complete, touchdown,
LANDED.

Before W4-06 (OBSERVED at 5482283) there was no take-off phase or idle: on the ground the safety
filter commanded thrust 0.95 (z > -0.5 m), and a landing stopped at 2 m (the filter's band) or at
the supervisor's floor of 0.5 m, so the core never touched down (W4-08b round 3: z = -2.01 m at
70 s). A GPS loss during a take-off with a 20 % hover-thrust error climbed 41-43 m in 8 s, or hit
the ground 2.66 s after the loss at 4.65 m/s (W4-08b round 2 and 3 reports).
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("core_package")

DT = 0.02
T_ARM = 2.0           # s: command_takeoff
WAYPOINTS = [np.array([5.0, 0.0, -5.0]), np.array([5.0, 5.0, -5.0])]
GOOD = {'gps_satellites': 12.0, 'gps_hdop': 0.8, 'imu_temperature': 25.0, 'imu_calibrated': 1.0,
        'battery_voltage': 15.6, 'motor_temperature': 30.0, 'wind_speed': 0.5, 'disturbance': 0.2}


class Flight:
    """One closed-loop flight. ground_z: the ground's z (a roof at -3). plant_hover / core_hover: the
    plant's and the core's hover thrust (None: the airframe's 0.60). gps_loss: (seconds after the
    take-off command, duration). land: command_land once mission_complete. bias_time: the
    estimator's BIAS_LEARNED_TIME, if changed. Per step: t, mode, thrust sent, true position and
    velocity, CBF intervened, the estimator's status, the supervisor's status, the GPS flag."""

    def __init__(self, seconds=45.0, ground_z=0.0, plant_hover=0.6, core_hover=None, gps_loss=None,
                 land=True, bias_time=None, waypoints=WAYPOINTS):
        from contract_uav_core.config.airframe import load_airframe
        from contract_uav_core.core import AdaptiveDroneController
        from contract_uav_core.interfaces import AttitudeThrustCommand
        from contract_uav_core.sim.quadrotor import QuadrotorParams, QuadrotorPlant
        x500 = load_airframe('x500_sitl')
        logging.disable(logging.WARNING)
        try:
            ctrl = AdaptiveDroneController(dt=DT, airframe='x500_sitl', hover_thrust=core_hover, on_ground=True)
            if bias_time is not None:
                ctrl.ekf.BIAS_LEARNED_TIME = bias_time
            wps = [w + np.array([0.0, 0.0, ground_z]) for w in waypoints]
            assert ctrl.pre_flight_check(GOOD, {'target_position': wps[0], 'waypoints': wps})[0]
            assert ctrl.start_mission()
            plant = QuadrotorPlant(QuadrotorParams.from_airframe(x500.with_overrides(hover_thrust=plant_hover)),
                                   position=(0.0, 0.0, ground_z), ground_z=ground_z)
            rng = np.random.default_rng(11)
            s = plant.state
            self.rows = []
            landing = False
            for k in range(int(round(seconds / DT))):
                t = k * DT
                if k == int(round(T_ARM / DT)):
                    assert ctrl.command_takeoff(5.0)
                gps = gps_loss is None or not (T_ARM + gps_loss[0] - 1e-9 <= t < T_ARM + sum(gps_loss))
                raw = {'gps': {'position': s.position + rng.normal(0, 0.01, 3),
                               'velocity': s.velocity + rng.normal(0, 0.01, 3),
                               'valid': gps, 'satellites': 12 if gps else 2, 'hdop': 0.8 if gps else 10.0},
                       'imu': {'attitude': s.attitude + rng.normal(0, 0.001, 3),
                               'rates': s.rates + rng.normal(0, 0.001, 3),
                               'valid': True, 'calibrated': True, 'temperature': 25.0},
                       'battery': {'voltage': 15.6}, 'motors': {'temperature': 30.0},
                       'wind': {'speed': 0.5, 'direction': 0.0}}
                control, tel = ctrl.control_step(raw)
                status, sup = ctrl.ekf.get_status(), ctrl.supervisor.get_status()
                if land and sup['mission_complete'] and not landing:
                    ctrl.command_land()
                    landing = True
                self.rows.append((t, tel['flight_mode'], float(control['thrust']), s.position.copy(),
                                  s.velocity.copy(), tel['cbf_intervened'], status, sup, gps,
                                  ctrl.ekf._landed))
                s = plant.step(AttitudeThrustCommand.from_legacy(control), DT)
        finally:
            logging.disable(logging.NOTSET)
        self.ctrl = ctrl
        self.ground_z = ground_z
        self.t = np.array([r[0] for r in self.rows])
        self.mode = [r[1] for r in self.rows]
        self.thrust = np.array([r[2] for r in self.rows])
        self.z = np.array([r[3][2] for r in self.rows]) - ground_z       # minus: height above ground
        self.vz = np.array([r[4][2] for r in self.rows])

    def first(self, mode, after=0.0):
        return next(i for i, (t, m) in enumerate(zip(self.t, self.mode)) if m == mode and t >= after)

    def contacts(self):
        """Steps whose position (after the step) is on the ground, preceded by one in the air."""
        on = self.z >= -1e-9
        return [i for i in range(1, len(on)) if on[i] and not on[i - 1]]


@pytest.fixture(scope="module")
def flight():
    return Flight()


def test_g1_3_idle_on_the_ground_sends_thrust_0_and_learns_nothing(flight):
    """G1.3: 2 s in IDLE on the ground: thrust 0 on every step (it was 0.95, the safety filter's
    ground rule), no filter intervention, the vehicle does not move, the estimator is told it is
    landed and is fed no command, so it learns no bias."""
    idle = flight.t < T_ARM - 1e-9
    assert all(m == 'idle' for m, i in zip(flight.mode, idle) if i)
    assert np.all(flight.thrust[idle] == 0.0)
    assert not any(r[5] for r, i in zip(flight.rows, idle) if i)
    assert np.all(flight.z[idle] == 0.0)
    for r, i in zip(flight.rows, idle):
        if i:
            assert r[9] is True and not r[6]['command'] and np.array_equal(r[6]['command_bias'], np.zeros(3))


def test_g1_3_takeoff_climbs_to_5_m_slowly_and_waits_for_the_bias(flight):
    """G1.3: the take-off climbs at most 2 m/s (where the estimator learns its vertical bias; measured
    1.08 m/s), lifts off (landed False above 0.5 m), reaches 5 m without overshooting 1 m (measured
    0.48 m), and ends (TRACK) only with bias_learned True. No filter intervention."""
    k_takeoff, k_track = flight.first('takeoff'), flight.first('track')
    assert flight.t[k_takeoff] == pytest.approx(T_ARM)
    climb = slice(k_takeoff, k_track)
    assert np.max(-flight.vz[climb]) < 2.0
    assert flight.rows[k_track][6]['bias_learned'] and not flight.rows[k_track - 1][7]['landed']
    assert abs(flight.z[k_track] + 5.0) <= 0.3
    assert np.min(flight.z) > -6.0
    airborne = [i for i in range(k_takeoff, k_track) if flight.z[i] < -0.6]
    assert airborne and all(flight.rows[i][9] is False for i in airborne[5:])
    assert not any(r[5] for r in flight.rows)


def test_g1_3_mission_completes_with_every_waypoint_counted(flight):
    """G1.3 (K07): waypoints_reached reaches N = 2 and mission_complete becomes True with the last."""
    k = next(i for i, r in enumerate(flight.rows) if r[7]['mission_complete'])
    assert flight.rows[k][7]['waypoints_reached'] == len(WAYPOINTS) == flight.rows[k][7]['waypoint_count']
    assert flight.rows[k - 1][7]['waypoints_reached'] == len(WAYPOINTS) - 1
    assert flight.rows[k][7]['hover_reason'] == 'mission_complete'


def test_g1_3_landing_touches_down_slowly_then_idles(flight):
    """G1.3: the landing reaches the ground (once, no bounce) at under 0.5 m/s (measured 0.19 m/s),
    LANDED follows within 2 s of the contact, then the thrust is 0 on every step and the estimator
    is told it is landed. No filter thrust boost on the way down or on the ground (it held 2 m)."""
    k_land = flight.first('land')
    contacts = [i for i in flight.contacts() if i > k_land]
    assert len(contacts) == 1
    assert 0.0 < flight.vz[contacts[0] - 1] < 0.5
    k_landed = flight.first('landed')
    assert 0.0 <= flight.t[k_landed] - flight.t[contacts[0]] <= 2.0
    after = slice(k_landed, None)
    assert np.all(flight.thrust[after] == 0.0) and np.all(flight.z[after] == 0.0)
    assert all(r[9] is True for r in flight.rows[k_landed + 1:])
    assert not any(r[5] for r in flight.rows)
    assert flight.rows[-1][7]['landed'] and flight.rows[-1][1] == 'landed'


def test_g1_3_the_position_stays_trusted_with_gps(flight):
    """G1.3 (T7): with the GPS good the estimator never calls the position untrusted on this flight
    (which the supervisor would treat as a GPS loss)."""
    assert all(r[6]['position_trusted'] for r in flight.rows)


def test_g1_3_takeoff_from_a_roof():
    """G1.3 (W4-08b round 2): the same flight from a ground 3 m above the NED origin. The estimator
    is told it is landed until lift-off, so nothing is learned on the roof (the bias at the
    take-off command is 0), the filter's floor is the roof, and it lands back on the roof."""
    roof = Flight(ground_z=-3.0)
    k = roof.first('takeoff')
    assert np.array_equal(roof.rows[k][6]['command_bias'], np.zeros(3))
    assert roof.rows[k + 1][7]['ground_z'] == pytest.approx(-3.0, abs=0.05)
    assert np.min(roof.z) > -6.0 and abs(roof.z[roof.first('track')] + 5.0) <= 0.3
    assert roof.rows[-1][1] == 'landed' and np.all(roof.z[roof.first('landed'):] == 0.0)
    assert not any(r[5] for r in roof.rows)


def test_g1_3_takeoff_waits_for_bias_learned():
    """G1.3 (W4-08b round 2, R2-NIT-4): with the estimator's BIAS_LEARNED_TIME raised to 8 s the
    vehicle reaches 5 m long before the bias counts as learned; the take-off holds there and ends
    on the step bias_learned turns True, not before."""
    slow = Flight(seconds=25.0, land=False, bias_time=8.0)
    k_track = slow.first('track')
    at_height = next(i for i in range(len(slow.t)) if slow.t[i] > T_ARM and abs(slow.z[i] + 5.0) <= 0.3)
    assert slow.t[k_track] - slow.t[at_height] > 2.0
    learned = next(i for i, r in enumerate(slow.rows) if r[6]['bias_learned'])
    assert k_track == learned
    assert all(m == 'takeoff' for m in slow.mode[slow.first('takeoff'):k_track])


@pytest.mark.parametrize('plant, core, highest, contact', [(0.728, 0.6, 0.74, 0.60), (0.6, 0.728, 3.86, 0.70)])
def test_g1_3_gps_loss_during_takeoff_before_the_bias_is_learned_lands_open_loop(plant, core, highest, contact):
    """G1.3 (W4-08b handoff): a 20 % hover-thrust error and the GPS lost 2 s after the take-off
    command, before bias_learned. The take-off reacts to the loss itself: it holds the thrust that
    held the climb (measured, corrected by the measured acceleration) and lands open loop. The
    vehicle climbs at most 1.2 m more (highest `highest` m), reaches the ground at under 1 m/s
    (measured `contact` m/s), and is LANDED with thrust 0 by the end. Without the reaction it
    climbed 41-43 m in 8 s, or hit the ground at 4.65 m/s."""
    lost = Flight(seconds=40.0, plant_hover=plant, core_hover=core, gps_loss=(2.0, 8.0))
    k = next(i for i, r in enumerate(lost.rows) if not r[8])
    assert not lost.rows[k][6]['bias_learned'] and lost.mode[k] == 'land'
    assert lost.ctrl.supervisor.blind_landing is None            # it has ended: LANDED
    assert -np.min(lost.z[k:]) <= -lost.z[k] + 1.2
    assert -np.min(lost.z[k:]) == pytest.approx(highest, abs=0.2)
    contacts = [i for i in lost.contacts() if i > k]
    assert contacts and 0.0 < lost.vz[contacts[0] - 1] < 1.0
    assert lost.rows[-1][1] == 'landed' and lost.thrust[-1] == 0.0 and lost.z[-1] == 0.0


def test_g1_3_gps_loss_during_takeoff_after_the_bias_is_learned_hovers():
    """G1.3: the same loss 6 s after the take-off command, with the bias learned (at about 5 s): the
    estimate can be used, so the take-off hovers (H-inf) where it stops, and holds height within
    1 m during the 8 s outage."""
    lost = Flight(seconds=25.0, gps_loss=(6.0, 8.0), land=False)
    k = next(i for i, r in enumerate(lost.rows) if not r[8])
    assert lost.rows[k][6]['bias_learned'] and lost.mode[k] == 'hover'
    window = slice(k, k + int(round(8.0 / DT)))
    assert np.max(np.abs(lost.z[window] - lost.z[k])) < 1.0
