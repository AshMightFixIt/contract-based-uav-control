"""G1.6 (gate 1, docs/ROADMAP.md): GPS outages in closed loop, the core flying sim/quadrotor.py.

W4-08b. The whole core (AdaptiveDroneController.control_step) flies the reference
plant (hover thrust 0.5, attitude lag 0.1 s, drag 0.05 kg/m, 2 kg) in the wind
of the orchestrator's GPS-climb probe; the GPS is lost the way the benchmarks
lose it (valid False, 2 satellites, HDOP 10). Noise: 1 cm, 1 cm/s, 1 mrad.

Measured at base 4a06fb3 (the W4-08 estimator, which kept the last velocity
whatever the controller commanded; scratch probes in the W4-08b report):
- the probe itself (an 8 s outage while climbing): the vehicle climbed from
  -8.6 to -55.2 m at up to 12.5 m/s, and the return glided a 52 m error at 2 m/s;
- hover, 8 s: 0.85 m horizontally, 1.55 m vertically, |vz| up to 0.48 m/s;
- hover, 20 s: 14.4 m and 5.0 m, |vz| up to 0.95 m/s;
- flying at 1 m/s: 26.1 m and 7.4 m, |vz| up to 2.1 m/s; at 3 m/s: 30.2 m and
  9.1 m, |vz| up to 3.0 m/s.
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("core_package")

DT = 0.02
START = np.array([0.0, 0.0, -5.0])
# The probe's wind (NED, m/s), as (start, end, wind) within a 120 s cycle
WIND = [(0, 25, (0.5, 0, 0)), (25, 45, (4.5, 2, 0)), (45, 60, (9, 4, 0)), (60, 80, (5, 2, 0)),
        (80, 120, (1, 0.5, 0))]
T_START = 70.0      # the runs start here, hovering at rest at START, in the 5 m/s wind
T_LOSS = 100.0      # the GPS is lost here (as in the probe), in the 1 m/s wind
GOOD = {'gps_satellites': 12.0, 'gps_hdop': 0.8, 'imu_temperature': 25.0, 'imu_calibrated': 1.0,
        'battery_voltage': 12.4, 'motor_temperature': 30.0, 'wind_speed': 0.5, 'disturbance': 0.2}


def wind_at(t):
    c = t % 120.0
    for a, b, w in WIND:
        if a <= c < b:
            return np.array(w, dtype=float)
    return np.zeros(3)


class Run:
    """One closed-loop flight; per step: time, GPS flag, true position and velocity, the published
    position and velocity and their sigma (get_covariance), the setpoint, the estimator's status.

    outage: seconds without GPS (or of the glitch). speed: lose GPS once the vehicle, flying to a
    far waypoint from t = 95 s, reaches this speed, plus `delay` s (steady cruise). drag: the
    plant's drag coefficient (kg/m). gust: a wind change the learned bias does not know, from 1 s
    into the outage (the wind sensor reports it). glitch: instead of an outage, the GPS stays valid
    but its x is off by this many metres.
    takeoff: start on the ground at z = ground_z with the core running and the plant disarmed
    (thrust 0) for 10 s, and lose GPS 2 s after arming (review R-08b S-2).
    W4-08b round 2: plant_hover is the plant's hover thrust and core_hover the tiers' (None: their
    default 0.5), a hover-thrust error when they differ (NB-1).
    ground_z: the ground's z, and the setpoint's offset from START; landed_input: feed the
    estimator's set_landed() with the disarmed phase (SF-2).
    wind: a constant wind instead of the probe's; wind_sensor=False leaves 'wind' out of the
    sensors (SF-3).
    retune: (t, hover): the tiers' hover thrust is set to `hover` at time t, a tuning in flight (H-3).
    W4-08b round 3: gust_limit: the estimator's set_gust_limit() (None: its default, 6 m/s), the wind
    change it allows without a wind measurement (R2-SF-1).
    W4-06b: adapt_hover: the core's in-flight hover adaptation (B-1), off by default here. These runs
    measure the estimator through outages with the tiers' hover thrust as set (core_hover, retune):
    adapting it would remove the very hover-thrust errors the NB-1 and H-3 cases hold on purpose.
    W4-06b (review R-06 SF-3): adaptive=True flies the product as it is: the switching policy unpinned,
    the hover adaptation on, and a take-off run lifts off with command_takeoff (the take-off phase)
    instead of command_hover."""

    def __init__(self, outage, *, speed=None, delay=0.0, drag=0.05, gust=None, glitch=None,
                 takeoff=False, after=20.0, seed=1, plant_hover=0.5, core_hover=None,
                 ground_z=0.0, landed_input=False, wind=None, wind_sensor=True, retune=None,
                 gust_limit=None, adapt_hover=False, adaptive=False):
        from contract_uav_core.core import AdaptiveDroneController
        from contract_uav_core.interfaces import AttitudeThrustCommand
        from contract_uav_core.sim.quadrotor import QuadrotorParams, QuadrotorPlant
        logging.disable(logging.WARNING)
        try:
            # W4-06 (T1, T3): a take-off run stands disarmed on the ground with the core running, which
            # is what the core's IDLE phase is for (thrust 0, no tier, no switching); at base the core
            # was in HOVER there, so the tiers wound up against the ground and, since T3, its effort
            # signal escalated PID -> MPC -> H-inf before arming (A-F10). The lift-off is as before: a
            # hover setpoint 5 m up at arming.
            ctrl = AdaptiveDroneController(dt=DT, on_ground=takeoff, adapt_hover=adapt_hover or adaptive)
            # W4-06 (T2): after a GPS-loss hover the supervisor resumes the mission 2 s after the
            # GPS returns; these runs measure the hover through the outage and the return, so it
            # holds the hover (the 80 m waypoint of the flying cases would otherwise be resumed)
            ctrl.supervisor.auto_resume = False
            # W4-06 (T3): some runs pin the switching policy's recommendation to the tiers they were
            # measured with; the supervisor's own override (H-inf at the GPS loss, EMERGENCY
            # priority) still applies.
            # - The take-off runs describe the PID's climb (up to 5.8 m/s, so the vertical bias is not
            #   learned yet at the loss). Since T3 the policy hands that hard climb to the MPC after
            #   about 1 s (its sustained effort is above the PID's contract): pinned to the PID.
            # - The steady-cruise runs (delay > 0) describe a steady cruise above 10 m/s. At base the
            #   MPC flew the first 5 s of the leg (the K13 artefacts had switched to it) and then the
            #   H-inf held 10.4 m/s (the planner's emergency for the far waypoint, K10). Since T3 and
            #   the planner's target cap the policy keeps the PID in this calm cruise, still
            #   accelerating at 9.7 m/s at the loss: pinned to that MPC-then-H-inf sequence.
            if adaptive:
                pass                                            # SF-3: the policy as it flies
            elif takeoff:
                ctrl._recommend_controller = lambda *args, **kwargs: 'PID'
            elif speed is not None and delay > 0:
                leg = (95.0 - T_START) + 5.0                    # core time: 5 s into the leg
                ctrl._recommend_controller = lambda *args, **kwargs: 'MPC' if ctrl.time < leg - 1e-9 else 'Hinf'
            if gust_limit is not None:
                ctrl.ekf.set_gust_limit(gust_limit)
            if core_hover is not None:
                for tier in ctrl.controller_switcher.controllers.values():
                    tier.hover_thrust = float(core_hover)
            target = START + np.array([0.0, 0.0, ground_z])
            assert ctrl.pre_flight_check(GOOD, {'target_position': target, 'waypoints': [target]})[0]
            assert ctrl.start_mission()
            if not takeoff:
                ctrl.command_hover(target)
            plant = QuadrotorPlant(QuadrotorParams(mass=2.0, hover_thrust=plant_hover, max_thrust=1.0,
                                                   attitude_time_constant=0.1, drag_coefficient=drag),
                                   position=(0.0, 0.0, ground_z) if takeoff else START, ground_z=ground_z)
            self.ground_z = ground_z
            fixed_wind = None if wind is None else np.array(wind, dtype=float)
            rng = np.random.default_rng(seed)
            s = plant.state
            t_start = 0.0 if takeoff else T_START
            self.t_loss = None if speed is not None else (12.0 if takeoff else T_LOSS)
            t_reached = None
            rows = []
            k = 0
            while True:
                t = t_start + k * DT
                if self.t_loss is not None and t >= self.t_loss + outage + after - 1e-9:
                    break
                if speed is not None and self.t_loss is None:
                    if k == int(round((95.0 - T_START) / DT)):           # off toward a far waypoint
                        ctrl.set_waypoint_mission([np.array([80.0, 0.0, -5.0])])
                    if t_reached is None and np.linalg.norm(s.velocity[0:2]) >= speed:
                        t_reached = t
                    if t_reached is not None and t >= t_reached + delay - 1e-9:
                        self.t_loss = t                          # lost `delay` s after the speed
                window = self.t_loss is not None and self.t_loss <= t < self.t_loss + outage
                gps = not window or glitch is not None
                wind = wind_at(t) if fixed_wind is None else fixed_wind
                if retune is not None and abs(t - retune[0]) < DT / 2:
                    for tier in ctrl.controller_switcher.controllers.values():
                        tier.hover_thrust = float(retune[1])
                if gust is not None and self.t_loss is not None and self.t_loss + 1.0 <= t < self.t_loss + outage:
                    wind = np.array(gust, dtype=float)          # a change the bias has not learned
                gps_position = s.position + rng.normal(0, 0.01, 3)
                if window and glitch is not None:
                    gps_position = gps_position + np.array([glitch, 0.0, 0.0])
                raw = {'gps': {'position': gps_position,
                               'velocity': s.velocity + rng.normal(0, 0.01, 3),
                               'valid': gps, 'satellites': 12 if gps else 2, 'hdop': 0.8 if gps else 10.0},
                       'imu': {'attitude': s.attitude + rng.normal(0, 0.001, 3),
                               'rates': s.rates + rng.normal(0, 0.001, 3),
                               'valid': True, 'calibrated': True, 'temperature': 25.0},
                       'battery': {'voltage': 12.4}, 'motors': {'temperature': 30.0},
                       'wind': {'speed': float(np.linalg.norm(wind[:2])),        # as the benchmarks
                                'direction': float(np.arctan2(wind[1], wind[0]))}}
                if not wind_sensor:
                    del raw['wind']
                if takeoff and k == int(round((10.0 - t_start) / DT)):
                    if adaptive:
                        assert ctrl.command_takeoff(5.0)        # armed: the take-off phase (W4-06b)
                    else:
                        ctrl.command_hover(target)              # armed: lift off (W4-06: from IDLE)
                if landed_input:
                    ctrl.ekf.set_landed(takeoff and t < 10.0)
                control, tel = ctrl.control_step(raw)
                status = ctrl.ekf.get_status()
                sigma = np.sqrt(np.diag(ctrl.ekf.get_covariance())[0:6])
                rows.append((t, window, s.position, s.velocity, tel['position'], tel['velocity'],
                             tel['setpoint']['position'], status, sigma, tel['flight_mode'],
                             float(control['thrust']), tel['active_controller']))
                command = AttitudeThrustCommand.from_legacy(control)
                if takeoff and t < 10.0:                         # disarmed: the core runs, no thrust
                    command = AttitudeThrustCommand(attitude=command.attitude, thrust=0.0)
                s = plant.step(command, DT, wind=wind)
                k += 1
        finally:
            logging.disable(logging.NOTSET)
        self.outage = outage
        self.t = np.array([r[0] for r in rows])
        self.lost = np.array([r[1] for r in rows])          # the outage (or glitch) window
        self.gps = ~self.lost
        self.true_pos = np.array([r[2] for r in rows])
        self.true_vel = np.array([r[3] for r in rows])
        self.est_pos = np.array([r[4] for r in rows])
        self.est_vel = np.array([r[5] for r in rows])
        self.setpoint = np.array([r[6] for r in rows])
        self.status = [r[7] for r in rows]
        self.sigma = np.array([r[8] for r in rows])
        self.mode = [r[9] for r in rows]
        self.thrust = np.array([r[10] for r in rows])
        self.tier = [r[11] for r in rows]
        self.back = np.flatnonzero(self.gps & (self.t >= self.t_loss))[0]     # first step after the window

    def assert_honest(self):
        """G1.6 (review R-08b S-3): over the whole window, per axis, the published position and
        velocity are within 3 sigma of the truth (sigma from get_covariance()). Returns the worst
        error / 3 sigma for position and velocity."""
        pos = np.abs(self.est_pos - self.true_pos)[self.lost] / (3.0 * self.sigma[self.lost][:, 0:3])
        vel = np.abs(self.est_vel - self.true_vel)[self.lost] / (3.0 * self.sigma[self.lost][:, 3:6])
        assert pos.max() <= 1.0 and vel.max() <= 1.0, (pos.max(), vel.max())
        return pos.max(), vel.max()

    def displacement_from_loss(self):
        """The largest horizontal distance of the truth from where the window began."""
        start = np.flatnonzero(self.lost)[0]
        return float(np.max(np.linalg.norm(self.true_pos[self.lost][:, 0:2] - self.true_pos[start, 0:2], axis=1)))

    def deviation(self):
        """True position minus the setpoint (the HOVER setpoint captured at the loss)."""
        return self.true_pos - self.setpoint

    def settled_after_return(self, tolerance=0.5):
        """Seconds from the return until the true position stays within tolerance of the setpoint."""
        far = np.linalg.norm(self.deviation(), axis=1) > tolerance
        far[:self.back] = True
        last_far = np.flatnonzero(far)[-1]
        assert last_far < len(self.t) - 1, "never settled"
        return self.t[last_far + 1] - self.t[self.back]


@pytest.fixture(scope="module")
def hover8():
    return Run(8.0)


@pytest.fixture(scope="module")
def hover20():
    return Run(20.0)


@pytest.mark.parametrize("name, bound, base", [("hover8", 0.5, (0.85, 1.55)), ("hover20", 1.0, (14.4, 5.0))])
def test_g1_6_hover_outage_stays_put_without_runaway(name, bound, base, request):
    """G1.6: an 8 s and a 20 s GPS outage in hover, with the probe's wind: the true position stays
    within `bound` of the hover setpoint horizontally and vertically (measured 0.14 / 0.02 m and
    0.65 / 0.04 m; base: `base` m), |true vz| < 1 m/s throughout (measured 0.004 m/s; base 0.48
    and 0.95 m/s), and it is within 0.5 m of the setpoint 2 s after the return (measured 0 and
    0.8 s). The 20 s drift is the noise of the learned bias (0.65 m was the worst of 6 seeds)."""
    run = request.getfixturevalue(name)
    dev = run.deviation()[run.lost]
    assert np.max(np.linalg.norm(dev[:, 0:2], axis=1)) < bound
    assert np.max(np.abs(dev[:, 2])) < bound
    assert np.max(np.abs(run.true_vel[run.lost, 2])) < 1.0
    assert run.settled_after_return() <= 2.0
    # the covariance grows honestly: untrusted (eph > 5 m) by the end of the outage, trusted after
    assert not run.status[run.back - 1]['position_trusted'] and run.status[-1]['position_trusted']
    run.assert_honest()


@pytest.mark.parametrize("speed, braking, base", [(1.0, 2.0, 26.1), (3.0, 4.0, 30.2)])
def test_g1_6_outage_while_flying_does_not_run_away(speed, braking, base):
    """G1.6: GPS lost while flying at 1 m/s and at 3 m/s: the supervisor's HOVER brakes, and the
    vehicle stops and holds. The true position stays within `braking` m of the point where GPS
    was lost (the braking distance; measured 0.8 and 2.0 m; base `base` m horizontally), within
    0.5 m vertically (measured 0.18 m), |true vz| < 1 m/s (measured 0.10 and 0.15 m/s; base 2.1
    and 3.0 m/s), and it is back within 0.5 m of the setpoint 5 s after the return (measured
    2.3 and 2.7 s)."""
    run = Run(8.0, speed=speed)
    assert np.linalg.norm(run.true_vel[run.lost][0, 0:2]) == pytest.approx(speed, abs=0.1)
    dev = run.deviation()[run.lost]
    assert np.max(np.linalg.norm(dev[:, 0:2], axis=1)) < braking
    assert np.max(np.abs(dev[:, 2])) < 0.5
    assert np.max(np.abs(run.true_vel[run.lost, 2])) < 1.0
    assert run.settled_after_return() <= 5.0
    run.assert_honest()


def correction_rates(run):
    """Per step from the return: how fast the published position moves beyond the published
    velocity, |p(k) - p(k-1) - v(k-1) dt| / dt (the glide's measure, m/s)."""
    pub, vel = run.est_pos[run.back - 1:], run.est_vel[run.back - 1:]
    return np.linalg.norm(pub[1:] - pub[:-1] - vel[:-1] * DT, axis=1) / DT


def test_g1_6_large_offset_at_return_is_reset_and_reaches_the_controller_at_once():
    """G1.6: a 6 m/s gust that the learned bias does not know blows the vehicle 12.9 m off during an
    8 s outage. At the return the position is reset, not glided: the published position is the true
    one at that very step, with one reset event (xy_reset_counter, delta_xy), and the vehicle is
    back within 0.5 m of the setpoint 15 s later (measured 12.3 s). W4-08 glided it at 2 m/s,
    so the controller saw the whole error only after 6.5 s (a 52 m one in the probe: 26 s).
    Round 2 (review R-08B SF-3; the fix round had lowered the gust to 5 m/s): the wind sensor's
    change widens the velocity envelope, so the covariance covers the drift (measured 0.35 / 0.53 of
    3 sigma; 1df25b4: velocity 1.05, base 0.98), and position_trusted drops no later than at base,
    before the true error reaches base's 1.9 m (measured 2.88 s and 1.35 m; 1df25b4: 5.46 s, 6.2 m)."""
    run = Run(8.0, gust=(6.0, 0.0, 0.0))
    offset = run.true_pos[run.back - 1] - run.est_pos[run.back - 1]
    assert np.linalg.norm(offset[0:2]) > 10.0 and abs(offset[2]) < 0.5
    lost = np.flatnonzero(run.lost)
    flagged = next(k for k in lost if not run.status[k]['position_trusted'])
    assert np.linalg.norm(run.est_pos[flagged] - run.true_pos[flagged]) < 1.9
    status = run.status[run.back]
    assert status['xy_reset_counter'] == 1 and status['z_reset_counter'] == 0
    assert np.linalg.norm(status['delta_xy'] - offset[0:2]) < 0.2
    assert np.linalg.norm(run.est_pos[run.back] - run.true_pos[run.back]) < 0.05
    assert run.status[-1]['xy_reset_counter'] == 1                 # one event, no more
    assert run.settled_after_return() <= 15.0
    assert np.max(np.abs(run.true_vel[:, 2])) < 1.0
    run.assert_honest()


def test_g1_6_small_offset_at_return_still_glides_at_2_m_s():
    """G1.6: a 3 m/s gust leaves 3.7 m at the return, within RESET_OFFSET: it glides at <= 2 m/s
    (at the limit), with no reset event, and the vehicle is back within 0.5 m of the setpoint
    8 s later (measured 6.5 s)."""
    run = Run(8.0, gust=(3.0, 0.0, 0.0))
    offset = run.true_pos[run.back - 1] - run.est_pos[run.back - 1]
    assert 3.0 < np.linalg.norm(offset) < 5.0
    rates = correction_rates(run)
    # 1 mm/s: the first return step was predicted with the command, p += v dt + a dt^2 / 2, which
    # the measure (v dt only) does not include
    assert np.max(rates) <= 2.0 + 1e-3
    assert np.max(rates) > 0.99 * 2.0
    assert run.status[run.back]['gliding']
    assert all(s['xy_reset_counter'] == 0 and s['z_reset_counter'] == 0 for s in run.status)
    assert run.settled_after_return() <= 8.0
    run.assert_honest()


def test_g1_6_the_gps_climb_probe_no_longer_runs_away():
    """G1.6: the orchestrator's probe exactly: the core patrols four waypoints from t = 0 and loses
    GPS for 8 s at t = 100 s while climbing toward -8 m. At base the vehicle then climbed from
    -8.6 to -55.2 m (vz -12.5 m/s) with the estimate saying -4.0 m. Now the true height stays
    within 1.5 m of the hover setpoint (measured 1.2 m), |true vz| < 1 m/s throughout (0.71 m/s,
    the climb being stopped at the loss), the horizontal position within 4 m (2.7 m: it was
    flying at 2.4 m/s), and the estimate within RESET_OFFSET of the truth at the end of the
    outage (4.0 m), so the return glides for less than 2.5 s. The horizontal error is the
    learned bias holding the drag of the flight before the loss, which vanishes once the vehicle
    has stopped (W4-08b report, section 5)."""
    from contract_uav_core.core import AdaptiveDroneController
    from contract_uav_core.interfaces import AttitudeThrustCommand
    from contract_uav_core.sim.quadrotor import QuadrotorParams, QuadrotorPlant
    waypoints = [np.array([10.0, 0.0, -5.0]), np.array([10.0, 10.0, -8.0]),
                 np.array([0.0, 10.0, -6.0]), np.array([0.0, 0.0, -5.0])]
    logging.disable(logging.WARNING)
    try:
        ctrl = AdaptiveDroneController(dt=DT)
        assert ctrl.pre_flight_check(GOOD, {'target_position': waypoints[0], 'waypoints': list(waypoints)})[0]
        ctrl.start_mission()
        plant = QuadrotorPlant(QuadrotorParams(mass=2.0, hover_thrust=0.5, max_thrust=1.0,
                                               attitude_time_constant=0.1, drag_coefficient=0.05),
                               position=(0, 0, -5))
        rng = np.random.default_rng(1)
        s = plant.state
        lost = []
        for k in range(int(112 / DT)):
            t = k * DT
            wind = wind_at(t)
            gps = not (100.0 <= t < 108.0)
            raw = {'gps': {'position': s.position + rng.normal(0, 0.01, 3),
                           'velocity': s.velocity + rng.normal(0, 0.01, 3),
                           'valid': gps, 'satellites': 12 if gps else 2, 'hdop': 0.8 if gps else 10.0},
                   'imu': {'attitude': s.attitude + rng.normal(0, 0.001, 3), 'rates': s.rates + rng.normal(0, 0.001, 3),
                           'valid': True, 'calibrated': True, 'temperature': 25.0},
                   'battery': {'voltage': 12.4}, 'motors': {'temperature': 30.0},
                   'wind': {'speed': float(np.linalg.norm(wind[:2])), 'direction': 0.0}}
            control, tel = ctrl.control_step(raw)
            if not gps:
                sigma = np.sqrt(np.diag(ctrl.ekf.get_covariance())[0:6])
                ratio = max(np.max(np.abs(tel['position'] - s.position) / (3 * sigma[0:3])),
                            np.max(np.abs(tel['velocity'] - s.velocity) / (3 * sigma[3:6])))
                lost.append((s.position - tel['setpoint']['position'], s.velocity[2],
                             np.linalg.norm(tel['position'] - s.position), ratio))
            s = plant.step(AttitudeThrustCommand.from_legacy(control), DT, wind=wind)
            if tel['flight_mode'] == 'hover' and gps and ctrl.supervisor.current_waypoint_idx >= 3:
                ctrl.set_waypoint_mission(waypoints)
    finally:
        logging.disable(logging.NOTSET)
    dev = np.array([d for d, _, _, _ in lost])
    assert len(lost) == int(8.0 / DT)
    assert np.max(np.abs(dev[:, 2])) < 1.5
    assert np.max(np.abs([vz for _, vz, _, _ in lost])) < 1.0
    assert np.max(np.linalg.norm(dev[:, 0:2], axis=1)) < 4.0
    assert lost[-1][2] < 5.0
    assert max(ratio for _, _, _, ratio in lost) <= 1.0           # within 3 sigma (S-3)


# --- fix round (review R-08b) ----------------------------------------------------------------------

@pytest.mark.parametrize("drag, speed, outage, base, before", [
    (0.05, 10.0, 8.0, 18.7, 18.2), (0.05, 10.0, 20.0, 85.8, 35.9), (0.05, 10.0, 40.0, 248.4, 61.0),
    (0.3, 4.5, 8.0, 9.4, 4.4), (0.3, 4.5, 20.0, 44.7, 10.7)])
def test_g1_6_outage_in_steady_cruise_stops_within_the_braking_distance(drag, speed, outage, base, before):
    """G1.6 (B-1; round 2, review R-08B SF-1): GPS lost in steady cruise, 6 s after the leg's speed
    has settled: 10.4 m/s on the reference plant (the PID's 0.22 rad tilt against drag), 4.8 m/s with
    a plant drag of 0.3. The HOVER brake stops the vehicle, and it stays stopped: it gets no farther
    from where GPS was lost than the braking distance (where its velocity along the leg first
    reverses: 18.2 and 4.4 m) plus 2 m (the position hold's slow swing about the held estimate in the
    heavy-drag plant, measured +0.9 m; on the reference plant +0), and after 20 s or more its true
    horizontal speed is below 0.6 m/s (measured 0.09, 0.16 and 0.47 m/s). The held drag turns with
    the direction of travel; held as a fixed NED vector it pushed the vehicle on along the leg after
    the brake's overshoot (1df25b4, `before` m from the loss point: 35.9 and 61.0 m at 20 and 40 s,
    still moving at 0.98 and 0.86 m/s; base 4a06fb3: `base` m). Without a vertical runaway, and
    within 3 sigma throughout."""
    run = Run(outage, speed=3.0 if drag == 0.05 else 4.0, delay=6.0, drag=drag)
    lost = np.flatnonzero(run.lost)
    start = lost[0]
    v = np.linalg.norm(run.true_vel[:, 0:2], axis=1)
    assert v[start] > speed and abs(v[start] - v[start - 50]) < 0.2      # steady: < 0.2 m/s in 1 s
    along = run.true_vel[lost, 0:2] @ (run.true_vel[start, 0:2] / v[start])
    assert np.any(along <= 0.0)                                      # the brake stopped it
    stop = lost[np.argmax(along <= 0.0)]
    braking = np.linalg.norm(run.true_pos[stop, 0:2] - run.true_pos[start, 0:2])
    assert run.displacement_from_loss() <= braking + 2.0
    if outage >= 20.0:
        assert v[lost[-1]] < 0.6
    assert np.max(np.abs(run.true_vel[run.lost, 2])) < 1.0
    run.assert_honest()


def test_g1_6_gps_glitch_glides_and_is_not_reset():
    """G1.6 (S-1): hovering, the GPS position jumps 15 m in x for 3 s while it stays valid. After 10
    rejects the gate takes it; the estimate was trusted and the GPS never left, so it glides at
    2 m/s and is not reset (3de3b82 snapped it into the controller: 7.06 m the wrong way, two
    reset events). As base: 1.71 m during, 5.65 m after (bounds 2.5 and 6.5 m)."""
    run = Run(3.0, glitch=15.0)
    assert run.displacement_from_loss() < 2.5
    after = np.linalg.norm(run.deviation()[run.back:], axis=1)
    assert after.max() < 6.5
    assert all(s['xy_reset_counter'] == 0 and s['z_reset_counter'] == 0 for s in run.status)
    run.assert_honest()


def test_g1_6_takeoff_after_standing_on_the_ground_does_not_run_away():
    """G1.6 (S-2): the core runs for 10 s while the vehicle stands disarmed on the ground, then lifts
    off; GPS is lost 2 s after arming. The bias is neither learned on the ground nor unbounded
    (3de3b82: +8.8 m/s^2 learned, then 69.5 m up at 12.5 m/s; base: into the ground). The vertical
    deviation from the hover setpoint stays below 3.5 m (measured 2.7 m), |vz| < 3 m/s, within 3
    sigma. Round 2 (review R-08B NB-1): the vertical bias is learned only below 2 m/s of vertical
    speed, so the climb's drag (up to 5.8 m/s) is not held as a bias (learned at all speeds and held,
    +0.22 m/s^2 of it sank the vehicle 6.3 m); it is not learned yet at the loss, and the
    estimator says so (test_g1_6_takeoff_with_a_hover_thrust_error_is_honest_and_flagged)."""
    run = Run(8.0, takeoff=True)
    dev = run.deviation()[run.lost]
    assert np.max(np.abs(dev[:, 2])) < 3.5
    assert np.max(np.abs(run.true_vel[run.lost, 2])) < 3.0
    assert np.min(run.true_pos[run.lost, 2]) < -1.0                  # airborne, not on the ground
    assert not run.status[np.flatnonzero(run.lost)[0]]['bias_learned']
    run.assert_honest()


# --- round 2 (review R-08B) ------------------------------------------------------------------------

# (plant hover thrust, the tiers' hover thrust): an x500 whose core is set to the SITL's 0.728 while
# it hovers at PX4's 0.60, the reverse, and the core's default 0.5 against 0.6 (W4-06 will make the
# hover thrust a parameter, so the estimator must stay honest when it is off by tens of percent)
HOVER_ERRORS = [(0.6, 0.728), (0.728, 0.6), (0.5, 0.6)]


@pytest.mark.parametrize("plant, core", HOVER_ERRORS)
def test_g1_6_hover_outage_with_a_hover_thrust_error_stays_put(plant, core):
    """G1.6 (round 2, NB-1): an 8 s hover outage with the plant's hover thrust 17-21 % off the
    tiers'. The vertical bias learned in hover (-1.75, +2.04, -1.66 m/s^2; (plant / core - 1) g is
    -1.73, +2.09, -1.63) holds the vehicle: it moves less than 2.5 m vertically from where GPS was
    lost (measured 0.45, 2.03, 0.42 m; with plant 0.728 / core 0.6 the PID cannot hold height even
    with GPS and swings 1-3 m low, review R-08B H-8), |true vz| < 1 m/s (0.22, 0.33, 0.20), no
    ground contact (at least 1 m up; lowest 3.57 m), within 3 sigma (0.01-0.02), and
    position_trusted drops before the true error reaches 0.5 m (at 2.8-3.1 s, 0.14-0.22 m).
    Base 4a06fb3 climbed 25 m at 9 m/s with plant 0.728 / core 0.6."""
    run = Run(8.0, plant_hover=plant, core_hover=core)
    lost = np.flatnonzero(run.lost)
    assert run.status[lost[0]]['bias_learned']
    assert run.status[lost[0]]['command_bias'][2] == pytest.approx((plant / core - 1.0) * 9.81, abs=0.15)
    assert np.max(np.abs(run.true_pos[lost, 2] - run.true_pos[lost[0], 2])) < 2.5
    assert np.max(np.abs(run.true_vel[lost, 2])) < 1.0
    assert np.max(run.true_pos[lost, 2]) < -1.0
    flagged = next(k for k in lost if not run.status[k]['position_trusted'])
    assert np.linalg.norm(run.est_pos[flagged] - run.true_pos[flagged]) < 0.5
    run.assert_honest()


@pytest.mark.parametrize("plant, core", HOVER_ERRORS)
def test_g1_6_takeoff_with_a_hover_thrust_error_is_honest_and_flagged(plant, core):
    """G1.6 (round 2, NB-1): the take-off above with a 17-21 % hover-thrust error, GPS lost 2 s after
    arming. The vertical bias is learned only in near-steady vertical flight (|v_z| < 2 m/s) and this
    take-off climbs at up to 5.8 m/s until just before the loss, so the error is not known yet, and
    the estimator says so: bias_learned is False at the loss and the held vertical bias's sigma is
    the bound's (BIAS_LIMIT_Z / 3), so the estimate stays within 3 sigma (measured 0.35-0.39;
    1df25b4, whose sigma was sized to the third of the error it had learned: 1.34 and 1.55 x 3 sigma
    with the plant at 0.6 and 0.5), and position_trusted drops before the true error reaches 4.5 m
    (2.2 s after the loss, at 2.8-3.7 m; 1df25b4: 5.46 s, at 21 m) and before any ground contact.
    The estimator alone cannot hold the vehicle here: the 1.7-2.1 m/s^2 it does not know yet climbs
    41-43 m in the 8 s with the plant's hover below the core's (1df25b4: 41 m), and reaches the
    ground 2.66 s after the loss at 4.7 m/s with it above (1df25b4: 2.8 s, 4.5 m/s; base: 2.1 s,
    8.2 m/s). That needs the take-off phase to react (W4-06: hold the climb thrust or land while
    bias_learned is False), so the trajectory is not asserted here: the flags are."""
    run = Run(8.0, takeoff=True, plant_hover=plant, core_hover=core)
    lost = np.flatnonzero(run.lost)
    status = run.status[lost[0]]
    assert not status['bias_learned'] and status['bias_learned_time'][1] < 1.0
    assert status['outage_time'][2] < 0.1
    flagged = next(k for k in lost if not run.status[k]['position_trusted'])
    assert np.linalg.norm(run.est_pos[flagged] - run.true_pos[flagged]) < 4.5
    ground = np.flatnonzero(run.true_pos[lost, 2] >= -0.02)
    assert len(ground) == 0 or lost[ground[0]] > flagged
    assert run.status[flagged]['outage_time'][2] > 1.0
    run.assert_honest()
    # Round 3 (R2-SF-2): with GPS back the height is measured, so PX4-style epv no longer counts, but
    # the published height's own glide offset does, as eph counts the horizontal one: after the
    # return the position is trusted exactly while the vertical glide offset is within 3.5 m and eph
    # within 5 m (plant 0.728 / tiers 0.6: the return glides 4.9 m, 34 steps untrusted, as at 883c9cd)
    from contract_uav_core.estimation.ekf import ContractAwareEKF
    after = [run.status[k] for k in range(run.back, len(run.t))]
    assert [s['position_trusted'] for s in after] == [
        abs(s['glide_offset'][2]) <= ContractAwareEKF.POSITION_UNTRUSTED_EPV
        and s['eph'] <= ContractAwareEKF.POSITION_UNTRUSTED_EPH for s in after]


def test_g1_6_takeoff_from_a_roof_with_the_ground_input():
    """G1.6 (round 2, SF-2): the take-off from a ground 3 m above the NED origin (a roof, or a second
    flight after a baro drift), the disarmed phase fed to set_landed(). Nothing is learned on the
    ground: the bias at arming is [0, 0, 0]. Without the input the heuristic, which takes z = 0 for
    the ground, learned the ground's reaction (+2.15 m/s^2 at 1df25b4) while the disarmed core
    commanded climb thrust, and after the GPS loss the vehicle climbed 71 m. With it the flight is as
    from z = 0: vertical deviation below 3.5 m (measured 2.0 m), airborne, within 3 sigma."""
    run = Run(8.0, takeoff=True, ground_z=-3.0, landed_input=True)
    armed = int(np.searchsorted(run.t, 10.0 - 1e-9)) - 1
    assert np.array_equal(run.status[armed]['command_bias'], np.zeros(3))
    dev = run.deviation()[run.lost]
    assert np.max(np.abs(dev[:, 2])) < 3.5
    assert np.min(run.true_pos[run.lost, 2]) < -4.0
    run.assert_honest()


def test_g1_6_cross_gust_in_cruise_stays_within_3_sigma():
    """G1.6 (round 2, SF-3): a 5 m/s cross gust 1 s into a 20 s outage in the 10.4 m/s cruise. The
    learned bias knows nothing of it in y; the wind sensor's change widens the velocity envelope, so
    the estimate stays within 3 sigma (measured 0.53 / 0.59; 1df25b4: 1.18 / 1.27, outside on 26 %
    of the steps) and position_trusted drops before the true error reaches 2 m (2.7 s, 1.65 m)."""
    run = Run(20.0, speed=3.0, delay=6.0, gust=(0.0, 5.0, 0.0))
    lost = np.flatnonzero(run.lost)
    flagged = next(k for k in lost if not run.status[k]['position_trusted'])
    assert np.linalg.norm(run.est_pos[flagged] - run.true_pos[flagged]) < 2.0
    run.assert_honest()


def test_g1_6_a_learned_wind_that_stops_unseen_stays_within_3_sigma():
    """G1.6 (round 2, SF-4): hovering in a steady 6 m/s wind (the bias holds its 0.92 m/s^2 of drag),
    the wind stops 1 s into an 8 s outage and no wind sensor says so. The controller keeps leaning
    into the wind that is gone and the vehicle drifts 20.5 m; the held bias's own variance
    (|bias| / BIAS_HOLD_SIGMAS per second) covers it: 0.50 / 0.46 of 3 sigma. With that variance
    9 x smaller (BIAS_HOLD_SIGMAS 6) it was 1.03 / 1.34: review R-08B found no closed-loop case
    that noticed. Round 3: with no wind sensor the estimator now also allows an unseen gust up to its
    gust limit (6 m/s: 0.33 / 0.45 here), which would cover this on its own; with the limit at 0 the
    held bias's variance alone must cover it, as it did at 883c9cd (the numbers above)."""
    run = Run(8.0, wind=(6.0, 0.0, 0.0), gust=(0.0, 0.0, 0.0), wind_sensor=False, gust_limit=0.0)
    assert run.status[np.flatnonzero(run.lost)[0]]['command_bias'][0] > 0.8
    assert run.displacement_from_loss() > 15.0
    run.assert_honest()


def test_g1_6_a_hover_thrust_retuned_in_flight_is_not_relearned():
    """G1.6 (round 2, review R-08B H-3): the plant hovers at 0.6, the tiers start at 0.5 (a learned
    bias of +1.9 m/s^2) and are retuned to 0.6 half a second before an 8 s outage, as W4-06's tuning
    or a PX4 hover-thrust estimate would. The core passes the new hover thrust and the estimator
    shifts the vertical bias by (g + b)(old / new - 1) at once (to -0.03): the vehicle stays within
    1.5 m of where GPS was lost (measured 1.12 m, the PID's own transient at the retune) with
    |vz| < 1 m/s (0.87). Left to relearn over 3 T, the stale bias made it climb 39 m at 7.8 m/s."""
    run = Run(8.0, plant_hover=0.6, retune=(T_LOSS - 0.5, 0.6))
    lost = np.flatnonzero(run.lost)
    assert abs(run.status[lost[0]]['command_bias'][2]) < 0.3
    assert np.max(np.abs(run.true_pos[lost, 2] - run.true_pos[lost[0], 2])) < 1.5
    assert np.max(np.abs(run.true_vel[lost, 2])) < 1.0
    run.assert_honest()


# --- round 3 (review R-08B round 2 re-check) -------------------------------------------------------

@pytest.mark.parametrize("label, args, kw, base, before", [
    ("6 m/s in hover", (8.0,), dict(gust=(6.0, 0.0, 0.0)), (0.52, 0.98, 3.28, 1.89), (0.79, 1.05, 5.46, 6.18)),
    ("5 m/s across a 10.4 m/s cruise", (20.0,), dict(speed=3.0, delay=6.0, gust=(0.0, 5.0, 0.0)),
     (1.19, 1.49, 1.12, 1.94), (1.14, 1.22, 3.62, 3.30))])
def test_g1_6_an_unseen_gust_without_a_wind_sensor_stays_within_3_sigma(label, args, kw, base, before):
    """G1.6 (round 3, review R-08B R2-SF-1): the gusts of the reset and cross-gust tests, 1 s into the
    outage, with no wind sensor: the ROS node feeds no 'wind', so the core passes set_wind(None) and
    nothing reports the gust. The estimator allows an unseen change up to its gust limit (6 m/s by
    default): the estimate stays within 3 sigma (measured 0.26 / 0.46 in hover, 0.41 / 0.49 in the
    cruise) and position_trusted drops within 2 s of the loss, before the true error reaches 1 m
    (1.70 s at 0.22 m; 1.68 s at 0.73 m). `base` (4a06fb3) and `before` (883c9cd) give pos / vel of
    3 sigma, the flag's time and the true error then: 883c9cd, which widened only by a measured wind,
    was outside 3 sigma and flagged at 6.18 m and 3.30 m; 4a06fb3 flagged the hover gust at 3.28 s
    and 1.89 m, and the cruise at 1.12 s and 1.94 m, with its velocity kept while the vehicle braked
    (1.19 / 1.49 x 3 sigma). The trajectory is 883c9cd's: only the covariance changes."""
    run = Run(*args, wind_sensor=False, **kw)
    assert run.displacement_from_loss() > 9.0                 # the gust is real: 12.9 m and 52.9 m
    lost = np.flatnonzero(run.lost)
    flagged = next(k for k in lost if not run.status[k]['position_trusted'])
    assert run.t[flagged] - run.t[lost[0]] < 2.0
    assert np.linalg.norm(run.est_pos[flagged] - run.true_pos[flagged]) < 1.0
    run.assert_honest()


def passthrough_flight(epv, loss=None, seconds=45.0):
    """The G1.3-like flight of review R-08B (R2-Q3) in mode='passthrough': the core runs for 10 s with
    the vehicle disarmed on the ground, arms with a hover target 5 m up, hovers, and is commanded to
    land at 25 s (it descends to the CBF's 2 m; the core does not touch down yet). The GPS dict is
    PX4's vehicle_local_position as the node passes it: the truth with 1 cm and 1 cm/s of noise, eph
    0.5 m, epv `epv`, evh and evv 0.1. loss = (t, seconds): PX4's estimate is invalid then (valid
    False, which the node sends when xy_valid or z_valid is False). Returns per step: time, valid,
    position_trusted, the published epv, the published position's true 3-D error."""
    from contract_uav_core.core import AdaptiveDroneController
    from contract_uav_core.estimation.ekf import ContractAwareEKF
    from contract_uav_core.interfaces import AttitudeThrustCommand
    from contract_uav_core.sim.quadrotor import QuadrotorParams, QuadrotorPlant
    logging.disable(logging.WARNING)
    try:
        ctrl = AdaptiveDroneController(dt=DT)
        ctrl.ekf = ContractAwareEKF(ctrl.contract_monitor, mode='passthrough')
        assert ctrl.pre_flight_check(GOOD, {'target_position': START, 'waypoints': [START]})[0]
        assert ctrl.start_mission()
        ctrl.command_hover(np.zeros(3))                          # held on the ground until armed
        plant = QuadrotorPlant(QuadrotorParams(mass=2.0, hover_thrust=0.5, max_thrust=1.0,
                                               attitude_time_constant=0.1, drag_coefficient=0.05),
                               position=(0.0, 0.0, 0.0))
        rng = np.random.default_rng(1)
        s = plant.state
        rows = []
        for k in range(int(round(seconds / DT))):
            t = k * DT
            if k == int(round(10.0 / DT)):
                ctrl.command_hover(START)
            if k == int(round(25.0 / DT)):
                ctrl.command_land()
            valid = loss is None or not (loss[0] <= t < loss[0] + loss[1])
            gps = {'position': s.position + rng.normal(0, 0.01, 3), 'velocity': s.velocity + rng.normal(0, 0.01, 3),
                   'valid': valid, 'satellites': 12 if valid else 2, 'hdop': 0.8 if valid else 10.0,
                   'eph': 0.5, 'epv': epv, 'evh': 0.1, 'evv': 0.1}
            raw = {'gps': gps, 'imu': {'attitude': s.attitude + rng.normal(0, 0.001, 3),
                                       'rates': s.rates + rng.normal(0, 0.001, 3),
                                       'valid': True, 'calibrated': True, 'temperature': 25.0},
                   'battery': {'voltage': 12.4}, 'motors': {'temperature': 30.0},
                   'wind': {'speed': 0.5, 'direction': 0.0}}
            control, tel = ctrl.control_step(raw)
            status = ctrl.ekf.get_status()
            rows.append((t, valid, status['position_trusted'], status['epv'],
                         np.linalg.norm(tel['position'] - s.position)))
            command = AttitudeThrustCommand.from_legacy(control)
            if t < 10.0:                                         # disarmed: the core runs, no thrust
                command = AttitudeThrustCommand(attitude=command.attitude, thrust=0.0)
            s = plant.step(command, DT)
    finally:
        logging.disable(logging.NOTSET)
    t, valid, trusted, published_epv, error = (np.array(c) for c in zip(*rows))
    return t, valid.astype(bool), trusted.astype(bool), published_epv, error


@pytest.mark.parametrize("epv", [3.0, 4.0, 6.0])
def test_g1_6_passthrough_flight_with_a_poor_px4_epv_stays_trusted(epv):
    """G1.6 (round 3, review R-08B R2-SF-2): in pass-through, PX4's estimate valid throughout the
    flight but reporting a poor vertical accuracy (epv 3, 4, 6 m: a GNSS height reference, start-up
    convergence): the position stays trusted on every step, on the ground, climbing, hovering and
    descending, and the published epv is PX4's. The epv test (POSITION_UNTRUSTED_EPV, 3.5 m) is for
    the estimator's own dead-reckoned height and applies only while no height is measured; at 883c9cd
    it applied to PX4's measured one, and the position was untrusted on all 2250 steps with epv 4 and
    6 m, which W4-06 would treat as a GPS loss."""
    t, valid, trusted, published_epv, error = passthrough_flight(epv)
    assert valid.all() and trusted.all(), np.flatnonzero(~trusted)[:5]
    assert np.allclose(published_epv[t > 1.0], epv)
    assert error.max() < 0.1                                   # PX4's estimate, published as it is


@pytest.mark.parametrize("epv, within", [(3.0, 2.0), (4.0, DT), (6.0, DT)])
def test_g1_6_passthrough_estimate_lost_at_takeoff_is_flagged_untrusted(epv, within):
    """G1.6 (round 3, R2-SF-2): the same flight with PX4's estimate lost 2 s after arming for 8 s (as
    NB-1's take-off, in pass-through). The height is then the estimator's own dead reckoning, started
    from PX4's last epv, so the epv test applies again: position_trusted drops within `within` s of
    the loss (measured 1.66 s from epv 3 m; at the first step from 4 and 6 m, already above 3.5 m),
    stays False to the end of the loss, and is True again on every step with PX4's estimate valid."""
    t, valid, trusted, _, _ = passthrough_flight(epv, loss=(12.0, 8.0))
    lost = np.flatnonzero(~valid)
    assert len(lost) == int(round(8.0 / DT))
    flagged = lost[np.argmax(~trusted[lost])]
    assert not trusted[flagged] and t[flagged] - t[lost[0]] < within
    assert not trusted[flagged:lost[-1] + 1].any()
    assert trusted[valid].all()


# --- W4-06b (review R-06 SF-3): the product as it flies --------------------------------------------
# The cases above pin the switching policy to the tiers their bounds were measured with (W4-06, T3)
# and lift off with command_hover. These fly the adaptive core unpinned (adaptive=True: the policy
# as it is, the hover adaptation on, the take-off with command_takeoff), with bounds on the outcome.

def test_g1_6_adaptive_cruise_outage_stops_and_is_flagged():
    """G1.6 (W4-06b, SF-3): the steady cruise toward the far waypoint, unpinned: the policy keeps the
    PID in this calm leg (9.67 m/s at the loss; the pinned MPC-then-H-inf run flies 10.4), a 20 s
    outage. The H-inf is forced at the loss and the HOVER brakes and holds: the vehicle stops within
    17.5 m of where GPS was lost (bound 20), 0.31 m/s at the end of the outage (bound 0.6), never
    below 4.6 m (no ground contact; bound 1 m), |vz| at most 0.07 m/s (bound 1); position_trusted
    drops 3.62 s after the loss at a 1.31 m error (bound 2.0), within 3 sigma (0.13 / 0.18). OBSERVED."""
    run = Run(20.0, speed=3.0, delay=6.0, adaptive=True)
    lost = np.flatnonzero(run.lost)
    v = np.linalg.norm(run.true_vel[:, 0:2], axis=1)
    assert v[lost[0]] > 9.0 and run.tier[lost[0]] == 'Hinf' and run.tier[lost[0] - 1] != 'Hinf'
    assert run.displacement_from_loss() < 20.0 and v[lost[-1]] < 0.6
    assert np.min(-run.true_pos[lost, 2]) > 1.0
    assert np.max(np.abs(run.true_vel[lost, 2])) < 1.0
    flagged = next(k for k in lost if not run.status[k]['position_trusted'])
    assert np.linalg.norm(run.est_pos[flagged] - run.true_pos[flagged]) < 2.0
    run.assert_honest()


@pytest.mark.parametrize("plant, core, contact", [(0.5, None, 0.78), (0.6, None, 0.64), (0.5, 0.6, 0.76)])
def test_g1_6_adaptive_takeoff_outage_lands_open_loop(plant, core, contact):
    """G1.6 (W4-06b, SF-3, B-2 b): the take-off from the ground with command_takeoff (the take-off
    phase), the policy unpinned, GPS lost 2 s after arming for 8 s, with the plant's hover at the
    core's, 20 % above it, and 17 % below it. The loss is in TAKEOFF, so the take-off lands open loop
    on the thrust measured before it: at most 1.2 m above the height at the loss, one ground contact at
    `contact` m/s (bound 1.0), LANDED with thrust 0 by the end (once the GPS is back, on the measured
    height), within 3 sigma, and position_trusted drops before a 5 m error (OBSERVED 0.08 / 4.61 /
    3.33 m: the open-loop landing does not use the dead-reckoned estimate, which runs off by up to 31 m;
    the flag only says so)."""
    run = Run(8.0, takeoff=True, plant_hover=plant, core_hover=core, adaptive=True)
    lost = np.flatnonzero(run.lost)
    k = lost[0]
    assert run.mode[k - 1] == 'takeoff' and run.mode[k] == 'land'
    height = run.ground_z - run.true_pos[:, 2]
    assert np.max(height[k:]) - height[k] < 1.2
    contacts = [i for i in range(k, len(height)) if height[i] <= 1e-9 < height[i - 1]]
    assert len(contacts) == 1 and run.true_vel[contacts[0] - 1, 2] == pytest.approx(contact, abs=0.15)
    assert run.true_vel[contacts[0] - 1, 2] < 1.0
    assert run.mode[-1] == 'landed' and run.thrust[-1] == 0.0
    flagged = next(i for i in lost if not run.status[i]['position_trusted'])
    assert np.linalg.norm(run.est_pos[flagged] - run.true_pos[flagged]) < 5.0
    run.assert_honest()


def test_g1_6_adaptive_gust_in_hover_is_flagged_and_the_vehicle_returns():
    """G1.6 (W4-06b, SF-3): hovering, unpinned, a 6 m/s gust 1 s into an 8 s outage (the wind sensor
    reports it; the learned bias does not know it). The vehicle drifts with the air (12.9 m), but never
    below 4.9 m and with |vz| = 0.00 m/s (bounds 1 m, 1 m/s); position_trusted drops 2.88 s after the
    loss at a 1.34 m error (bound 2.0), within 3 sigma (0.35 / 0.53); after the return (a reset) it is
    back within 0.5 m of the hover point 11.4 s later (bound 13; the reset reaction, T2). OBSERVED."""
    run = Run(8.0, gust=(6.0, 0.0, 0.0), adaptive=True)
    lost = np.flatnonzero(run.lost)
    assert np.min(-run.true_pos[lost, 2]) > 1.0
    assert np.max(np.abs(run.true_vel[lost, 2])) < 1.0
    flagged = next(k for k in lost if not run.status[k]['position_trusted'])
    assert np.linalg.norm(run.est_pos[flagged] - run.true_pos[flagged]) < 2.0
    run.assert_honest()
    assert run.settled_after_return() <= 13.0


def test_g1_6_adaptive_cross_gust_in_cruise_is_flagged():
    """G1.6 (W4-06b, SF-3): the 9.67 m/s cruise unpinned, a 5 m/s cross gust 1 s into a 20 s outage.
    No ground contact (lowest 4.65 m), |vz| at most 0.07 m/s; position_trusted drops 2.84 s after the
    loss at a 2.04 m error (bound 2.5; the pinned run, 1.65 m against 2.0), within 3 sigma (0.47 /
    0.55). OBSERVED."""
    run = Run(20.0, speed=3.0, delay=6.0, gust=(0.0, 5.0, 0.0), adaptive=True)
    lost = np.flatnonzero(run.lost)
    assert np.min(-run.true_pos[lost, 2]) > 1.0
    assert np.max(np.abs(run.true_vel[lost, 2])) < 1.0
    flagged = next(k for k in lost if not run.status[k]['position_trusted'])
    assert np.linalg.norm(run.est_pos[flagged] - run.true_pos[flagged]) < 2.5
    run.assert_honest()
