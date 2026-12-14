"""G1.7 (gate 1, docs/ROADMAP.md): safety switches are never blocked; normal ones still wait.

W4-06 (P1.5, K14). The whole core (AdaptiveDroneController.control_step), built with
airframe='x500_sitl', flies the reference plant sim/quadrotor.py built from the same airframe
file, closed loop at dt = 0.02 s, toward a waypoint 200 m north at 5 m height (it cruises at
about 10 m/s, so it is still on the way at the events), in a 0.5 m/s wind. The horizon planner
is off: on this cruise it declares its own emergency, which would add its own EMERGENCY switches
(tests/switching/test_emergency_priority.py covers those). At t = 6 s the wind
sensor reports 4 m/s, above the PID's 3 m/s assumption, so the policy asks for the MPC and
the core makes a NORMAL switch. One second after that switch, inside the switcher's 5 s
cooldown:
- a GPS loss (valid False, 2 satellites, HDOP 10) for 1 s: the supervisor hovers and the
  core is on H-infinity on that very step, recorded at EMERGENCY priority;
- or a wind sensor reading above emergency_wind_threshold() (15 m/s): EMERGENCY mode and
  H-infinity on that very step, at EMERGENCY priority.
After the GPS returns, the policy asks to switch back down (NORMAL) at once; that request
is refused until 5 s after the H-infinity switch, then performed.

Before W4-06 the cooldown blocked every switch alike: in the sensor benchmark the switch to
H-infinity after the GPS loss came 1.94 s late (K14 measured 6.9 s elsewhere).
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("core_package")

DT = 0.02
START = np.array([0.0, 0.0, -5.0])
TARGET = np.array([200.0, 0.0, -5.0])
WIND_STEP = 6.0     # s: the wind sensor reports 4 m/s from here
GOOD = {'gps_satellites': 12.0, 'gps_hdop': 0.8, 'imu_temperature': 25.0, 'imu_calibrated': 1.0,
        'battery_voltage': 15.6, 'motor_temperature': 30.0, 'wind_speed': 0.5, 'disturbance': 0.2}


def fly(event, seconds=20.0):
    """event: 'gps' (lost for 1 s) or 'wind' (16 m/s reported), 1 s after the first NORMAL switch at
    or after WIND_STEP. Returns (rows, requests, t_switch, t_event): rows per step (t, gps sent,
    active controller, flight mode); requests: every switch_to call (t, name, priority, result)."""
    from contract_uav_core.config.airframe import load_airframe
    from contract_uav_core.core import AdaptiveDroneController
    from contract_uav_core.interfaces import AttitudeThrustCommand, SwitchPriority
    from contract_uav_core.sim.quadrotor import QuadrotorParams, QuadrotorPlant

    airframe = load_airframe('x500_sitl')
    logging.disable(logging.WARNING)
    try:
        ctrl = AdaptiveDroneController(dt=DT, use_horizon_planner=False, airframe=airframe)
        assert ctrl.pre_flight_check(GOOD, {'target_position': TARGET, 'waypoints': [TARGET]})[0]
        assert ctrl.start_mission()
        switcher = ctrl.controller_switcher
        requests = []
        original = switcher.switch_to

        def recorded(name, time, reason="", priority=SwitchPriority.NORMAL):
            result = original(name, time, reason, priority)
            requests.append((time, name, SwitchPriority(priority), result))
            return result
        switcher.switch_to = recorded

        plant = QuadrotorPlant(QuadrotorParams.from_airframe(airframe), position=START)
        rng = np.random.default_rng(7)
        s = plant.state
        rows, t_switch, t_event = [], None, None
        for k in range(int(round(seconds / DT))):
            t = k * DT
            if t_switch is None and t >= WIND_STEP - 1e-9:
                normal = [r for r in switcher.switch_history
                          if r.time >= WIND_STEP - 1e-9 and r.priority is SwitchPriority.NORMAL]
                if normal:
                    t_switch = normal[0].time
                    t_event = t_switch + 1.0
            in_event = t_event is not None and t_event - 1e-9 <= t < t_event + 1.0
            gps = not (event == 'gps' and in_event)
            sensed = 4.0 if t >= WIND_STEP - 1e-9 else 0.5
            if event == 'wind' and t_event is not None and t >= t_event - 1e-9:
                sensed = 16.0
            raw = {'gps': {'position': s.position + rng.normal(0, 0.01, 3),
                           'velocity': s.velocity + rng.normal(0, 0.01, 3),
                           'valid': gps, 'satellites': 12 if gps else 2, 'hdop': 0.8 if gps else 10.0},
                   'imu': {'attitude': s.attitude + rng.normal(0, 0.001, 3),
                           'rates': s.rates + rng.normal(0, 0.001, 3),
                           'valid': True, 'calibrated': True, 'temperature': 25.0},
                   'battery': {'voltage': 15.6}, 'motors': {'temperature': 30.0},
                   'wind': {'speed': sensed, 'direction': 0.0}}
            control, tel = ctrl.control_step(raw)
            rows.append((t, gps, tel['active_controller'], tel['flight_mode']))
            s = plant.step(AttitudeThrustCommand.from_legacy(control), DT, wind=np.array([0.5, 0.0, 0.0]))
    finally:
        logging.disable(logging.NOTSET)
    assert t_switch is not None, "no NORMAL switch after the wind step"
    return rows, requests, t_switch, t_event


def step_at(rows, t):
    return next(i for i, row in enumerate(rows) if row[0] >= t - 1e-9)


def test_g1_7_gps_loss_inside_the_cooldown_gives_hinf_on_that_step():
    """G1.7: a GPS loss 1 s after a NORMAL switch gives H-infinity on the loss step itself (HOVER,
    EMERGENCY priority); the NORMAL switch back down after the GPS returns is refused until the
    5 s cooldown of the H-infinity switch is over, then made."""
    from contract_uav_core.interfaces import SwitchPriority
    rows, requests, t_switch, t_loss = fly('gps')
    k = step_at(rows, t_loss)
    assert rows[k][1] is False and rows[k - 1][1] is True          # the first step without GPS
    assert rows[k][2] == 'Hinf' and rows[k][3] == 'hover'
    assert rows[k - 1][2] != 'Hinf'
    hinf = [r for r in requests if r[1] == 'Hinf' and r[3] and r[0] >= t_loss - 1e-9]
    assert hinf[0][0] == pytest.approx(t_loss) and hinf[0][2] is SwitchPriority.EMERGENCY
    assert t_loss - t_switch == pytest.approx(1.0)                  # inside the 5 s cooldown
    # back down once the GPS is back: asked for (NORMAL) while the cooldown runs and refused,
    # then done once it is over
    down = [r for r in requests if r[0] >= t_loss + 1.0 - 1e-9 and r[1] != 'Hinf']
    refused = [r for r in down if not r[3] and r[0] < t_loss + 5.0 - 1e-9]
    done = [r for r in down if r[3]]
    assert refused and all(r[2] is SwitchPriority.NORMAL for r in down)
    assert done and t_loss + 5.0 - 1e-9 <= done[0][0] < t_loss + 6.0
    assert all(row[2] == 'Hinf' for row in rows[k:step_at(rows, t_loss + 5.0)])


def test_g1_7_wind_above_the_threshold_gives_hinf_on_that_step():
    """G1.7: a wind reading above emergency_wind_threshold() 1 s after a NORMAL switch gives EMERGENCY
    and H-infinity on that very step, at EMERGENCY priority."""
    from contract_uav_core.contracts.envelope import emergency_wind_threshold
    from contract_uav_core.interfaces import SwitchPriority
    assert 16.0 > emergency_wind_threshold()
    rows, requests, t_switch, t_wind = fly('wind', seconds=12.0)
    k = step_at(rows, t_wind)
    assert rows[k - 1][2] != 'Hinf' and rows[k - 1][3] == 'track'
    assert rows[k][2] == 'Hinf' and rows[k][3] == 'emergency'
    hinf = [r for r in requests if r[1] == 'Hinf' and r[3] and r[0] >= t_wind - 1e-9]
    assert hinf[0][0] == pytest.approx(t_wind) and hinf[0][2] is SwitchPriority.EMERGENCY
    assert t_wind - t_switch == pytest.approx(1.0)
    assert all(row[2] == 'Hinf' for row in rows[k:])
