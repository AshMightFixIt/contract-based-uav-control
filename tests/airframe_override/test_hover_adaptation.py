"""W4-06b (B-1): the hover thrust learned in flight (AdaptiveDroneController adapt_hover, HOVER_ADAPT_*).

The user's decision: the x500's hover thrust is unknown (PX4's 0.60 or the SITL's 0.728), so the
drone learns it in flight, as PX4's hover-thrust estimator does, and the configured value is only
the starting guess. The core turns the estimator's learned vertical bias b into h (1 + b / g) and
moves the tiers', the safety filter's and the estimator's hover thrust toward it (core.py). The
whole flights with a hover error are in G1.3 (tests/gate1/test_g1_3_takeoff_mission_landing.py),
the forced tiers in test_hover_thrust_override.py.
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("core_package")

DT = 0.02
TARGET = np.array([0.0, 0.0, -5.0])
GOOD = {'gps_satellites': 12.0, 'gps_hdop': 0.8, 'imu_temperature': 25.0, 'imu_calibrated': 1.0,
        'battery_voltage': 15.6, 'motor_temperature': 30.0, 'wind_speed': 0.5, 'disturbance': 0.2}


def hover_flight(seconds, plant_hover=0.728, core_hover=0.6, wind_reading=lambda t: 0.5, **options):
    """The core (x500_sitl, told core_hover) holding 5 m on the x500 plant hovering at plant_hover,
    started in the air (the legacy start), the wind sensor reading wind_reading(t). Per step: t, the
    flight mode, the core's status, the thrust sent."""
    from contract_uav_core.config.airframe import load_airframe
    from contract_uav_core.core import AdaptiveDroneController
    from contract_uav_core.interfaces import AttitudeThrustCommand
    from contract_uav_core.sim.quadrotor import QuadrotorParams, QuadrotorPlant
    logging.disable(logging.WARNING)
    try:
        ctrl = AdaptiveDroneController(dt=DT, airframe='x500_sitl', hover_thrust=core_hover,
                                       use_horizon_planner=False, **options)
        assert ctrl.pre_flight_check(GOOD, {'target_position': TARGET, 'waypoints': [TARGET]})[0]
        ctrl.start_mission()
        ctrl.command_hover(TARGET)
        plant = QuadrotorPlant(QuadrotorParams.from_airframe(
            load_airframe('x500_sitl').with_overrides(hover_thrust=plant_hover)), position=TARGET)
        rng = np.random.default_rng(3)
        s, rows = plant.state, []
        for k in range(int(round(seconds / DT))):
            t = k * DT
            raw = {'gps': {'position': s.position + rng.normal(0, 0.01, 3),
                           'velocity': s.velocity + rng.normal(0, 0.01, 3),
                           'valid': True, 'satellites': 12, 'hdop': 0.8},
                   'imu': {'attitude': s.attitude + rng.normal(0, 0.001, 3),
                           'rates': s.rates + rng.normal(0, 0.001, 3),
                           'valid': True, 'calibrated': True, 'temperature': 25.0},
                   'battery': {'voltage': 15.6}, 'motors': {'temperature': 30.0},
                   'wind': {'speed': wind_reading(t), 'direction': 0.0}}
            control, tel = ctrl.control_step(raw)
            rows.append((t, tel['flight_mode'], ctrl.get_status(), float(control['thrust'])))
            s = plant.step(AttitudeThrustCommand.from_legacy(control), DT)
    finally:
        logging.disable(logging.NOTSET)
    return ctrl, rows


def test_no_adaptation_in_emergency():
    """A 16 m/s wind reading 6 s into the hover (above the 15 m/s emergency threshold) puts the
    supervisor in EMERGENCY: from that step on the adaptation does not run and the hover thrust in
    use stays where it was, although the plant's 0.728 is still 0.1 above it (the plant feels no
    wind; only the reading triggers the mode)."""
    ctrl, rows = hover_flight(14.0, wind_reading=lambda t: 16.0 if t >= 6.0 else 0.5)
    k = next(i for i, r in enumerate(rows) if r[1] == 'emergency')
    assert rows[k][0] == pytest.approx(6.0)
    assert any(r[2]['hover_adapting'] for r in rows[:k])                 # it ran before
    hover = rows[k - 1][2]['hover_thrust']
    assert 0.6 < hover < 0.7
    assert all(r[1] == 'emergency' and not r[2]['hover_adapting'] and r[2]['hover_thrust'] == hover
               for r in rows[k:])


def test_adapt_hover_false_keeps_the_configured_value():
    """adapt_hover=False: nothing adapts, every consumer keeps the configured 0.60 for the whole
    flight (the estimator's learned bias is then the hover error, +2.09 m/s^2)."""
    ctrl, rows = hover_flight(12.0, adapt_hover=False)
    assert not ctrl.adapt_hover
    assert all(r[2]['hover_thrust'] == 0.6 and not r[2]['hover_adapting'] for r in rows)
    assert {t.hover_thrust for t in ctrl.controller_switcher.controllers.values()} == {0.6}
    assert ctrl.cbf_filter.hover_thrust == 0.6 and ctrl.ekf._hover_thrust == 0.6
    assert ctrl.ekf.get_status()['command_bias'][2] == pytest.approx(2.09, abs=0.1)


def test_the_adapted_value_reaches_every_consumer_and_the_status():
    """adapt_hover on (default): after 12 s the three tiers, the safety filter and the estimator's
    command inverse all use the same adapted value, near the plant's 0.728; get_status() publishes
    it with the configured 0.60."""
    ctrl, rows = hover_flight(12.0)
    status = ctrl.get_status()
    hover = status['hover_thrust']
    assert status['hover_thrust_configured'] == 0.6 and status['adapt_hover'] is True
    assert hover == pytest.approx(0.728, abs=0.01)
    assert {t.hover_thrust for t in ctrl.controller_switcher.controllers.values()} == {hover}
    assert ctrl.cbf_filter.hover_thrust == hover and ctrl.ekf._hover_thrust == hover
    assert ctrl.hover_thrust == 0.6                                       # the configured value
    assert status['mode'] == rows[-1][1] and 'mission_complete' in status


def test_the_relation_between_the_bias_and_the_hover_thrust():
    """In steady hover b = (h_true / h - 1) g, so h_true = h (1 + b / g); the estimator's shift on a
    change of h (set_hover_thrust: b' = (g + b) h / h_new - g) leaves h (1 + b / g) unchanged, so the
    loop does not count the error twice."""
    from contract_uav_core.frames import GRAVITY
    h, h_true = 0.6, 0.728
    b = (h_true / h - 1.0) * GRAVITY
    assert h * (1.0 + b / GRAVITY) == pytest.approx(h_true)
    for h_new in (0.62, 0.7, 0.728):
        b_new = (GRAVITY + b) * h / h_new - GRAVITY
        assert h_new * (1.0 + b_new / GRAVITY) == pytest.approx(h_true)
