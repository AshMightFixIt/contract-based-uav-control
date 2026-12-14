"""T6 (W4-06): AdaptiveDroneController(..., airframe=...) passes the airframe through the stack.

The airframe (a packaged name or an Airframe) reaches the three tiers (through the switcher),
the safety filter, the estimator's command inverse (the core passes the active tier's hover
and maximum thrust with each command), the estimator's speed envelope without GPS, and
pre_flight_check as its default airframe. Without one, everything is as before (hover 0.5).

The DEXI case ("do not fly the DEXI" in docs/KNOWN_ISSUES.md): each tier, forced as the
benchmarks force it, holds a 5 m hover on sim/quadrotor.py built from dexi.yaml (hover thrust
0.22, maximum 0.5). Without the airframe (OBSERVED with this harness, pre-flight at 12.4 V; mean
of the last 5 s of 20 s): the PID sat 3.50 m high, the MPC climbed to 68 m (64.5 m mean), the
H-inf sat 5.59 m high. With it each holds 5.00 m (largest deviation 0.002-0.003 m).
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("core_package")

DT = 0.02
GOOD_X500 = {'gps_satellites': 12.0, 'gps_hdop': 0.8, 'imu_temperature': 25.0, 'imu_calibrated': 1.0,
             'battery_voltage': 15.6, 'motor_temperature': 30.0, 'wind_speed': 0.5, 'disturbance': 0.2}
HOVER_TARGET = np.array([0.0, 0.0, -5.0])


def raw_at(state, rng):
    return {'gps': {'position': state.position + rng.normal(0, 0.01, 3),
                    'velocity': state.velocity + rng.normal(0, 0.01, 3),
                    'valid': True, 'satellites': 12, 'hdop': 0.8},
            'imu': {'attitude': state.attitude + rng.normal(0, 0.001, 3),
                    'rates': state.rates + rng.normal(0, 0.001, 3),
                    'valid': True, 'calibrated': True, 'temperature': 25.0},
            'battery': {'voltage': 22.2}, 'motors': {'temperature': 30.0},
            'wind': {'speed': 0.0, 'direction': 0.0}}


def test_the_airframe_reaches_every_consumer():
    from contract_uav_core.config.airframe import load_airframe
    from contract_uav_core.core import AdaptiveDroneController, airframe_speed_limit
    x500 = load_airframe('x500_sitl')
    for given in ('x500_sitl', x500):
        ctrl = AdaptiveDroneController(dt=DT, airframe=given)
        assert ctrl.airframe == x500
        for tier in ctrl.controller_switcher.controllers.values():
            assert (tier.hover_thrust, tier.min_thrust, tier.max_thrust) == (0.6, 0.12, 1.0)
        cbf = ctrl.cbf_filter
        assert (cbf.hover_thrust, cbf.min_thrust, cbf.max_thrust) == (0.6, 0.12, 1.0)
        assert ctrl.ekf.NO_GPS_SPEED_LIMIT == airframe_speed_limit(x500)
        assert ctrl.ekf.NO_GPS_SPEED_LIMIT == pytest.approx((11.13, 11.13, 18.0), abs=0.01)
    # pre-flight's default airframe: a 3-cell 12.4 V is outside the x500's 4-cell pack range
    target = np.array([5.0, 0.0, -5.0])
    mission = {'target_position': target, 'waypoints': [target]}
    ok, msg = AdaptiveDroneController(dt=DT, airframe='x500_sitl').pre_flight_check(
        dict(GOOD_X500, battery_voltage=12.4), mission)
    assert not ok and 'battery_voltage' in msg
    ctrl = AdaptiveDroneController(dt=DT, airframe='x500_sitl')
    assert ctrl.pre_flight_check(GOOD_X500, mission)[0]
    assert AdaptiveDroneController(dt=DT).pre_flight_check(dict(GOOD_X500, battery_voltage=12.4), mission)[0]
    # the estimator's command inverse: the core passes the active tier's hover thrust each step
    from contract_uav_core.sim.quadrotor import QuadrotorParams, QuadrotorPlant
    ctrl.start_mission()
    state = QuadrotorPlant(QuadrotorParams.from_airframe(x500), position=(0, 0, -5)).state
    logging.disable(logging.WARNING)
    try:
        ctrl.control_step(raw_at(state, np.random.default_rng(0)))
    finally:
        logging.disable(logging.NOTSET)
    assert ctrl.ekf._hover_thrust == 0.6


def test_without_an_airframe_nothing_changes():
    from contract_uav_core.core import AdaptiveDroneController
    from contract_uav_core.estimation.ekf import ContractAwareEKF
    ctrl = AdaptiveDroneController(dt=DT)
    assert ctrl.airframe is None
    for tier in ctrl.controller_switcher.controllers.values():
        assert (tier.hover_thrust, tier.min_thrust, tier.max_thrust) == (0.5, 0.0, 1.0)
    assert (ctrl.cbf_filter.hover_thrust, ctrl.cbf_filter.max_thrust) == (0.5, 1.0)
    assert ctrl.ekf.NO_GPS_SPEED_LIMIT == ContractAwareEKF.NO_GPS_SPEED_LIMIT == (3.0, 3.0, 2.0)
    assert ctrl.ekf.gust_limit == ContractAwareEKF.UNSEEN_GUST_LIMIT
    assert AdaptiveDroneController(dt=DT, gust_limit=2.5).ekf.gust_limit == 2.5


def fly_forced_tier(tier, airframe, seconds=20.0):
    """The core with `airframe` and the tier forced, hovering at 5 m on the DEXI plant (mass 1 kg: the
    file's is unknown; it only scales the drag). Returns the true z per step."""
    from contract_uav_core.config.airframe import load_airframe
    from contract_uav_core.core import AdaptiveDroneController
    from contract_uav_core.interfaces import AttitudeThrustCommand
    from contract_uav_core.sim.quadrotor import QuadrotorParams, QuadrotorPlant
    dexi = load_airframe('dexi')
    logging.disable(logging.WARNING)
    try:
        ctrl = AdaptiveDroneController(dt=DT, airframe=airframe)
        telemetry = dict(GOOD_X500, battery_voltage=22.2)
        assert ctrl.pre_flight_check(telemetry, {'target_position': HOVER_TARGET, 'waypoints': [HOVER_TARGET]})[0]
        ctrl.start_mission()
        ctrl.controller_switcher.last_switch_time = -10.0               # forced, as the benchmarks do
        ctrl.controller_switcher.switch_to(tier, 0.0, 'test: force')
        ctrl.controller_switcher.switch_to = lambda *a, **kw: False
        ctrl.command_hover(HOVER_TARGET)
        plant = QuadrotorPlant(QuadrotorParams.from_airframe(dexi, mass=1.0), position=HOVER_TARGET)
        rng = np.random.default_rng(3)
        state, z = plant.state, []
        for _ in range(int(round(seconds / DT))):
            control, tel = ctrl.control_step(raw_at(state, rng))
            assert tel['active_controller'] == tier
            state = plant.step(AttitudeThrustCommand.from_legacy(control), DT)
            z.append(state.position[2])
    finally:
        logging.disable(logging.NOTSET)
    return np.array(z)


@pytest.mark.parametrize('tier', ['PID', 'MPC', 'Hinf'])
def test_each_tier_holds_5_m_on_the_dexi_with_its_airframe(tier):
    """T6: with airframe='dexi' every tier holds the 5 m hover within 0.1 m over the last 5 s of 20 s
    (measured 0.00-0.01 m), and never leaves 4-6 m (DEXI's maximum thrust 0.5 is the clip)."""
    z = fly_forced_tier(tier, 'dexi')
    assert np.max(np.abs(z[-250:] + 5.0)) < 0.1, (tier, z[-1])
    assert np.all((z > -6.0) & (z < -4.0)), (tier, z.min(), z.max())
