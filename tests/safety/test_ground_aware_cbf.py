"""T5 (W4-06; A-R3, K06 behaviour): a ground-aware safety filter acting through attitude and thrust.

Before W4-06 the filter (OBSERVED at 5482283):
- on the ground (z = 0) set the thrust to 0.95 whatever the phase, and below 2 m added 0.1 + 0.3 x
  urgency, so every landing stopped at 2 m and an idle vehicle was commanded to climb;
- used fixed thrusts that assume hover 0.5: its speed cap of 0.5 made the x500 (hover 0.6) sink,
  and its ground thrust 0.95 exceeds the DEXI's maximum of 0.5;
- acted on a tilt or spin only through the torques, which no plant and not PX4 receive.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("core_package")


def state(z=-5.0, vz=0.0, v=(0.0, 0.0), attitude=(0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)):
    return {'position': np.array([0.0, 0.0, z]), 'velocity': np.array([v[0], v[1], vz]),
            'attitude': np.array(attitude, dtype=float), 'rates': np.array(rates, dtype=float)}


def control(thrust, attitude=(0.0, 0.0, 0.0)):
    return {'thrust': thrust, 'torques': np.array([0.1, -0.2, 0.05]),
            'desired_attitude': np.array(attitude, dtype=float), 'desired_rates': np.zeros(3)}


def cbf(airframe=None, phase=None):
    from contract_uav_core.config.airframe import load_airframe
    from contract_uav_core.safety.cbf import CBFSafetyFilter
    f = CBFSafetyFilter(load_airframe(airframe) if airframe else None)
    f.set_flight_phase(phase)
    return f


@pytest.mark.parametrize('phase', ['idle', 'landed', 'takeoff', 'land'])
@pytest.mark.parametrize('z, vz', [(0.0, 0.0), (-0.3, 0.4), (-1.5, 0.5)])
def test_no_thrust_boost_near_the_ground_in_its_phases(phase, z, vz):
    f = cbf('x500_sitl', phase)
    nominal = control(0.0 if phase in ('idle', 'landed') else 0.55)
    out, intervened = f.filter_control(state(z, vz), nominal, 1.0)
    assert out['thrust'] == nominal['thrust'] and not intervened


def test_airborne_floor_rule_is_an_acceleration_bound_through_the_airframe():
    """In flight (hover) 1.5 m up and sinking at 1 m/s: a_z <= lambda^2 h - 2 lambda v_z = -0.5 - 2 =
    -2.5 m/s^2, i.e. thrust hover (1 + 2.5 / g), with the airframe's hover thrust."""
    for airframe, hover in (('x500_sitl', 0.6), ('dexi', 0.22), (None, 0.5)):
        f = cbf(airframe, 'hover')
        out, intervened = f.filter_control(state(-1.5, 1.0), control(hover), 1.0)
        assert intervened and f.last_rules == ('altitude',)
        assert out['thrust'] == pytest.approx(hover * (1.0 + 2.5 / 9.81))
        assert np.array_equal(out['torques'], [0.1, -0.2, 0.05])          # passed through


def test_the_output_never_exceeds_the_airframes_maximum_thrust():
    """The DEXI's maximum thrust is 0.5; the old ground rule asked for 0.95."""
    f = cbf('dexi', 'hover')
    out, intervened = f.filter_control(state(-0.2, 8.0), control(0.22), 1.0)      # asks 0.62
    assert intervened and out['thrust'] == 0.5
    out, _ = cbf('dexi', 'track').filter_control(state(-5.0), control(0.7), 1.0)
    assert out['thrust'] == 0.5


def test_nothing_changes_in_normal_flight():
    for airframe, hover in (('x500_sitl', 0.6), (None, 0.5)):
        for z, vz in ((-5.0, 0.0), (-5.0, 1.0), (-8.0, -1.5), (-3.0, 0.3)):
            nominal = control(hover * 1.05, (0.1, -0.15, 0.3))
            out, intervened = cbf(airframe, 'track').filter_control(state(z, vz, v=(3.0, 1.0)), nominal, 1.0)
            assert out is nominal and not intervened, (airframe, z, vz)


def test_the_floor_is_relative_to_the_ground():
    f = cbf('x500_sitl', 'hover')
    f.set_ground_z(-3.0)                                  # a roof 3 m up
    _, intervened = f.filter_control(state(-4.5, 0.0), control(0.6), 1.0)
    assert intervened                                      # 1.5 m above the roof
    _, intervened = f.filter_control(state(-6.0, 0.0), control(0.6), 1.0)
    assert not intervened


def test_the_speed_rule_keeps_hover_and_removes_the_acceleration_along_the_velocity():
    """At 15 m/s the old rule capped the thrust at 0.5, below the x500's hover 0.6 (it sank). Now a
    level vertical demand is left alone, the commanded acceleration along the velocity is removed
    (here all of it: level), and the vertical speed is not added to."""
    f = cbf('x500_sitl', 'track')
    out, intervened = f.filter_control(state(-10.0, 0.0, v=(15.0, 0.0)), control(0.6, (0.0, -0.2, 0.0)), 1.0)
    assert intervened and out['thrust'] == 0.6 and f.last_rules == ('velocity',)
    assert np.allclose(out['desired_attitude'], [0.0, 0.0, 0.0])
    out, _ = f.filter_control(state(-10.0, -2.0, v=(15.0, 0.0)), control(0.8), 1.0)      # climbing
    assert out['thrust'] == pytest.approx(0.6) and f.last_rules == ('velocity_vertical',)


@pytest.mark.parametrize('v, attitude, expected', [
    ((15.0, 0.0), (0.0, 0.3, 0.0), (0.0, 0.3)),                 # braking (nose up while going north): kept
    ((15.0, 0.0), (0.2, 0.0, 0.0), (0.2, 0.0)),                 # sideways: kept
    ((15.0, 0.0), (0.1, -0.2, 0.0), (0.1, 0.0)),                # forward part removed, sideways kept
    ((10.6, 10.6), (0.0, -0.2, 0.0), (-0.1, -0.1)),             # north-east: the part along it removed
    ((15.0, 0.0), (0.0, -0.2, math.pi / 2), (0.0, -0.2)),       # heading east, forward = east: across, kept
    ((15.0, 0.0), (-0.2, 0.0, math.pi / 2), (0.0, 0.0)),        # heading east, left = north: along, removed
    ((15.0, 0.0), (0.2, 0.0, math.pi / 2), (0.2, 0.0))])        # heading east, right = south: braking, kept
def test_nit1_the_speed_rule_keeps_braking(v, attitude, expected):
    """W4-06b (NIT-1): above the speed limit only the commanded horizontal acceleration along the
    velocity that adds to the speed is removed; braking and sideways commands stay, at any heading.
    (It levelled the attitude, which also took away braking.)"""
    f = cbf('x500_sitl', 'track')
    out, _ = f.filter_control(state(-10.0, 0.0, v=v), control(0.6, attitude), 1.0)
    assert out['desired_attitude'][0:2] == pytest.approx(expected, abs=1e-9)
    assert out['desired_attitude'][2] == attitude[2]
    braking = expected == attitude[0:2]
    assert ('velocity' in f.last_rules) is (not braking)


def test_the_tilt_rule_limits_the_commanded_attitude():
    f = cbf('x500_sitl', 'track')
    out, intervened = f.filter_control(state(), control(0.6, (0.6, -0.8, 1.0)), 1.0)
    assert intervened and f.last_rules == ('tilt',)
    roll, pitch, yaw = out['desired_attitude']
    assert math.hypot(roll, pitch) == pytest.approx(f.tilt_max)
    assert roll / pitch == pytest.approx(0.6 / -0.8) and yaw == 1.0            # direction kept
    assert np.array_equal(out['torques'], [0.1, -0.2, 0.05])
    out, intervened = f.filter_control(state(attitude=(0.5, 0.4, 0.2)), control(0.6, (0.1, 0.1, 0.2)), 1.0)
    assert intervened and np.array_equal(out['desired_attitude'], [0.0, 0.0, 0.2])   # beyond: level


def test_there_is_no_spin_rule():
    """Body rates beyond rate_max: the barrier reports it, but nothing PX4 receives changes (the old
    rule replaced the torques only)."""
    f = cbf('x500_sitl', 'hover')
    s = state(rates=(4.0, 0.0, 0.0))
    assert f.evaluate_safety(s)[1]['rates'] < 0
    nominal = control(0.6)
    out, intervened = f.filter_control(s, nominal, 1.0)
    assert out is nominal and not intervened
