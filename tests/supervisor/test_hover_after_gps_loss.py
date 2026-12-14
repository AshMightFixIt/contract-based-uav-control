"""W4-06 (W4-08b handoff): HOVER after a GPS loss holds where the vehicle stops, as PX4's Hold does.

While the vehicle brakes, the hover point follows the estimated position (velocity setpoint
zero), so the forced H-infinity tier only damps the speed; once the estimated speed is below
HOVER_BRAKE_SPEED (0.3 m/s) the point is captured and held. Returning to the point of the loss
instead meant flying back the braking distance on dead reckoning, and the H-infinity tier, forced
at once since T4, swung 2.5 m about it in G1.6's 3 m/s case (settling 6.9 s after the return).
"""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("core_package")

CALM = {'wind_speed': 0.5, 'disturbance': 0.0}


def state(x, vx):
    return {'position': np.array([x, 0.0, -5.0]), 'velocity': np.array([vx, 0.0, 0.0]),
            'attitude': np.zeros(3), 'rates': np.zeros(3)}


def test_the_hover_point_follows_the_braking_vehicle_and_is_captured_when_slow():
    from contract_uav_core.control.supervisor import FlightModeSupervisor
    supervisor = FlightModeSupervisor(0.02)
    supervisor.set_waypoints([np.array([80.0, 0.0, -5.0])])
    supervisor.update(state(10.0, 3.0), CALM, 'PID', True, 5.0)
    assert supervisor.get_mode().value == 'track'
    t, x, v = 5.02, 10.0, 3.0
    points = []
    while v > 0.0:                                     # GPS lost; the vehicle brakes at 2 m/s^2
        setpoint, controller = supervisor.update(state(x, v), CALM, 'PID', False, t)
        assert supervisor.get_mode().value == 'hover' and controller == 'Hinf'
        assert np.array_equal(setpoint['velocity'], np.zeros(3))
        points.append((x, v, setpoint['position'][0], supervisor.hover_braking))
        x, v, t = x + v * 0.02, max(v - 0.04, 0.0), t + 0.02
    for x_k, v_k, sp_k, braking in points:
        if v_k >= supervisor.HOVER_BRAKE_SPEED:
            assert sp_k == x_k and braking            # follows the vehicle
    captured = next(x_k for x_k, v_k, _, _ in points if v_k < supervisor.HOVER_BRAKE_SPEED)
    for _ in range(50):                               # then holds, even if the vehicle moves on
        setpoint, _ = supervisor.update(state(x + 1.0, 0.5), CALM, 'PID', False, t)
        t += 0.02
    assert setpoint['position'][0] == captured and not supervisor.hover_braking
    assert captured > 12.0                            # where it stopped, not the 10 m of the loss


def test_a_commanded_hover_does_not_brake():
    from contract_uav_core.control.supervisor import FlightModeSupervisor
    supervisor = FlightModeSupervisor(0.02)
    supervisor.command_hover(np.array([1.0, 2.0, -5.0]))
    setpoint, _ = supervisor.update(state(5.0, 2.0), CALM, 'PID', False, 2.0)
    assert np.array_equal(setpoint['position'], [1.0, 2.0, -5.0]) and not supervisor.hover_braking


def test_braking_ends_after_the_brake_time_even_if_the_vehicle_creeps_on():
    """A tier whose integral pushes on can hold the speed above HOVER_BRAKE_SPEED (an H-inf already
    active in the cruise kept its drag compensation and crept on at 0.7-1 m/s in G1.6). The point is
    captured after HOVER_BRAKE_TIME (5 s) of braking, so the hold can pull back."""
    from contract_uav_core.control.supervisor import FlightModeSupervisor
    supervisor = FlightModeSupervisor(0.02)
    supervisor.set_waypoints([np.array([80.0, 0.0, -5.0])])
    supervisor.update(state(10.0, 3.0), CALM, 'Hinf', True, 5.0)
    t, x = 5.02, 10.0
    while t < 5.02 + supervisor.HOVER_BRAKE_TIME - 0.01:
        setpoint, _ = supervisor.update(state(x, 0.8), CALM, 'Hinf', False, t)
        assert supervisor.hover_braking and setpoint['position'][0] == x
        x, t = x + 0.8 * 0.02, t + 0.02
    setpoint, _ = supervisor.update(state(x, 0.8), CALM, 'Hinf', False, t)
    assert not supervisor.hover_braking
    captured = setpoint['position'][0]
    setpoint, _ = supervisor.update(state(x + 1.0, 0.8), CALM, 'Hinf', False, t + 0.02)
    assert setpoint['position'][0] == captured
