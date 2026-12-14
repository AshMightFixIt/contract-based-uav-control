"""T8 (W4-06): the supervisor's EMERGENCY trigger reads contracts.envelope.emergency_wind_threshold().

It used to compare the wind with a literal 15.0. The value is unchanged (15.0 m/s, so no
behaviour changes; tests/planning/test_envelope.py checks the edge), but it now follows the
getter: with the getter patched to 12.0 m/s, a 12.5 m/s wind starts EMERGENCY (the literal
did not).
"""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("core_package")

STATE = {'position': np.array([0.0, 0.0, -5.0]), 'velocity': np.zeros(3),
         'attitude': np.zeros(3), 'rates': np.zeros(3)}


def mode_after(wind, t=2.0):
    from contract_uav_core.control.supervisor import FlightModeSupervisor
    supervisor = FlightModeSupervisor(0.02)
    supervisor.set_waypoints([np.array([10.0, 0.0, -5.0])])
    supervisor.update(STATE, {'wind_speed': wind, 'disturbance': 0.0}, 'PID', True, t)
    return supervisor.get_mode().value


def test_threshold_is_the_envelope_getter():
    from contract_uav_core.contracts.envelope import emergency_wind_threshold
    from contract_uav_core.control.supervisor import FlightModeSupervisor
    assert FlightModeSupervisor(0.02).emergency_wind == emergency_wind_threshold() == 15.0


def test_trigger_follows_a_patched_getter(monkeypatch):
    import contract_uav_core.control.supervisor as supervisor_module
    assert mode_after(12.5) == 'track'
    monkeypatch.setattr(supervisor_module, 'emergency_wind_threshold', lambda: 12.0)
    assert mode_after(12.0) == 'track'           # at the threshold: not yet
    assert mode_after(12.5) == 'emergency'
