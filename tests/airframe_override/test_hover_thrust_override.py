"""T6b (W4-06): a tunable hover thrust.

The x500's hover thrust in PX4 SITL may be 0.60 (PX4's MPC_THR_HOVER, the airframe file) or 0.728
(the median cmd_thrust of the 1058 steady-hover samples of a SITL flight of this core, branch
Venkat_Dev, commit 25acedb). So it is a parameter:
- Airframe.with_overrides(hover_thrust=...): a new validated Airframe, provenance status
  'override' with a note; the file and the loader are unchanged.
- AdaptiveDroneController(..., hover_thrust=...): overrides the airframe's value (or 0.5 without
  one) for the tiers, the safety filter, the estimator's command inverse and pre-flight.
- The ROS node's parameters airframe ('' = none) and hover_thrust (0.0 = not set).

Closed loop (each tier forced, the x500 plant hovering at 0.728, 30 s at 5 m, OBSERVED): told
0.728 every tier holds 5.00 m (peak-to-peak 0.01 m over the last 10 s). Told the file's 0.60 with
adapt_hover=False they sit low: PID 1.33 m, MPC 2.55 m, H-inf 2.13 m (mean of the last 10 s). The
estimator learns the error exactly (vertical command bias +2.09 m/s^2 = (0.728 / 0.6 - 1) g), but
no controller uses it, and no integrator removes the offset: the PID integrates its z error but its
thrust law is P and D only, the MPC has no integrator, and the H-inf's vertical integral gain is 0.
W4-06b (B-1, the user's decision "learn it in flight"): with adapt_hover=True, the default, the core
turns that learned bias into the hover thrust, h (1 + b / g), so the configured value is only a
starting guess: told 0.60, every tier converges to 5.00 m and the hover thrust to 0.728.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("core_package")

DT = 0.02
TARGET = np.array([0.0, 0.0, -5.0])
GOOD = {'gps_satellites': 12.0, 'gps_hdop': 0.8, 'imu_temperature': 25.0, 'imu_calibrated': 1.0,
        'battery_voltage': 15.6, 'motor_temperature': 30.0, 'wind_speed': 0.5, 'disturbance': 0.2}


def test_with_overrides_returns_a_new_validated_airframe():
    from contract_uav_core.config.airframe import OVERRIDE, load_airframe
    x500 = load_airframe('x500_sitl')
    tuned = x500.with_overrides(hover_thrust=0.728)
    assert (x500.hover_thrust, tuned.hover_thrust) == (0.6, 0.728)
    assert x500.provenance['hover_thrust'].status == 'px4_airframe'          # unchanged
    param = tuned.provenance['hover_thrust']
    assert param.status == OVERRIDE == 'override' and param.value == 0.728
    assert param.param == 'MPC_THR_HOVER' and param.unit == 'norm'
    assert 'override' in param.note and '0.6' in param.note
    assert (tuned.min_thrust, tuned.max_thrust, tuned.mass) == (x500.min_thrust, x500.max_thrust, x500.mass)
    assert x500.with_overrides() is x500


@pytest.mark.parametrize('value', [0.11, 1.01, float('nan'), float('inf'), True, '0.7', [0.7]])
def test_with_overrides_refuses_an_invalid_hover_thrust(value):
    from contract_uav_core.config.airframe import AirframeError, load_airframe
    with pytest.raises(AirframeError) as info:
        load_airframe('x500_sitl').with_overrides(hover_thrust=value)
    assert 'hover_thrust' in str(info.value)
    if isinstance(value, float) and value == value:
        assert '[0.12, 1.0]' in str(info.value)                              # names the range


def test_the_file_format_still_refuses_the_override_status():
    import copy
    import yaml
    from contract_uav_core.config.airframe import AirframeError, airframe_path, parse_airframe
    data = yaml.safe_load(airframe_path('x500_sitl').read_text(encoding='utf-8'))
    data = copy.deepcopy(data)
    data['vehicle']['hover_thrust']['status'] = 'override'
    with pytest.raises(AirframeError):
        parse_airframe(data)


def test_the_x500_note_records_the_sitl_measurement():
    from contract_uav_core.config.airframe import load_airframe
    param = load_airframe('x500_sitl').provenance['hover_thrust']
    assert param.value == 0.60 and param.param == 'MPC_THR_HOVER' and param.status == 'px4_airframe'
    assert '0.728' in param.note and '25acedb' in param.note and 'hover_thrust' in param.note


@pytest.mark.parametrize('airframe', ['x500_sitl', None])
def test_the_override_reaches_every_consumer(airframe, monkeypatch):
    import contract_uav_core.contracts.preflight as preflight
    from contract_uav_core.core import AdaptiveDroneController
    seen = []
    original = preflight.check_telemetry
    monkeypatch.setattr(preflight, 'check_telemetry',
                        lambda telemetry, inputs, frame=None: (seen.append(frame), original(telemetry, inputs, frame))[1])
    ctrl = AdaptiveDroneController(dt=DT, airframe=airframe, hover_thrust=0.728)
    assert ctrl.hover_thrust == 0.728
    limits = (0.12, 1.0) if airframe else (0.0, 1.0)
    for tier in ctrl.controller_switcher.controllers.values():
        assert (tier.hover_thrust, tier.min_thrust, tier.max_thrust) == (0.728,) + limits
    assert (ctrl.cbf_filter.hover_thrust, ctrl.cbf_filter.min_thrust, ctrl.cbf_filter.max_thrust) == (0.728,) + limits
    telemetry = GOOD if airframe else dict(GOOD, battery_voltage=12.4)
    assert ctrl.pre_flight_check(telemetry, {'target_position': TARGET, 'waypoints': [TARGET]})[0]
    if airframe:
        assert seen[-1].hover_thrust == 0.728 and seen[-1].provenance['hover_thrust'].status == 'override'
    else:
        assert seen[-1] is None
    ctrl.start_mission()
    raw = {'gps': {'position': TARGET, 'velocity': np.zeros(3), 'valid': True, 'satellites': 12, 'hdop': 0.8},
           'imu': {'attitude': np.zeros(3), 'rates': np.zeros(3), 'valid': True, 'calibrated': True,
                   'temperature': 25.0}}
    logging.disable(logging.WARNING)
    try:
        ctrl.control_step(raw)
    finally:
        logging.disable(logging.NOTSET)
    assert ctrl.ekf._hover_thrust == 0.728                 # the estimator's command inverse


def test_without_an_override_the_airframe_or_the_default_is_used():
    from contract_uav_core.core import AdaptiveDroneController
    assert AdaptiveDroneController(dt=DT).hover_thrust == 0.5
    assert AdaptiveDroneController(dt=DT, airframe='x500_sitl').hover_thrust == 0.6
    assert AdaptiveDroneController(dt=DT, airframe='dexi').hover_thrust == 0.22


@pytest.mark.parametrize('airframe, value, fragment', [
    (None, 0.0, '(0, 1]'), (None, 1.5, '(0, 1]'), (None, float('nan'), '(0, 1]'),
    ('x500_sitl', 0.1, '[0.12, 1.0]'), ('dexi', 0.6, '[0.025, 0.5]')])
def test_an_invalid_value_is_refused_naming_the_range(airframe, value, fragment):
    from contract_uav_core.core import AdaptiveDroneController
    with pytest.raises(ValueError) as info:
        AdaptiveDroneController(dt=DT, airframe=airframe, hover_thrust=value)
    assert fragment in str(info.value)


def fly_forced_tier(tier, core_hover, plant_hover=0.728, seconds=30.0, adapt_hover=True):
    """The core (x500_sitl, hover_thrust=core_hover, adapt_hover) with `tier` forced, 5 m hover on the
    x500 plant whose hover thrust is plant_hover. Returns the true z per step, the learned vertical
    bias and the hover thrust in use at the end."""
    from contract_uav_core.config.airframe import load_airframe
    from contract_uav_core.core import AdaptiveDroneController
    from contract_uav_core.interfaces import AttitudeThrustCommand
    from contract_uav_core.sim.quadrotor import QuadrotorParams, QuadrotorPlant
    x500 = load_airframe('x500_sitl')
    logging.disable(logging.WARNING)
    try:
        ctrl = AdaptiveDroneController(dt=DT, airframe='x500_sitl', hover_thrust=core_hover,
                                       adapt_hover=adapt_hover)
        assert ctrl.pre_flight_check(GOOD, {'target_position': TARGET, 'waypoints': [TARGET]})[0]
        ctrl.start_mission()
        switcher = ctrl.controller_switcher
        switcher.last_switch_time = -10.0
        switcher.switch_to(tier, 0.0, 'test: force')
        switcher.switch_to = lambda *a, **kw: False
        ctrl.command_hover(TARGET)
        plant = QuadrotorPlant(QuadrotorParams.from_airframe(x500.with_overrides(hover_thrust=plant_hover)),
                               position=TARGET)
        rng = np.random.default_rng(5)
        state, z = plant.state, []
        for _ in range(int(round(seconds / DT))):
            raw = {'gps': {'position': state.position + rng.normal(0, 0.01, 3),
                           'velocity': state.velocity + rng.normal(0, 0.01, 3),
                           'valid': True, 'satellites': 12, 'hdop': 0.8},
                   'imu': {'attitude': state.attitude + rng.normal(0, 0.001, 3),
                           'rates': state.rates + rng.normal(0, 0.001, 3),
                           'valid': True, 'calibrated': True, 'temperature': 25.0},
                   'battery': {'voltage': 15.6}, 'motors': {'temperature': 30.0}}
            control, _ = ctrl.control_step(raw)
            state = plant.step(AttitudeThrustCommand.from_legacy(control), DT)
            z.append(state.position[2])
    finally:
        logging.disable(logging.NOTSET)
    return np.array(z), float(ctrl.ekf.get_status()['command_bias'][2]), ctrl.get_status()['hover_thrust']


@pytest.mark.parametrize('tier, low', [('PID', 1.33), ('MPC', 2.55), ('Hinf', 2.13)])
def test_each_tier_holds_5_m_when_told_the_plants_hover_thrust(tier, low):
    """T6b closed loop: plant hover 0.728. Told 0.728, each tier holds 5 m within 0.05 m over the last
    10 s. Told 0.60 without the adaptation (adapt_hover=False) it sits `low` m low (+-0.1 m): the
    estimator learns the error (+2.09 m/s^2) but nothing feeds it to the tiers, and no integrator
    removes it (module docstring)."""
    z, bias, hover = fly_forced_tier(tier, 0.728, adapt_hover=False)
    assert np.max(np.abs(z[-500:] + 5.0)) < 0.05 and abs(bias) < 0.1 and hover == 0.728
    z, bias, hover = fly_forced_tier(tier, 0.60, adapt_hover=False)
    assert np.mean(z[-500:]) + 5.0 == pytest.approx(low, abs=0.1)
    assert bias == pytest.approx((0.728 / 0.6 - 1.0) * 9.81, abs=0.1) and hover == 0.6


@pytest.mark.parametrize('tier', ['PID', 'MPC', 'Hinf'])
def test_each_tier_converges_to_5_m_when_the_hover_thrust_is_learned_in_flight(tier):
    """W4-06b (B-1): plant hover 0.728, the core told the file's 0.60, adapt_hover on (the default).
    The hover thrust in use converges on the plant's (0.728 +- 0.01) and every tier holds 5.00 m
    +- 0.3 over the last 10 s (OBSERVED: within 0.007 / 0.014 / 0.012 m for PID / MPC / H-inf, and
    within 0.3 m from 8.3 / 10.9 / 10.4 s on); the learned bias is then near 0 (0.000), since the
    estimator's bias shifts with each change of the hover thrust (set_hover_thrust)."""
    z, bias, hover = fly_forced_tier(tier, 0.60)
    assert hover == pytest.approx(0.728, abs=0.01)
    assert np.max(np.abs(z[-500:] + 5.0)) < 0.3
    assert abs(bias) < 0.2


NODE_RUN = r'''
import json, sys, types
CHILD = sys.argv[2]
overrides = json.loads(sys.argv[3])
head = CHILD.split("node = node_module.ContractControllerNode()")[0]
head = head.replace('OVERRIDES = {"use_horizon_planner": False}', 'OVERRIDES = ' + repr(dict(overrides, use_horizon_planner=False)))
head = head.replace("    def info(self, *a, **k): pass", "    def info(self, *a, **k): LOG.append(str(a[0]) if a else '')")
exec("LOG = []\n" + head)
node = node_module.ContractControllerNode()
tiers = node.ctrl.controller_switcher.controllers.values()
print(json.dumps({"hover": node.ctrl.hover_thrust, "tiers": [t.hover_thrust for t in tiers],
                  "airframe": node.ctrl.airframe.name if node.ctrl.airframe else None,
                  "params": [node.get_parameter("airframe").value, node.get_parameter("hover_thrust").value],
                  "logged": [line for line in LOG if line.startswith("Hover thrust used")]}))
'''


@pytest.mark.parametrize('overrides, hover, airframe, says', [
    ({}, 0.5, None, 'default'), ({'airframe': 'x500_sitl'}, 0.6, 'x500_sitl', 'airframe x500_sitl'),
    ({'airframe': 'x500_sitl', 'hover_thrust': 0.728}, 0.728, 'x500_sitl', 'override')])
def test_the_ros_node_parameters_reach_the_core(overrides, hover, airframe, says, tmp_path, run_python):
    """The node declares airframe ('') and hover_thrust (0.0), passes both to the core and logs the
    hover thrust used. Run with the stub ROS modules of tests/ros/test_node_control_step.py."""
    import importlib.util
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location('_node_test', root / 'tests' / 'ros' / 'test_node_control_step.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    proc = run_python(['-c', NODE_RUN, str(module.NODE_PACKAGE_DIR), module.CHILD, json.dumps(overrides)],
                      cwd=tmp_path, timeout=300)
    assert proc.returncode == 0, proc.stderr[-3000:]
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    assert info['hover'] == hover and info['tiers'] == [hover] * 3 and info['airframe'] == airframe
    expected = [overrides.get('airframe', ''), overrides.get('hover_thrust', 0.0)]
    assert info['params'] == expected
    assert len(info['logged']) == 1 and f'{hover:.3f}' in info['logged'][0] and says in info['logged'][0]
