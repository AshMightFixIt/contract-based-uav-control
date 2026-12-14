"""
Airframe files: schema, validation and loader (W4-04, P0a.10).

The files are config/airframes/<name>.yaml, installed with the package. The
reference plant (sim/quadrotor.py) can be built from one, and the control tiers
take one as an option (control/base.py: hover thrust and thrust limits); the
core passes one through (AdaptiveDroneController(airframe=...), W4-06); the
legacy scripts do not.

Airframe.with_overrides(hover_thrust=...) (W4-06, T6b) returns a new validated
Airframe with that value replaced in code, e.g. the x500 SITL's measured 0.728
instead of the file's MPC_THR_HOVER 0.60; its provenance entry then has status
OVERRIDE ('override') and a note naming the file's value. Files cannot use that
status: the schema and the loader are unchanged.

    from contract_uav_core.config.airframe import load_airframe
    x500 = load_airframe('x500_sitl')
    x500.hover_thrust                  # 0.6
    x500.provenance['hover_thrust']    # Param(value=0.6, unit='norm', status='px4_airframe', ...)

File layout: top-level keys schema_version (2), name, description,
px4 {version, airframe, airframe_url}, three sections of numbers:
vehicle, battery (PX4- or model-sourced) and plant (reference-plant parameters,
which have no PX4 source), and the section unavailable. Every number is an entry
{value, unit, status, source} with optional note and param (the PX4 parameter):

- status is one of STATUSES. px4_airframe and px4_param_default need param and
  a source URL; model_sdf needs a source URL; datasheet (a component datasheet
  value that no PX4 parameter holds, e.g. the 4.2 V full charge of a LiPo cell)
  is allowed outside the plant section; assumed is allowed, and required, in the
  plant section only; unknown means value null.
- value is null exactly when status is unknown, and only for fields the schema
  marks nullable. assumed, datasheet and unknown need a note (why, and the effect).
- unit must equal the schema's unit; the value must have the schema's type and
  lie in its range. Unknown, duplicate and non-string keys are errors.

unavailable (P1.3) lists the contract variables that have no PX4 source on this
airframe, e.g. motor_temperature: name -> {status: unavailable, note}, with an
optional param (the nearest PX4 quantity, if any). The core has no reading for
them, so a contract on one must not be checked against a made-up value (A-F11).
An empty mapping ({}) means every contract variable has a source.

Derived: Airframe.battery_pack_voltage_range is (n_cells * v_empty_cell,
n_cells * v_full_cell) in V, rounded to the mV (P1.3).

Schema versions: 1 is the batch-2 format (W4-04). 2 (W4-05, P1.3) adds the
required battery.v_full_cell and the top-level section unavailable, and the
status datasheet. A version-1 file is rejected with a message that names the
missing keys and points to config/airframes/x500_sitl.yaml as an example.

load_airframe returns a frozen Airframe; any violation raises AirframeError
naming the file and the key.
"""

import math
import re
from collections import namedtuple
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Optional, Tuple, Union

import yaml

SCHEMA_VERSION = 2
# What version 2 added to version 1 (section, key); section None = top level.
_ADDED_IN_V2 = (('battery', 'v_full_cell'), (None, 'unavailable'))
_EXAMPLE_FILE = 'config/airframes/x500_sitl.yaml'
STATUSES = ('px4_airframe', 'px4_param_default', 'model_sdf', 'assumed', 'unknown', 'datasheet')
_PX4_STATUSES = ('px4_airframe', 'px4_param_default')
_SOURCED_STATUSES = _PX4_STATUSES + ('model_sdf',)
_NOTE_STATUSES = ('assumed', 'unknown', 'datasheet')
_SOURCE_PREFIX = 'https://raw.githubusercontent.com/'
UNAVAILABLE = 'unavailable'   # the status of every entry in the unavailable section
OVERRIDE = 'override'         # the status of a value replaced in code (Airframe.with_overrides); not in files
_VARIABLE_NAME = re.compile(r'[a-z][a-z0-9_]*\Z')

AIRFRAME_DIR = Path(__file__).resolve().parent / 'airframes'

# attribute -> (section, key in the file, unit, type, min, max, nullable)
FieldSpec = namedtuple('FieldSpec', 'section key unit kind lo hi nullable')
FIELDS = MappingProxyType({
    # vehicle: PX4 parameters and the Gazebo model
    'mass': FieldSpec('vehicle', 'mass', 'kg', float, 0.05, 50.0, True),
    'hover_thrust': FieldSpec('vehicle', 'hover_thrust', 'norm', float, 0.01, 1.0, False),
    'max_thrust': FieldSpec('vehicle', 'max_thrust', 'norm', float, 0.01, 1.0, False),
    'min_thrust': FieldSpec('vehicle', 'min_thrust', 'norm', float, 0.0, 1.0, False),
    'motor_constant': FieldSpec('vehicle', 'motor_constant', 'N s^2/rad^2', float, 1e-9, 1e-2, True),
    'max_rot_velocity': FieldSpec('vehicle', 'max_rot_velocity', 'rad/s', float, 1.0, 1e5, True),
    'moment_constant': FieldSpec('vehicle', 'moment_constant', 'm', float, 0.0, 1.0, True),
    # battery: PX4 BAT1_* parameters (voltages per cell)
    'battery_n_cells': FieldSpec('battery', 'n_cells', 'cells', int, 1, 16, False),
    'battery_v_empty_cell': FieldSpec('battery', 'v_empty_cell', 'V', float, 2.5, 4.5, False),
    'battery_v_charged_cell': FieldSpec('battery', 'v_charged_cell', 'V', float, 2.5, 4.5, False),
    'battery_capacity': FieldSpec('battery', 'capacity', 'mAh', float, 1.0, 100000.0, True),
    # plant: reference-plant parameters, always assumed
    'attitude_time_constant': FieldSpec('plant', 'attitude_time_constant', 's', float, 0.01, 2.0, False),
    'drag_coefficient': FieldSpec('plant', 'drag_coefficient', 'kg/m', float, 0.0, 10.0, False),
    # battery, added in P1.3: full-charge voltage per cell (the top of the pack voltage range)
    'battery_v_full_cell': FieldSpec('battery', 'v_full_cell', 'V', float, 2.5, 4.5, False),
})
SECTIONS = ('vehicle', 'battery', 'plant')
_TOP_KEYS = ('schema_version', 'name', 'description', 'px4') + SECTIONS + ('unavailable',)
_PX4_KEYS = ('version', 'airframe', 'airframe_url')
_ENTRY_REQUIRED = ('value', 'unit', 'status', 'source')
_ENTRY_OPTIONAL = ('note', 'param')
_UNAVAILABLE_REQUIRED = ('status', 'note')
_UNAVAILABLE_OPTIONAL = ('param',)


class AirframeError(ValueError):
    """An airframe file that does not match the schema."""


@dataclass(frozen=True)
class Param:
    """One number of an airframe file with its provenance."""
    value: Optional[Union[float, int]]
    unit: str
    status: str
    source: Optional[str]
    note: Optional[str] = None
    param: Optional[str] = None


@dataclass(frozen=True)
class Airframe:
    """A validated airframe. None marks an unknown value; provenance maps each field to its Param.

    Added in P1.3 (after provenance, so the earlier fields keep their order):
    battery_v_full_cell (V per cell), and unavailable: the contract variables
    with no PX4 source on this airframe, name -> note (read-only).
    """
    name: str
    description: str
    px4_version: str
    px4_airframe: str
    px4_airframe_url: str
    mass: Optional[float]
    hover_thrust: float
    max_thrust: float
    min_thrust: float
    motor_constant: Optional[float]
    max_rot_velocity: Optional[float]
    moment_constant: Optional[float]
    battery_n_cells: int
    battery_v_empty_cell: float
    battery_v_charged_cell: float
    battery_capacity: Optional[float]
    attitude_time_constant: float
    drag_coefficient: float
    provenance: Mapping[str, Param]
    battery_v_full_cell: float
    unavailable: Mapping[str, str]

    def with_overrides(self, *, hover_thrust: Optional[float] = None) -> 'Airframe':
        """A new validated Airframe with the given values replaced (W4-06, T6b); this one is unchanged.

        hover_thrust: normalised, within [min_thrust, max_thrust] of this airframe (and the schema's
        range for the field), else AirframeError naming the range. Its provenance entry keeps the
        unit, PX4 parameter and source, with status OVERRIDE and a note naming the replaced value.
        None (the default) leaves it as it is.
        """
        if hover_thrust is None:
            return self
        spec, old = FIELDS['hover_thrust'], self.provenance['hover_thrust']
        where = f"{self.name}: with_overrides(hover_thrust={hover_thrust!r})"
        if isinstance(hover_thrust, bool) or not isinstance(hover_thrust, (int, float)):
            raise AirframeError(f"{where}: expected a number in {spec.unit}")
        value = float(hover_thrust)
        low, high = max(self.min_thrust, spec.lo), min(self.max_thrust, spec.hi)
        if not (math.isfinite(value) and low <= value <= high):
            raise AirframeError(f"{where}: must be within [{low}, {high}] (min_thrust {self.min_thrust} "
                                f"<= hover_thrust <= max_thrust {self.max_thrust})")
        note = (f"override: {value} set in code (Airframe.with_overrides), replacing the file's {old.value} "
                f"({old.status}" + (f", {old.param}" if old.param else "") + ")")
        provenance = dict(self.provenance)
        provenance['hover_thrust'] = Param(value=value, unit=old.unit, status=OVERRIDE, source=old.source,
                                           note=note, param=old.param)
        return replace(self, hover_thrust=value, provenance=MappingProxyType(provenance))

    @property
    def battery_pack_voltage_range(self) -> Tuple[float, float]:
        """(empty, full) pack voltage in V: n_cells times v_empty_cell and v_full_cell, to the mV."""
        return (round(self.battery_n_cells * self.battery_v_empty_cell, 3),
                round(self.battery_n_cells * self.battery_v_full_cell, 3))


def available_airframes() -> Tuple[str, ...]:
    """Names of the packaged airframe files."""
    return tuple(sorted(p.stem for p in AIRFRAME_DIR.glob('*.yaml')))


def airframe_path(name: str) -> Path:
    """Path of the packaged airframe file <name>.yaml."""
    names = available_airframes()
    if name not in names:
        raise AirframeError(f"unknown airframe {name!r}; available: {', '.join(names) or 'none'}")
    return AIRFRAME_DIR / f'{name}.yaml'


def load_airframe(name: str) -> Airframe:
    """Load and validate a packaged airframe by name, e.g. 'x500_sitl' or 'dexi'."""
    airframe = load_airframe_file(airframe_path(name))
    if airframe.name != name:
        raise AirframeError(f"{name}.yaml: name: {airframe.name!r} does not match the file name")
    return airframe


def load_airframe_file(path: Union[str, Path]) -> Airframe:
    """Load and validate an airframe file from any path."""
    path = Path(path)
    try:
        with open(path, encoding='utf-8') as f:
            data = yaml.load(f, Loader=_UniqueKeyLoader)
    except (yaml.YAMLError, AirframeError) as exc:
        raise AirframeError(f"{path.name}: not a valid airframe file: {exc}") from None
    return parse_airframe(data, origin=path.name)


def parse_airframe(data: Any, origin: str = '<data>') -> Airframe:
    """Validate a parsed airframe file (a mapping) and return the Airframe."""
    def fail(where, message):
        raise AirframeError(f"{origin}: {where}: {message}")

    if isinstance(data, dict) and type(data.get('schema_version')) is int and data['schema_version'] == 1:
        fail('schema_version', _version_1_message(data))
    _check_keys(data, _TOP_KEYS, (), 'top level', fail)
    if type(data['schema_version']) is not int or data['schema_version'] != SCHEMA_VERSION:
        fail('schema_version', f"expected {SCHEMA_VERSION}, got {data['schema_version']!r}")
    for key in ('name', 'description'):
        _check_text(data[key], key, fail)
    _check_keys(data['px4'], _PX4_KEYS, (), 'px4', fail)
    for key in _PX4_KEYS:
        _check_text(data['px4'][key], f'px4.{key}', fail)
    if not data['px4']['airframe_url'].startswith(_SOURCE_PREFIX):
        fail('px4.airframe_url', f"expected a URL starting with {_SOURCE_PREFIX}")

    values, provenance = {}, {}
    for section in SECTIONS:
        keys = tuple(spec.key for spec in FIELDS.values() if spec.section == section)
        _check_keys(data[section], keys, (), section, fail)
    for attr, spec in FIELDS.items():
        where = f'{spec.section}.{spec.key}'
        param = _parse_entry(data[spec.section][spec.key], spec, where, fail)
        values[attr] = param.value
        provenance[attr] = param

    if not values['min_thrust'] <= values['hover_thrust'] <= values['max_thrust']:
        fail('vehicle', f"need min_thrust <= hover_thrust <= max_thrust, got {values['min_thrust']}, "
                        f"{values['hover_thrust']}, {values['max_thrust']}")
    if not values['battery_v_empty_cell'] < values['battery_v_charged_cell']:
        fail('battery', f"need v_empty_cell < v_charged_cell, got {values['battery_v_empty_cell']} "
                        f"and {values['battery_v_charged_cell']}")
    if not values['battery_v_charged_cell'] <= values['battery_v_full_cell']:
        fail('battery', f"need v_charged_cell <= v_full_cell, got {values['battery_v_charged_cell']} "
                        f"and {values['battery_v_full_cell']}")

    unavailable = _parse_unavailable(data['unavailable'], fail)

    return Airframe(
        name=data['name'], description=data['description'],
        px4_version=data['px4']['version'], px4_airframe=data['px4']['airframe'],
        px4_airframe_url=data['px4']['airframe_url'],
        provenance=MappingProxyType(provenance), unavailable=MappingProxyType(unavailable), **values)


def _version_1_message(data) -> str:
    """Why a version-1 file is rejected, naming the keys it lacks."""
    def present(section, key):
        holder = data if section is None else data.get(section)
        return isinstance(holder, dict) and key in holder
    names = [key + ' (top-level section)' if section is None else f'{section}.{key}'
             for section, key in _ADDED_IN_V2]
    missing = [name for (section, key), name in zip(_ADDED_IN_V2, names) if not present(section, key)]
    return (f"version 1 is the airframe format before P1.3; version {SCHEMA_VERSION} also requires "
            f"{' and '.join(names)}; missing here: {', '.join(missing) or 'none'}. Add them and set "
            f"schema_version: {SCHEMA_VERSION}; see {_EXAMPLE_FILE} for an example")


def _parse_unavailable(section, fail) -> dict:
    """The unavailable section: contract variable -> note."""
    if not isinstance(section, dict):
        fail('unavailable', f"expected a mapping (use {{}} for none), got {type(section).__name__}")
    notes = {}
    for name, entry in section.items():
        where = f'unavailable.{name}'
        if not isinstance(name, str) or not _VARIABLE_NAME.match(name):
            fail(where, "a contract variable name is lower case letters, digits and underscores")
        _check_keys(entry, _UNAVAILABLE_REQUIRED, _UNAVAILABLE_OPTIONAL, where, fail)
        if entry['status'] != UNAVAILABLE:
            fail(f'{where}.status', f"expected {UNAVAILABLE!r}, got {entry['status']!r}")
        _check_text(entry['note'], f'{where}.note', fail)
        if 'param' in entry:
            _check_text(entry['param'], f'{where}.param', fail)
        notes[name] = entry['note']
    return notes


def _parse_entry(entry, spec, where, fail) -> Param:
    _check_keys(entry, _ENTRY_REQUIRED, _ENTRY_OPTIONAL, where, fail)
    status, value, unit = entry['status'], entry['value'], entry['unit']
    source, note, param = entry['source'], entry.get('note'), entry.get('param')

    if status not in STATUSES:
        fail(f'{where}.status', f"{status!r} is not one of {', '.join(STATUSES)}")
    if spec.section == 'plant' and status != 'assumed':
        fail(f'{where}.status', "plant parameters have no PX4 source and must be 'assumed'")
    if spec.section != 'plant' and status == 'assumed':
        fail(f'{where}.status', "'assumed' is allowed only in the plant section")
    if unit != spec.unit:
        fail(f'{where}.unit', f"expected {spec.unit!r}, got {unit!r}")
    for key, text in (('note', note), ('param', param), ('source', source)):
        if text is not None and (not isinstance(text, str) or not text.strip()):
            fail(f'{where}.{key}', f"expected a non-empty string or null, got {text!r}")
    if status in _NOTE_STATUSES and note is None:
        fail(f'{where}.note', f"a note is required when status is {status!r}")
    if status in _PX4_STATUSES and param is None:
        fail(f'{where}.param', f"the PX4 parameter name is required when status is {status!r}")
    if status in _SOURCED_STATUSES and (source is None or not source.startswith(_SOURCE_PREFIX)):
        fail(f'{where}.source', f"status {status!r} needs a source URL starting with {_SOURCE_PREFIX}")

    if value is None:
        if status != 'unknown':
            fail(f'{where}.value', f"null is allowed only with status 'unknown', not {status!r}")
        if not spec.nullable:
            fail(f'{where}.value', "this field may not be unknown (null)")
    else:
        if status == 'unknown':
            fail(f'{where}.value', f"status 'unknown' needs value null, got {value!r}")
        value = _check_number(value, spec, f'{where}.value', fail)
    return Param(value=value, unit=unit, status=status, source=source, note=note, param=param)


def _check_number(value, spec, where, fail):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail(where, f"expected a number in {spec.unit}, got {type(value).__name__} {value!r}")
    if spec.kind is int and not isinstance(value, int):
        fail(where, f"expected an integer, got {value!r}")
    value = spec.kind(value)
    if not math.isfinite(value) or not spec.lo <= value <= spec.hi:
        fail(where, f"{value!r} {spec.unit} is outside [{spec.lo}, {spec.hi}]")
    return value


def _check_keys(mapping, required, optional, where, fail):
    if not isinstance(mapping, dict):
        fail(where, f"expected a mapping, got {type(mapping).__name__}")
    missing = [k for k in required if k not in mapping]
    unknown = [k for k in mapping if k not in required and k not in optional]
    if missing:
        fail(where, f"missing key(s): {', '.join(map(str, missing))}")
    if unknown:
        fail(where, f"unknown key(s): {', '.join(map(str, unknown))}")


def _check_text(value, where, fail):
    if not isinstance(value, str) or not value.strip():
        fail(where, f"expected a non-empty string, got {value!r}")


class _UniqueKeyLoader(yaml.SafeLoader):
    """yaml.SafeLoader that rejects duplicate and non-string keys (instead of keeping the last
    duplicate, or failing with a bare TypeError on an unhashable key)."""


def _construct_unique_mapping(loader, node, deep=False):
    loader.flatten_mapping(node)
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=True)  # deep: a list key is built in full
        if not isinstance(key, str):  # e.g. a number, null, or an unhashable list or mapping
            raise AirframeError(f"key {key!r} on line {key_node.start_mark.line + 1} is not a string")
        if key in seen:
            raise AirframeError(f"duplicate key {key!r} on line {key_node.start_mark.line + 1}")
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping)
