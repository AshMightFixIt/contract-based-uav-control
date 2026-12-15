"""
Control Barrier Function (CBF) Safety Filter
Integrates with hierarchical contract system for runtime assurance

Based on CBF theory: ensures system stays within safe set S

RuntimeMonitor, which was also in this module, is in safety/runtime_monitor.py.

W4-06 (T5; A-R3, K06 behaviour): the filter acts only through what PX4 and the
plants receive, the attitude setpoint and the collective thrust, and it knows
the flight phase and the airframe's thrust model:
- Altitude: rules on the NED vertical acceleration demand, turned into thrust
  with the airframe's hover thrust and limits (frames.accel_to_thrust), never
  above its maximum thrust. A second-order barrier keeps the vehicle above the
  floor (altitude_max, 2 m above the ground) and below the ceiling
  (altitude_min, 50 m): a_z <= lambda^2 h - 2 lambda v_z with h the height above
  the floor, and the mirror rule for the ceiling. It used to set fixed thrusts
  (0.95 below 0.5 m, +0.1 to +0.4 below 2 m), which assumed hover 0.5 and asked
  more than the DEXI's maximum of 0.5.
- The floor rule is off in the phases where the vehicle is meant to be near the
  ground: 'idle' and 'landed' (on the ground), 'takeoff' (it climbs through
  the band) and 'land' (it descends to touchdown). There it commanded climb
  thrust on the ground (0.95) and stopped every landing at 2 m. The ground is
  ground_z (set_ground_z; the supervisor's ground, default the NED origin).
- Speed: above velocity_max the vertical demand may not add to the vertical
  speed, and the commanded attitude loses the horizontal acceleration along the
  velocity that adds to the speed (braking and sideways stay; W4-06b, NIT-1: it
  levelled the attitude, no braking either). It used to
  cap the thrust at 0.5, below the x500's hover, so the vehicle sank.
- Tilt: the commanded tilt sqrt(roll^2 + pitch^2) is limited to tilt_max with
  its direction kept, and a measured tilt beyond tilt_max commands level. It
  used to halve the torques, which no plant and not PX4 receive.
- Spin (body rates): there is no rule. The attitude-and-thrust interface has no
  rate command (PX4 limits the rates itself, MC_ROLLRATE_MAX and so on), so the
  old rule, which replaced the torques, had no effect; the rates barrier is
  still evaluated and reported (evaluate_safety).
The torques in the control dict are passed through unchanged. A real
optimisation (K15) is later.
"""

import math

import numpy as np
from typing import Dict, Tuple, Optional
import logging

from ..frames import DEFAULT_HOVER_THRUST, GRAVITY, accel_to_thrust

logger = logging.getLogger(__name__)


class CBFSafetyFilter:
    """
    Control Barrier Function safety filter for UAV

    Safety constraints:
    1. Altitude bounds: z ∈ [-50, -2] (2m to 50m above ground), floor off near the ground's phases
    2. Velocity limits: ||v|| ≤ 15 m/s
    3. Tilt limits: |roll|, |pitch| ≤ 30°
    4. Rate limits: |p|, |q|, |r| ≤ 3 rad/s (evaluated and reported only)

    CBF formulation:
    h(x) ≥ 0  → x is safe
    ḣ(x) + α·h(x) ≥ 0  → x remains safe (second order for the altitude:
    ḧ + 2λ ḣ + λ² h ≥ 0, ḧ set by the thrust)

    If nominal control violates CBF, filter finds minimal modification
    """

    # Flight phases (FlightMode values) in which the vehicle is meant to be at or near the
    # ground: the altitude floor does not apply (W4-06, T5)
    GROUND_PHASES = frozenset({'idle', 'takeoff', 'land', 'landed', 'land_blind'})
    # The open-loop landing (the core's phase 'land_blind', W4-06b, review R-06 SF-1): no vertical
    # rule at all (floor, ceiling, the speed rule's vertical part). Its thrust is measured, not
    # derived from the estimate, and the estimate it would act on is dead reckoning: with a 33 %
    # hover error an estimated 14.9 m/s descent made the speed rule replace the landing thrust with
    # the hover thrust 0.77 m up, the vehicle climbed, and the timed LANDED cut the thrust 2.35 m up
    # (6.88 m/s at the ground). The attitude rules (tilt, the speed rule's horizontal part) stay.
    VERTICAL_FREE_PHASES = frozenset({'land_blind'})
    # On the ground (IDLE, LANDED) the command is passed unchanged (thrust 0): no rule acts there
    # (W4-06b, review R-06 SF-2). The ceiling and speed rules read the estimate, which without GPS can
    # run away on the ground: they turned the thrust 0 into min_thrust 0.12 on 1400 LANDED steps,
    # and an estimated 15 m/s descent into the hover thrust.
    PASS_PHASES = frozenset({'idle', 'landed'})

    def __init__(self, airframe=None):
        """airframe: optional; anything with hover_thrust, min_thrust and max_thrust (a
        config.airframe.Airframe; W4-06, T6). None: hover 0.5, thrust limits [0, 1]."""
        # Collective thrust model, as the tiers have it (control/base.py)
        if airframe is None:
            self.hover_thrust, self.min_thrust, self.max_thrust = DEFAULT_HOVER_THRUST, 0.0, 1.0
        else:
            self.hover_thrust = float(airframe.hover_thrust)
            self.min_thrust = float(airframe.min_thrust)
            self.max_thrust = float(airframe.max_thrust)

        # Safety bounds (NED; the altitude bounds are relative to ground_z)
        self.altitude_min = -50.0  # meters (NED frame, so negative): the ceiling
        self.altitude_max = -2.0   # meters: the floor
        self.velocity_max = 15.0   # m/s
        self.tilt_max = 0.524      # radians (30°)
        self.rate_max = 3.0        # rad/s

        # CBF class-K function parameter (aggressiveness)
        self.alpha = 1.0
        # Second-order altitude barrier: rate lambda (1/s), so a_z <= lambda^2 h - 2 lambda v_z
        # (critically damped approach to the bound)
        self.altitude_rate = 1.0

        # Safety margin (buffer from hard limits)
        self.margin = 0.1

        # The flight phase (a FlightMode value, set_flight_phase; None: airborne, as before W4-06)
        # and the ground's z (set_ground_z)
        self.phase: Optional[str] = None
        self.ground_z = 0.0

        # Intervention tracking
        self.intervention_count = 0
        self.last_intervention_time = 0.0
        self.last_rules: Tuple[str, ...] = ()

        logger.info("CBF Safety Filter initialized")
        logger.info(f"  Altitude: [{self.altitude_min:.1f}, {self.altitude_max:.1f}] m")
        logger.info(f"  Velocity: ≤{self.velocity_max:.1f} m/s")
        logger.info(f"  Tilt: ≤{np.degrees(self.tilt_max):.1f}°")

    def set_flight_phase(self, phase: Optional[str]):
        """The supervisor's flight phase (FlightMode value: 'idle', 'takeoff', 'track', 'hover',
        'land', 'landed', 'emergency'; or 'land_blind', the open-loop landing), or None (airborne).
        The core sets it every step."""
        self.phase = None if phase is None else str(phase)

    def set_hover_thrust(self, hover_thrust: float):
        """The hover thrust of the thrust model (W4-06b: the core's in-flight hover adaptation
        keeps it equal to the tiers'). A value outside (0, max_thrust] raises ValueError."""
        hover = float(hover_thrust)
        if not (math.isfinite(hover) and 0.0 < hover <= self.max_thrust):
            raise ValueError(f"hover thrust {hover_thrust!r} outside (0, {self.max_thrust}]")
        self.hover_thrust = hover

    def set_ground_z(self, ground_z: float):
        """The ground's NED z (m): the altitude bounds are heights above it."""
        self.ground_z = float(ground_z)

    def barrier_altitude(self, z: float) -> float:
        """
        Altitude barrier function
        h(z) = (z - z_min)(z_max - z), z relative to the ground
        Safe when h(z) > 0
        """
        z = z - self.ground_z
        return (z - self.altitude_min) * (self.altitude_max - z)

    def barrier_velocity(self, velocity: np.ndarray) -> float:
        """
        Velocity barrier function
        h(v) = v_max^2 - ||v||^2
        Safe when h(v) > 0
        """
        v_norm_sq = np.dot(velocity, velocity)
        return self.velocity_max**2 - v_norm_sq

    def barrier_tilt(self, roll: float, pitch: float) -> float:
        """
        Tilt barrier function
        h(φ,θ) = tilt_max^2 - (φ^2 + θ^2)
        Safe when h > 0
        """
        return self.tilt_max**2 - (roll**2 + pitch**2)

    def barrier_rates(self, rates: np.ndarray) -> float:
        """
        Angular rate barrier function
        h(ω) = rate_max^2 - ||ω||^2
        Safe when h > 0
        """
        rate_norm_sq = np.dot(rates, rates)
        return self.rate_max**2 - rate_norm_sq

    def evaluate_safety(self, state: Dict[str, np.ndarray]) -> Tuple[bool, Dict[str, float]]:
        """
        Evaluate all barrier functions
        Returns: (is_safe, barrier_values)
        """
        position = state['position']
        velocity = state['velocity']
        attitude = state['attitude']
        rates = state['rates']

        barriers = {
            'altitude': self.barrier_altitude(position[2]),
            'velocity': self.barrier_velocity(velocity),
            'tilt': self.barrier_tilt(attitude[0], attitude[1]),
            'rates': self.barrier_rates(rates)
        }

        # Safe if ALL barriers are positive
        is_safe = all(h > 0 for h in barriers.values())

        return is_safe, barriers

    def filter_control(self,
                      state: Dict[str, np.ndarray],
                      nominal_control: Dict[str, float],
                      timestamp: float) -> Tuple[Dict[str, float], bool]:
        """
        Apply CBF safety filter to nominal control

        Returns: (safe_control, intervention_occurred). The intervention flag is True when a
        rule changed the thrust or the attitude setpoint (last_rules names them).
        """
        safe_control, rules = self.compute_safe_control(state, nominal_control)
        self.last_rules = rules
        if not rules:
            return nominal_control, False

        logger.warning(f"CBF INTERVENTION at t={timestamp:.2f}s: {', '.join(rules)}")
        self.intervention_count += 1
        self.last_intervention_time = timestamp
        return safe_control, True

    def floor_applies(self) -> bool:
        """The altitude floor applies in every phase except GROUND_PHASES."""
        return self.phase not in self.GROUND_PHASES

    def vertical_accel(self, thrust: float) -> float:
        """The NED vertical acceleration a level vehicle gets from this thrust (the inverse of
        frames.accel_to_thrust): g (1 - thrust / hover_thrust)."""
        return GRAVITY * (1.0 - float(thrust) / self.hover_thrust)

    def compute_safe_control(self,
                            state: Dict[str, np.ndarray],
                            nominal_control: Dict[str, float]) -> Tuple[Dict[str, float], Tuple[str, ...]]:
        """
        The minimally modified control and the names of the rules that changed it.

        1. Altitude floor (not in GROUND_PHASES) and ceiling: bounds on the vertical acceleration
           demand, a_z <= lambda^2 h - 2 lambda v_z above the floor, a_z >= -(lambda^2 h' + 2 lambda
           v_z) below the ceiling (h, h' >= 0 inside), as thrust through the airframe's model.
        2. Speed above velocity_max: the vertical demand may not add to the vertical speed, and the
           commanded attitude's horizontal acceleration loses its part along the horizontal velocity
           when that part adds to the speed (W4-06b, NIT-1: it levelled the attitude, which also
           took away braking); braking and sideways stay.
        3. Tilt: the commanded tilt limited to tilt_max (direction kept); level if the measured
           tilt exceeds it.
        The thrust is never above max_thrust. Torques and rates are passed through.
        In PASS_PHASES (on the ground) the command is returned unchanged and no rule acts.
        """
        safe_control = dict(nominal_control)
        rules = []
        if self.phase in self.PASS_PHASES:
            return safe_control, ()
        z = float(state['position'][2]) - self.ground_z
        velocity = np.asarray(state['velocity'], dtype=float)
        vz = float(velocity[2])

        thrust = float(nominal_control.get('thrust', self.hover_thrust))
        a_nominal = self.vertical_accel(thrust)
        a_low, a_high = -math.inf, math.inf          # bounds on the NED vertical acceleration
        lam = self.altitude_rate

        # 1. Altitude floor (height above it: altitude_max - z >= 0) and ceiling (z - altitude_min);
        # no vertical rule in VERTICAL_FREE_PHASES
        vertical = self.phase not in self.VERTICAL_FREE_PHASES
        if vertical and self.floor_applies():
            h = self.altitude_max - z
            a_high = min(a_high, lam * lam * h - 2.0 * lam * vz)
        if vertical:
            h = z - self.altitude_min
            a_low = max(a_low, -(lam * lam * h) - 2.0 * lam * vz)

        a_altitude = min(max(a_nominal, a_low), a_high) if a_low <= a_high else a_high

        # 2. Speed: do not add to the vertical speed (and, in 3., to the horizontal one)
        speed = float(np.linalg.norm(velocity))
        over_speed = speed >= self.velocity_max - self.margin
        if over_speed and vertical:
            if vz < 0.0:
                a_low = max(a_low, 0.0)              # climbing: no more upward acceleration
            elif vz > 0.0:
                a_high = min(a_high, 0.0)            # descending: no more downward acceleration

        a_safe = min(max(a_nominal, a_low), a_high) if a_low <= a_high else a_high
        if a_safe != a_nominal:
            thrust = float(accel_to_thrust(a_safe, self.hover_thrust, self.min_thrust, self.max_thrust))
            rules.append('altitude' if a_safe == a_altitude else 'velocity_vertical')
        if thrust > self.max_thrust:
            thrust = self.max_thrust
            rules.append('max_thrust')
        if thrust != float(nominal_control.get('thrust', thrust)):
            safe_control['thrust'] = thrust

        # 3. The speed rule's horizontal part, then the tilt: limit the commanded attitude (what PX4
        # receives); level if already beyond
        attitude = state['attitude']
        if 'desired_attitude' in nominal_control:
            desired = np.array(nominal_control['desired_attitude'], dtype=float)
            if over_speed and self._remove_acceleration_along(desired, velocity):
                rules.append('velocity')
            measured_tilt = math.hypot(float(attitude[0]), float(attitude[1]))
            tilt = math.hypot(desired[0], desired[1])
            if measured_tilt > self.tilt_max:
                if tilt > 0.0:
                    desired[0] = desired[1] = 0.0
                    rules.append('tilt')
            elif tilt > self.tilt_max:
                desired[0] *= self.tilt_max / tilt
                desired[1] *= self.tilt_max / tilt
                rules.append('tilt')
            if not np.array_equal(desired, nominal_control['desired_attitude']):
                safe_control['desired_attitude'] = desired

        return safe_control, tuple(dict.fromkeys(rules))

    @staticmethod
    def _remove_acceleration_along(desired: np.ndarray, velocity: np.ndarray) -> bool:
        """The speed rule's horizontal part (W4-06b, NIT-1), in place on desired [roll, pitch, yaw]:
        the horizontal acceleration it commands (the inverse of frames.accel_to_attitude: forward
        -pitch g, right roll g, in the frame of its yaw) loses its component along the horizontal
        velocity when that component adds to the speed. True if it changed."""
        horizontal = math.hypot(float(velocity[0]), float(velocity[1]))
        if horizontal < 1e-6:
            return False
        un, ue = float(velocity[0]) / horizontal, float(velocity[1]) / horizontal
        cy, sy = math.cos(float(desired[2])), math.sin(float(desired[2]))
        forward, right = -float(desired[1]) * GRAVITY, float(desired[0]) * GRAVITY
        north, east = cy * forward - sy * right, sy * forward + cy * right
        along = north * un + east * ue
        if along <= 1e-9:                            # braking, across, or none (rounding aside)
            return False
        north, east = north - along * un, east - along * ue
        forward, right = cy * north + sy * east, -sy * north + cy * east
        desired[0], desired[1] = right / GRAVITY, -forward / GRAVITY
        return True

    def get_statistics(self) -> Dict[str, any]:
        """Get CBF filter statistics"""
        return {
            'intervention_count': self.intervention_count,
            'last_intervention_time': self.last_intervention_time
        }


# Example usage
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=" * 60)
    print("CBF Safety Filter Test")
    print("=" * 60)

    # Create CBF filter
    cbf = CBFSafetyFilter()

    # Test 1: Safe state
    print("\n[TEST 1] Safe state")
    safe_state = {
        'position': np.array([0.0, 0.0, -5.0]),
        'velocity': np.array([1.0, 0.0, 0.0]),
        'attitude': np.array([0.1, 0.05, 0.0]),
        'rates': np.array([0.1, 0.05, 0.0])
    }

    is_safe, barriers = cbf.evaluate_safety(safe_state)
    print(f"Safe: {is_safe}")
    print(f"Barriers: {barriers}")

    nominal_control = {'thrust': 0.5, 'torques': np.array([0.1, 0.1, 0.0]),
                       'desired_attitude': np.array([0.1, 0.05, 0.0])}
    safe_control, intervention = cbf.filter_control(safe_state, nominal_control, 0.0)
    print(f"Intervention: {intervention}")

    # Test 2: Unsafe altitude
    print("\n[TEST 2] Too low altitude, descending")
    unsafe_state = {
        'position': np.array([0.0, 0.0, -1.5]),  # Too low!
        'velocity': np.array([0.0, 0.0, 1.0]),
        'attitude': np.array([0.1, 0.05, 0.0]),
        'rates': np.array([0.1, 0.05, 0.0])
    }

    is_safe, barriers = cbf.evaluate_safety(unsafe_state)
    print(f"Safe: {is_safe}")
    print(f"Barriers: {barriers}")

    safe_control, intervention = cbf.filter_control(unsafe_state, nominal_control, 1.0)
    print(f"Intervention: {intervention} ({cbf.last_rules})")
    print(f"Modified control: {safe_control}")

    # Test 3: Excessive tilt
    print("\n[TEST 3] Excessive tilt")
    tilted_state = {
        'position': np.array([0.0, 0.0, -5.0]),
        'velocity': np.array([2.0, 1.0, 0.0]),
        'attitude': np.array([0.6, 0.5, 0.0]),  # ~35° tilt - unsafe!
        'rates': np.array([0.5, 0.4, 0.0])
    }

    is_safe, barriers = cbf.evaluate_safety(tilted_state)
    print(f"Safe: {is_safe}")
    print(f"Barriers: {barriers}")

    safe_control, intervention = cbf.filter_control(tilted_state, nominal_control, 2.0)
    print(f"Intervention: {intervention} ({cbf.last_rules})")
    print(f"Modified control: {safe_control}")

    print("\n" + "=" * 60)
    print("[OK] CBF Safety Filter Test Complete")
    print("=" * 60)
