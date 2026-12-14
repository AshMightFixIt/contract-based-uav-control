"""
Data types shared across the core (the interfaces frozen in W4-04, P0a.9).

Frame convention, as the code uses it:
- World frame NED: x north, y east, z down, in metres. Altitude above the start
  point is -z: the default target (0, 0, -5) in core.py is 5 m up, the
  supervisor lands by increasing z toward 0 and holds EMERGENCY at
  min(z - 2, -5), and the ROS node passes PX4's NED VehicleLocalPosition
  through unchanged (contract_uav_control/px4_conversions.py).
- Attitude: Euler angles [roll, pitch, yaw] in rad, ZYX order, body frame FRD
  (x forward, y right, z down), as in px4_conversions.py. Positive roll puts the
  right side down, positive pitch raises the nose, and positive yaw turns from
  north toward east.
- Thrust: normalised collective thrust in [0, 1]. Physically it pushes along
  body -z, i.e. up; the node sends thrust_body = [0, 0, -thrust] to PX4.
  Thrust above the airframe's hover thrust climbs.

Fixed in batch 3 (W4-05; the types themselves are unchanged):
- The tiers' altitude laws used to raise thrust above hover to *increase* z,
  i.e. to descend (K01). They are now physically signed and normalised by the
  hover thrust (frames.accel_to_thrust; P1.1, P1.2).
- The acceleration-to-tilt mapping used to ignore yaw (A-R2). It now rotates
  the demand by the setpoint's yaw (frames.accel_to_attitude; P1.2).

The raw sensor dict (control_step's raw_sensors, passed on to the estimator,
estimation/ekf.py, as ContractAwareEKF.update's `sensors`). Not a type: a plain
dict. The keys the estimator reads (W4-08 added the optional ones marked *):
- 'gps': dict
    position: shape (3,), NED, m. velocity: shape (3,), NED, m/s.
    valid: bool. False, or absent, means: use neither position nor velocity.
    satellites: int. hdop: float. Checked against the sensor contract
      (estimation/sensor_limits.py).
    * xy_valid, z_valid: bool, default True. The horizontal / vertical position
      may be used (PX4 vehicle_local_position's flags of the same names).
    * v_xy_valid, v_z_valid: bool, default True. The same for the velocity.
    * eph, epv: float, m. 1-sigma accuracy of the horizontal / vertical
      position (PX4 vehicle_local_position; eph is sqrt(var_N + var_E)).
    * evh, evv: float, m/s. The same for the velocity.
      In ContractAwareEKF(mode='passthrough'), where position and velocity are
      PX4's own estimate, they give its covariance (missing ones: the nominal
      measurement noise). In fusion mode they raise the GPS measurement noise to
      the reported accuracy (missing ones: the sensor contract's HDOP x UERE).
    * xy_reset_counter, z_reset_counter: number (W4-08b). PX4's reset counters
      (vehicle_local_position). In mode='passthrough' a change of one means PX4
      reset that channel of its estimate: the published position takes the new
      value at once (no glide) and the estimator records its own reset event
      (ContractAwareEKF.get_status(): xy_reset_counter / delta_xy,
      z_reset_counter / delta_z). PX4's delta_xy / delta_z are not read: the
      estimator's delta is the jump of the position it publishes.
- 'imu': dict
    attitude: shape (3,), [roll, pitch, yaw], rad. rates: shape (3,), rad/s.
    valid: bool. calibrated: bool. temperature: float, degrees C.
- * 'wind': dict, optional (W4-08b). The core passes it to
    ContractAwareEKF.set_wind every step. speed: m/s. direction: rad, the way the
    air moves, atan2(east, north), as the benchmarks write it (absent: 0).
    Absent, as the ROS node sends it today, it means no wind measurement: without
    GPS velocity the estimator then allows an unseen wind change of up to its gust
    limit (ContractAwareEKF.set_gust_limit, 6 m/s by default).
In mode='passthrough' a False z_valid (or valid) also means that the height is
the estimator's own: position_trusted then tests its epv (3.5 m). A valid
height does not make the position untrusted, whatever epv PX4 reports (an eph
above 5 m still does).
A missing 'gps' or 'imu' dict counts as invalid, a non-finite component is not
fused, and a False flag means "do not use": the estimator then fuses nothing
for that component (before W4-08 a missing measurement was fused as zeros).
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Mapping

import numpy as np


@dataclass(frozen=True, eq=False)
class AccelCommand:
    """One tier's command for one step: an acceleration demand plus yaw.

    accel and yaw are the command itself. The other four fields are the tier's
    legacy outputs, passed through unchanged: to_legacy_dict() rebuilds, with
    the same objects in the same key order, the dict that compute_control
    returned before this type existed. The CBF filter, the telemetry, the flight
    log and the ROS node consume that dict; the Smoothness and Effort metrics of
    the benchmarks read its torques (K16).

    accel: shape (3,), NED, m/s^2. The kinematic acceleration the tier's
        position law asks for, without gravity (zero means hold). x and y set
        the tilt (frames.accel_to_attitude, rotated by yaw) and are taken before
        the tilt limit. z is, in all three tiers since W4-05, the vertical
        demand that sets the thrust (frames.accel_to_thrust): the MPC's QP
        input, or the PID's or H-inf's altitude law (the H-inf's after its
        +-0.8 g limit).
    yaw: desired yaw in rad. The PID and MPC use the setpoint's yaw (current yaw
        if the setpoint has none); the H-inf holds the current yaw.
    thrust: legacy normalised collective thrust, frames.accel_to_thrust of
        accel[2] with the tier's hover thrust and limits.
    torques: legacy body torques [roll, pitch, yaw], from the tier's inner loop.
    desired_attitude: legacy [roll, pitch, yaw] setpoint in rad; the node turns
        it into the attitude setpoint quaternion it sends to PX4.
    desired_rates: legacy body-rate setpoint in rad/s (zeros for the H-inf).
    """
    accel: np.ndarray
    yaw: float
    thrust: float
    torques: np.ndarray
    desired_attitude: np.ndarray
    desired_rates: np.ndarray

    def to_legacy_dict(self) -> Dict[str, Any]:
        """The legacy control dict: thrust, torques, desired_attitude, desired_rates."""
        return {
            'thrust': self.thrust,
            'torques': self.torques,
            'desired_attitude': self.desired_attitude,
            'desired_rates': self.desired_rates,
        }


@dataclass(frozen=True, eq=False)
class AttitudeThrustCommand:
    """An attitude setpoint plus normalised collective thrust.

    What the ROS node sends to PX4 (VehicleAttitudeSetpoint: q_d from the
    attitude, thrust_body = [0, 0, -thrust]) and what the reference plant
    sim/quadrotor.py takes.

    attitude: shape (3,), [roll, pitch, yaw] in rad (ZYX, FRD body, NED world).
    thrust: normalised collective thrust; physically along body -z (up).
    """
    attitude: np.ndarray
    thrust: float

    @classmethod
    def from_legacy(cls, control: Mapping[str, Any]) -> 'AttitudeThrustCommand':
        """From a legacy control dict, read as the node reads it: desired_attitude and thrust."""
        return cls(attitude=np.asarray(control.get('desired_attitude', np.zeros(3)), dtype=float),
                   thrust=float(control.get('thrust', 0.0)))


class SwitchPriority(Enum):
    """Priority of a controller switch request (ControllerSwitcher.switch_to).

    Recorded in the switcher's switch_history. Semantics (W4-06, P1.5, K14):
    - NORMAL: refused within the switcher's cooldown (5 s) of the last switch.
    - EMERGENCY: skips the cooldown, so a safety switch is never blocked. The
      core uses it for the supervisor's forced H-infinity (EMERGENCY, LAND,
      HOVER without GPS or with an untrusted position) and for the horizon
      planner's emergency.
    Either priority restarts the cooldown.
    """
    NORMAL = "normal"
    EMERGENCY = "emergency"
