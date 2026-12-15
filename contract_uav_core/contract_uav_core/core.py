"""
Adaptive Drone Control System with Hierarchical Contract Composition

Pipeline: Sensors -> EKF -> [Horizon Planner] -> Supervisor -> [PID | MPC | H-inf] -> CBF Filter -> Actuators

Three-tier graduated degradation:
  PID  (wind <= 3 m/s)  —  efficient, nominal conditions
  MPC  (wind <= 15 m/s) —  optimal, moderate to strong conditions
  H-inf (wind > 15 m/s, dual sensor failure) — robust, emergency only

Key Innovation:
- BEFORE FLIGHT: Verify mission feasibility via contract composition
- DURING FLIGHT: Horizon planner predicts safety margins, triggers re-planning
  Supervisor manages flight modes, CBF filter enforces hard safety constraints
"""

import math
from dataclasses import dataclass

import numpy as np
from typing import Dict, Tuple, Optional, List
import logging
import time

from .contracts.monitor import HierarchicalContractMonitor
from .contracts.spec import ContractStatus
from .contracts.preflight import ControllerPreflightMixin, resolve_airframe
from .estimation.ekf import ContractAwareEKF
from .estimation.command import commanded_acceleration
from .control.switcher import ControllerSwitcher
from .control.supervisor import FlightModeSupervisor, FlightMode
from .safety.cbf import CBFSafetyFilter
from .safety.runtime_monitor import RuntimeMonitor
from .conditions import ConditionsMixin
from .switching_policy import SwitchingPolicyMixin
from .telemetry import TelemetryMixin
from .interfaces import SwitchPriority
from .frames import DEFAULT_HOVER_THRUST, GRAVITY
# The horizon planner needs no Pacti at run time since W4-09 (it reads config/contracts.json),
# so it is imported unconditionally (W4-06, T9: the ImportError fallback and its "Pacti not
# available" message were stale)
from .planning.integrated_planner import IntegratedPlanner
from .planning.horizon_planner import PlannerConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ThrustLimits:
    """The thrust model of the tiers and the safety filter without an airframe file (T6b): a hover
    thrust within the legacy limits [0, 1]."""
    hover_thrust: float
    min_thrust: float = 0.0
    max_thrust: float = 1.0

    @classmethod
    def with_hover(cls, hover_thrust: float) -> 'ThrustLimits':
        """The legacy limits [0, 1] with this hover thrust, which must lie in (0, 1] (ValueError)."""
        if isinstance(hover_thrust, bool) or not isinstance(hover_thrust, (int, float)) \
                or not (math.isfinite(hover_thrust) and 0.0 < hover_thrust <= 1.0):
            raise ValueError(f"hover_thrust must be a number in (0, 1] without an airframe (thrust "
                             f"limits [0, 1]), got {hover_thrust!r}")
        return cls(float(hover_thrust))


# The largest tilt any tier commands: the MPC's arctan(max_lateral_accel / g) (control/mpc.py)
MAX_TIER_TILT = math.atan2(3.0, GRAVITY)


def airframe_speed_limit(airframe, max_tilt: float = MAX_TIER_TILT) -> Optional[Tuple[float, float, float]]:
    """The estimator's speed envelope without GPS velocity, (x, y, z) m/s, for an airframe (W4-06,
    the W4-08 handoff; ContractAwareEKF no_gps_speed_limit), or None (the estimator's default
    3, 3, 2 m/s, from the legacy scripts' plant) without an airframe or when its mass or drag
    coefficient is unknown or zero.

    The terminal speeds of the airframe's plant model (sim/quadrotor.py: drag k |v| v) under what
    the tiers can command: horizontally at the largest tier tilt, sqrt(m g tan(tilt) / k);
    vertically the faster of a full-thrust climb, sqrt(m g (max / hover - 1) / k), and a
    minimum-thrust descent, sqrt(m g (1 - min / hover) / k). x500_sitl: 11.1, 11.1, 18.0 m/s.
    """
    if airframe is None:
        return None
    mass, drag = getattr(airframe, 'mass', None), getattr(airframe, 'drag_coefficient', None)
    if not mass or not drag:
        return None
    hover = float(airframe.hover_thrust)
    horizontal = math.sqrt(mass * GRAVITY * math.tan(max_tilt) / drag)
    climb = math.sqrt(mass * GRAVITY * max(float(airframe.max_thrust) / hover - 1.0, 0.0) / drag)
    sink = math.sqrt(mass * GRAVITY * max(1.0 - float(airframe.min_thrust) / hover, 0.0) / drag)
    return (horizontal, horizontal, max(climb, sink, 1e-3))


class AdaptiveDroneController(ControllerPreflightMixin, ConditionsMixin,
                              SwitchingPolicyMixin, TelemetryMixin):
    """
    Main adaptive control system with formal contract guarantees.

    Architecture:
        Sensors -> EKF -> Supervisor -> Controller -> CBF -> Actuators
                          (setpoint +   (PID or      (safety
                           ctrl pick)    H-inf)       filter)
    """

    # control_step(raw_sensors, t): bounds on the measured step, as multiples of the
    # nominal dt. The EKF predicts with the raw step clamped to [DT_MIN, DT_MAX] x dt;
    # a raw step above OVERRUN x dt counts as an overrun.
    DT_MIN_FACTOR = 0.5
    DT_MAX_FACTOR = 2.0
    OVERRUN_FACTOR = 1.5

    # The horizon planner reads a target more than 15 m away as lost tracking: it adds
    # (distance - 15) * 0.3 to its tracking error (planning/integrated_planner.py, _convert_state,
    # max_reasonable_distance), so any waypoint more than 31.7 m away put it over its 5 m safety
    # limit and into emergency. Since T4 its emergency switches to H-inf at once (EMERGENCY
    # priority), so a far waypoint turned a 10 m/s cruise into an H-inf one (W4-06). A far
    # waypoint is not lost tracking: the core shows the planner the setpoint's direction at this
    # range at most (_planner_target). The benchmarks' waypoints are at most 14.1 m apart.
    PLANNER_TARGET_RANGE = 15.0  # m, the planner's max_reasonable_distance

    # In-flight hover-thrust adaptation (W4-06b, B-1; adapt_hover). The estimator learns the
    # vertical acceleration its command model misses (command_bias z, NED, b). The model takes the
    # tiers' hover thrust h: a = g (1 - T / h). The vehicle's true hover thrust h_true gives
    # a = g (1 - T / h_true), so in steady hover (a = 0, T = h_true) b = 0 - g (1 - h_true / h),
    # that is b = (h_true / h - 1) g and
    #     h_true = h (1 + b / g).
    # The core moves the tiers' and the safety filter's hover thrust toward h (1 + b / g) and gives
    # the estimator the new value (ContractAwareEKF.set_hover_thrust, W4-08b H-3), which shifts b to
    # (g + b) h / h_new - g: the target h (1 + b / g) is unchanged by the move (h_new (1 + b' / g) =
    # h (1 + b / g)), so the loop converges on it and nothing is counted twice. PX4's hover-thrust
    # estimator (mc_hover_thrust_estimator) does the same from the vertical acceleration.
    # - Only in near-steady airborne flight with the height measured: TRACK, HOVER, or TAKEOFF once
    #   its ramp is done; the GPS contract met, the position trusted, the GPS height fused in this
    #   update, the estimator's bias_learned and its vertical bias learned in this very update
    #   (GPS velocity, |v_z| < 2 m/s, not landed), and |v_z| < HOVER_ADAPT_SPEED: the relation holds
    #   in hover, where T = h_true, and the bias is a 1 s average. (A thrust law other than the
    #   model's reads as a hover error wherever T is not the hover: the benchmarks' legacy plants,
    #   8 m/s^2 per unit of thrust instead of g / h and no tilt loss, move it 0.43-0.57.) Never on the
    #   ground, during the take-off ramp, without GPS, in LAND (near the ground's reaction) or the
    #   open-loop landing, or in EMERGENCY.
    # - Rate: at most HOVER_ADAPT_RATE x the configured value per second (x500: 0.03 /s, so the
    #   SITL's 0.60 -> 0.728 takes about 4 s). The bias it follows is a 1 s observer, noisy step to
    #   step; the limit keeps the thrust change smooth for the vertical loop (a tier's steady
    #   height offset is 10-20 m per unit of hover error: 0.3-0.6 m/s of drift at this rate) and
    #   bounds what noise or a gust can do in a second.
    # - Bounds: within HOVER_ADAPT_RANGE of the configured value, (1 -+ 0.5) x, the hover error the
    #   estimator itself is built to learn (BIAS_LIMIT_Z = 0.5 g); a larger one is a wrong
    #   configuration, not a battery sag or a payload, and must not be learned from a ground contact
    #   or a stuck rotor. And within the airframe's [min_thrust, max_thrust] (PX4's MPC_THR_MIN /
    #   MPC_THR_MAX), which the tiers require of a hover thrust.
    HOVER_ADAPT_RATE = 0.05     # x the configured hover thrust, per second
    HOVER_ADAPT_RANGE = 0.5     # the adapted value stays within (1 -+ this) x the configured one
    HOVER_ADAPT_SPEED = 0.5     # m/s: |v_z| below which the vertical flight counts as near-steady

    def __init__(self, dt: float = 0.02, use_horizon_planner: bool = True,
                 flight_log_len: Optional[int] = None, *,
                 airframe=None, hover_thrust: Optional[float] = None,
                 gust_limit: Optional[float] = None, on_ground: bool = False,
                 estimator_mode: str = 'fusion', adapt_hover: bool = True):
        """
        airframe (W4-06, T6): None (default: hover thrust 0.5, thrust limits [0, 1], as before),
            a packaged airframe's name ('x500_sitl', 'dexi') or a config.airframe.Airframe. It goes
            to the three tiers (through the switcher), the safety filter, the estimator's command
            inverse (with the active tier's hover and maximum thrust) and its speed envelope
            without GPS (airframe_speed_limit), and pre_flight_check as its default airframe.
        hover_thrust (T6b): None (default) uses the airframe's hover thrust, or 0.5 without one.
            A value overrides it everywhere the hover is used: the three tiers, the safety filter,
            the estimator's command inverse (through the tiers), the effort normalisation of the
            switching signals, and pre-flight (the airframe given to it carries the override,
            Airframe.with_overrides). It must lie within the airframe's [min_thrust, max_thrust]
            (without one, (0, 1]), else ValueError (AirframeError with an airframe) naming the range.
            For the x500 in PX4 SITL: 0.60 is PX4's MPC_THR_HOVER, a SITL run measured 0.728.
        gust_limit: the estimator's unseen-gust limit in m/s (ContractAwareEKF gust_limit;
            None: its default, 6 m/s). Set it from the airframe and site.
        on_ground (T1): start on the ground in IDLE (thrust 0; command_takeoff to fly). False
            (default): start in the air, as before.
        estimator_mode (T7): ContractAwareEKF's mode, 'fusion' (default: fuse GPS and IMU) or
            'passthrough' (PX4's own estimate, as the ROS node gets it).
        An untrusted position (the estimator's position_trusted) counts as a GPS loss for the
        supervisor and the switching policy (T7): HOVER with H-inf at EMERGENCY priority, and the
        T2 time limit.
        adapt_hover (W4-06b, B-1): True (default) learns the vehicle's hover thrust in flight
            (HOVER_ADAPT_*), so the configured one (hover_thrust, the airframe's, or 0.5) is only
            the starting guess; get_status()['hover_thrust'] is the value in use. False keeps the
            configured value for the whole flight, as before.
        hover_thrust attribute: the configured value; the tiers', the filter's and the estimator's
            follow the adaptation.
        """
        self.dt = dt
        self.time = 0.0

        # The airframe (T6), resolved once, with the hover-thrust override (T6b): the tiers, the
        # safety filter and pre-flight use it. thrust_model: what the tiers and the filter are
        # built with (the airframe, ThrustLimits for an override without one, or None: 0.5, [0, 1])
        self.airframe = resolve_airframe(airframe)
        self.thrust_model = self.airframe
        if hover_thrust is not None:
            if self.airframe is not None:
                self.airframe = self.thrust_model = self.airframe.with_overrides(hover_thrust=hover_thrust)
            else:
                self.thrust_model = ThrustLimits.with_hover(hover_thrust)
        self.hover_thrust = DEFAULT_HOVER_THRUST if self.thrust_model is None else float(self.thrust_model.hover_thrust)
        logger.info(f"Hover thrust {self.hover_thrust}"
                    + (" (override)" if hover_thrust is not None else
                       f" (airframe {self.airframe.name})" if self.airframe is not None else " (default)"))

        # Step timing, reported in the telemetry dict under 'timing' (see control_step)
        self.step_count = 0
        self.overrun_count = 0
        self.nonincreasing_count = 0
        self.last_dt_raw = None
        self.last_dt_clamped = None
        self._last_t = None

        # Contract monitor
        logger.info("Initializing Contract Monitor...")
        self.contract_monitor = HierarchicalContractMonitor()
        self.contract_monitor.define_contracts()

        # State estimation
        logger.info("Initializing Contract-Aware EKF...")
        ekf_options = {}
        if gust_limit is not None:
            ekf_options['gust_limit'] = gust_limit
        speed_limit = airframe_speed_limit(self.airframe)
        if speed_limit is not None:
            ekf_options['no_gps_speed_limit'] = speed_limit
        self.ekf = ContractAwareEKF(self.contract_monitor, mode=estimator_mode, **ekf_options)

        # Controller switcher (PID + MPC + H-inf), with the airframe's thrust model (T6)
        logger.info("Initializing Controller Switcher...")
        self.controller_switcher = ControllerSwitcher(dt, airframe=self.thrust_model)

        # Flight mode supervisor
        logger.info("Initializing Flight Mode Supervisor...")
        self.supervisor = FlightModeSupervisor(dt, on_ground=on_ground)
        self._last_mode = self.supervisor.get_mode()

        # CBF safety filter
        logger.info("Initializing CBF Safety Filter...")
        self.cbf_filter = CBFSafetyFilter(airframe=self.thrust_model)
        self.runtime_monitor = RuntimeMonitor()

        # Horizon planner (optional; contract bounds from config/contracts.json, no Pacti at run
        # time). PlannerConfig.dt is not passed: the planner never reads it (W4-06, T9).
        self.horizon_planner = None
        self.use_horizon_planner = bool(use_horizon_planner)
        if self.use_horizon_planner:
            logger.info("Initializing Horizon Planner...")
            planner_config = PlannerConfig(
                max_horizon=10,
                min_horizon=3,
                safety_limit=5.0,
                margin_threshold=1.0,
                replan_threshold=0.5
            )
            self.horizon_planner = IntegratedPlanner(planner_config)

        # Mission state
        self.mission_active = False
        self.mission_feasible = False
        self.current_target = np.array([0.0, 0.0, -5.0])

        # Wind estimation with low-pass filter (prevents noise from triggering emergency)
        self.wind_estimate_filtered = 0.0
        self.wind_filter_alpha = 0.15  # Moderate smoothing - responsive but stable

        # Multi-factor switching state: signal E's last tracking error (None: restart) and the last
        # thrust demand of a tier, for the effort signal (T3)
        self._prev_tracking_error = None
        self._last_thrust_demand = self.hover_thrust

        # In-flight hover adaptation (B-1): on or off, its bounds, whether it moved this step, and
        # the estimator's vertical learning time at the last step (learned in this update when it grows)
        self.adapt_hover = bool(adapt_hover)
        limits = self.thrust_model if self.thrust_model is not None else ThrustLimits(self.hover_thrust)
        self.hover_adapt_bounds = (
            max(float(limits.min_thrust), (1.0 - self.HOVER_ADAPT_RANGE) * self.hover_thrust, 1e-3),
            min(float(limits.max_thrust), (1.0 + self.HOVER_ADAPT_RANGE) * self.hover_thrust))
        self.hover_adapting = False
        self._vertical_learned_time = 0.0

        # Data logging. flight_log_len: None keeps every step (a list), N > 0 the
        # newest N (a deque), 0 none (telemetry.py; W4-07, A-R4)
        self.flight_log = self._new_flight_log(flight_log_len)

        logger.info("Adaptive Drone Controller initialized")

    def pre_flight_check(self, initial_conditions: Dict[str, float], mission: Dict[str, any], *,
                         airframe=None) -> Tuple[bool, str]:
        """contracts/preflight.py's pre_flight_check, with the core's airframe as the default
        (W4-06, T6): airframe=None checks against the airframe the core was built with."""
        return super().pre_flight_check(initial_conditions, mission,
                                        airframe=self.airframe if airframe is None else airframe)

    def update_sensors(self, raw_sensors: Dict[str, any]) -> Dict[str, np.ndarray]:
        """Process raw sensor data into measurements."""
        measurements = {}

        if 'gps' in raw_sensors and raw_sensors['gps']['valid']:
            measurements['gps_position'] = raw_sensors['gps']['position']
            measurements['gps_velocity'] = raw_sensors['gps']['velocity']

        if 'imu' in raw_sensors and raw_sensors['imu']['valid']:
            measurements['imu_attitude'] = raw_sensors['imu']['attitude']
            measurements['imu_rates'] = raw_sensors['imu']['rates']

        return measurements

    def control_step(self,
                    raw_sensors: Dict[str, any],
                    t: Optional[float] = None) -> Tuple[Dict[str, np.ndarray], Dict[str, any]]:
        """
        Main control loop step.

        Pipeline:
        1. Sensors -> measurements
        2. EKF update -> state estimate
        3. [HORIZON PLANNER] -> predictive safety margins, recommended controller
        4. Estimate conditions + check PID contract
        5. Supervisor -> setpoint + controller choice
        6. Controller -> nominal control
        7. CBF filter -> safe control
        8. Contract monitoring + logging

        Time, two modes:
        - t is None (the benchmark and demo scripts): the step runs at the accumulated
          self.time and the EKF predicts with the nominal self.dt; self.time += self.dt
          at the end. This is the unchanged legacy path.
        - t given (seconds, from the caller's clock; the ROS node passes the PX4
          timestamp): self.time = t for this step and is not advanced at the end.
          The raw step is t minus the previous t (the nominal dt on the first timed
          call). The EKF predicts with the raw step clamped to
          [DT_MIN_FACTOR, DT_MAX_FACTOR] x dt. A raw step above OVERRUN_FACTOR x dt
          counts in overrun_count. A non-increasing t (raw step <= 0: a repeated or
          older timestamp) counts in nonincreasing_count and is clamped like any
          other step, so the EKF still predicts DT_MIN_FACTOR x dt; self.time still
          follows t, so it can go backwards. A non-finite t raises ValueError.
          Only the EKF sees the measured step: the controllers, supervisor and
          switcher keep their nominal dt. Do not mix the two modes on one controller.
        The telemetry dict reports both modes under 'timing'.

        Returns: (control_output, telemetry)
        """
        if not self.mission_feasible:
            logger.error("Mission not feasible - cannot run control loop!")
            return {'thrust': 0.0, 'torques': np.zeros(3)}, {}

        # 0. Step time (see the docstring)
        if t is None:
            dt_raw = dt_predict = self.dt
        else:
            dt_raw, dt_predict = self._advance_clock(t)
        self.step_count += 1
        self.last_dt_raw = dt_raw
        self.last_dt_clamped = dt_predict

        # 1. Process sensors
        measurements = self.update_sensors(raw_sensors)

        # Capture wind sensor reading if available
        if 'wind' in raw_sensors:
            self.last_wind_sensor = raw_sensors['wind'].get('speed', 0.0)
        else:
            self.last_wind_sensor = None

        # 2. State estimation (predict + update), told the measured wind (W4-08b round 2, SF-3)
        # and, once the flight phases know the ground (T1), whether the vehicle is on it
        # (W4-08b round 2: PX4's vehicle_land_detected.landed); before that the estimator's
        # heuristic stands, which takes the NED origin for the ground
        if self.supervisor.ground_tracking:
            self.ekf.set_landed(self.supervisor.landed)
        self.ekf.set_wind(raw_sensors.get('wind'))
        self.ekf.predict(dt_predict)  # Propagate state forward (self.dt when t is None), with the last step's command (10b)
        state, estimation_ok = self.ekf.update(measurements, raw_sensors, self.time)
        state_dict = self.ekf.get_state()

        # 3. GPS availability from sensor contracts; an untrusted position counts as no GPS for
        # the switching policy (T7; the supervisor reads position_trusted from the status itself)
        gps_ok, imu_ok = self.ekf.check_sensor_contracts(self.time)
        position_ok = gps_ok and self.ekf.position_trusted

        # 4. Get current setpoint for condition estimation (before supervisor update)
        current_setpoint = self.supervisor.get_current_setpoint(state_dict, self.time)

        # 5. Estimate system conditions, with the last thrust demand of a tier (T3: it was a fixed 0.5)
        system_conditions = self.estimate_system_conditions(
            state_dict, current_setpoint, {'thrust': self._last_thrust_demand, 'torques': np.zeros(3)}
        )

        # 6. [NEW] Horizon Planner - predictive contract cascade
        planner_info = {}
        planner_emergency = False
        planner_controller = None

        on_the_ground = self.supervisor.on_the_ground()
        if self.use_horizon_planner and self.horizon_planner and not on_the_ground:
            # Build environment state for planner
            env = {
                'wind_speed': system_conditions['wind_speed'],
                'gps_satellites': raw_sensors.get('gps', {}).get('satellites', 12),
                'gps_hdop': raw_sensors.get('gps', {}).get('hdop', 1.0),
                'battery_voltage': raw_sensors.get('battery', {}).get('voltage', 12.0),
            }

            # Update target from supervisor, at most PLANNER_TARGET_RANGE away (see there)
            target = self._planner_target(state_dict['position'],
                                          current_setpoint.get('position', self.current_target))

            # Run horizon planner
            planner_controller, planner_emergency, planner_info = self.horizon_planner.update(
                self.time, state_dict, env, target
            )

            # If planner says emergency, force H-inf
            if planner_emergency:
                logger.warning(f"Horizon planner: EMERGENCY MODE")

        # 7. Multi-factor contract-based switching: PID > MPC > H-inf (switching_policy.py)
        recommended = self._recommend_controller(
            system_conditions, position_ok, imu_ok, planner_emergency, planner_controller
        )

        # 8. Supervisor: get setpoint + controller choice; the estimator's status, with whether the
        # height is measured (W4-06b, B-2: the landing's touchdown needs it, not a trusted position)
        estimator_status = self.ekf.get_status()
        estimator_status['height_trusted'] = self._height_trusted(estimator_status)
        setpoint, controller_name = self.supervisor.update(
            state_dict, system_conditions, recommended, gps_ok, self.time,
            estimator_status=estimator_status
        )
        mode = self.supervisor.get_mode()
        on_the_ground = self.supervisor.on_the_ground()
        if mode == FlightMode.TAKEOFF and self._last_mode != FlightMode.TAKEOFF:
            # a take-off starts the tiers afresh (nothing wound up on the ground, A-F10)
            for tier in self.controller_switcher.controllers.values():
                tier.reset()
        self._last_mode = mode

        # 8a. In-flight hover adaptation (W4-06b, B-1), before any tier computes this step
        self._adapt_hover_thrust(state_dict, gps_ok, mode, estimator_status)

        # 8. Switch controller if needed. The supervisor's forced H-inf and the planner's
        # emergency switch at EMERGENCY priority, which skips the switcher's cooldown (W4-06,
        # P1.5, K14); everything else is NORMAL and waits for it.
        priority = self.supervisor.selection_priority
        if planner_emergency and controller_name == 'Hinf':
            priority = SwitchPriority.EMERGENCY
        current_controller = self.controller_switcher.get_active_controller()
        if controller_name != current_controller and not on_the_ground:
            switched = self.controller_switcher.switch_to(
                controller_name, self.time,
                f"Supervisor: {self.supervisor.get_mode().value} mode",
                priority=priority,
            )
            if switched:
                logger.warning(f"Switched from {current_controller} to {controller_name}")

        # 9. Compute nominal control. On the ground (IDLE, LANDED; T1) no tier runs: thrust 0,
        # level, the current heading. The open-loop landing after a take-off GPS loss gives the
        # thrust itself (setpoint 'thrust').
        if on_the_ground:
            nominal_control = self._idle_command(state_dict)
        else:
            nominal_control = self.controller_switcher.compute_control(state_dict, setpoint)
            if 'thrust' in setpoint:
                nominal_control['thrust'] = float(setpoint['thrust'])
        self._last_thrust_demand = (self.controller_switcher.controllers[
            self.controller_switcher.get_active_controller()].hover_thrust if on_the_ground
            else float(nominal_control['thrust']))

        # 10. CBF safety filter, told the flight phase and the ground (T5: no altitude floor near it;
        # W4-06b, SF-1: no vertical rule in the open-loop landing, 'land_blind')
        self.cbf_filter.set_flight_phase('land_blind' if self.supervisor.blind_landing is not None else mode.value)
        self.cbf_filter.set_ground_z(self.supervisor.ground_z)
        control, cbf_intervened = self.cbf_filter.filter_control(
            state_dict, nominal_control, self.time
        )
        self.supervisor.note_thrust(control['thrust'], state_dict['attitude'])

        # 10b. The command just sent, as the acceleration it produces, for the EKF's next
        # predict (W4-08b; estimation/command.py): after the CBF filter, with the hover
        # and maximum thrust of the tier that made it; a change of that hover thrust shifts the
        # learned vertical bias with it (round 2, H-3)
        # On the ground (T1) no command is fed: the estimator learns nothing from thrust 0 there
        tier = self.controller_switcher.controllers[self.controller_switcher.get_active_controller()]
        self.ekf.set_hover_thrust(tier.hover_thrust)
        if on_the_ground:
            self.ekf.set_command(None)
        else:
            self.ekf.set_command(commanded_acceleration(control, state_dict['attitude'], imu_ok,
                                                        tier.hover_thrust, tier.max_thrust))

        # 11.-14. Runtime monitors, contract monitoring and the flight log (telemetry.py)
        active_controller, flight_mode = self._record_step(
            raw_sensors, state_dict, setpoint, control, cbf_intervened, estimation_ok, planner_info,
            nominal_control=nominal_control
        )

        # 15. Telemetry
        telemetry = {
            'time': self.time,
            'active_controller': active_controller,
            'flight_mode': flight_mode,
            'cbf_intervened': cbf_intervened,
            'cbf_stats': self.cbf_filter.get_statistics(),
            'position': state_dict['position'],
            'velocity': state_dict['velocity'],
            'attitude': state_dict['attitude'],
            'setpoint': {
                'position': setpoint.get('position', np.zeros(3)),
                'velocity': setpoint.get('velocity', np.zeros(3)),
            },
            'contract_status': {
                'sensors': self.contract_monitor.get_contract_status('sensors'),
                'estimator': self.contract_monitor.get_contract_status('estimator'),
                'controller': self.contract_monitor.get_contract_status(f'controller_{active_controller}'),
                'actuators': self.contract_monitor.get_contract_status('actuators'),
            },
            # Horizon planner info (if available)
            'planner': {
                'active': self.use_horizon_planner,
                'emergency': planner_emergency,
                'safety_margin': planner_info.get('safety_margin', -1.0),
                'horizon': planner_info.get('horizon', 0),
                'plan_status': planner_info.get('plan_status', 'none'),
                'replanned': planner_info.get('replanned', False),
            },
            # Step timing (control_step's docstring)
            'timing': {
                'time_source': 'accumulated' if t is None else 'caller',
                'step_count': self.step_count,
                'overrun_count': self.overrun_count,
                'nonincreasing_count': self.nonincreasing_count,
                'dt_raw': dt_raw,
                'dt_clamped': dt_predict,
            },
        }

        if t is None:
            self.time += self.dt
        return control, telemetry

    @staticmethod
    def _idle_command(state: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """The command on the ground (IDLE, LANDED): thrust 0, level, the current heading."""
        return {'thrust': 0.0, 'torques': np.zeros(3),
                'desired_attitude': np.array([0.0, 0.0, float(state['attitude'][2])]),
                'desired_rates': np.zeros(3)}

    # The published height counts as measured only once it has glided back to the measurement within
    # this (W4-06b, B-2): the landing re-anchors on it and its touchdown detector reads it, and after an
    # outage the published height glides back at 2 m/s from the dead-reckoned one, up to 5 m off.
    HEIGHT_GLIDE_TOLERANCE = 0.3   # m, the supervisor's LAND_DETECT_HEIGHT

    def _height_trusted(self, status: Dict) -> bool:
        """Whether the height is measured on this step (W4-06b, B-2 a), whatever the horizontal
        position's eph: the GPS z position used in this update (fused, or reset to it); in
        pass-through PX4's epv (its z valid; P_zz is epv^2) within the estimator's
        POSITION_UNTRUSTED_EPV (3.5 m); and the published height's glide back to the measurement
        within HEIGHT_GLIDE_TOLERANCE."""
        used = set(status['fused'].get('gps_position', ())) | set(status['reset'].get('gps_position', ()))
        if 2 not in used or abs(float(status['glide_offset'][2])) > self.HEIGHT_GLIDE_TOLERANCE:
            return False
        if self.ekf.mode == 'passthrough':
            return float(status['epv']) <= self.ekf.POSITION_UNTRUSTED_EPV
        return True

    def current_hover_thrust(self) -> float:
        """The hover thrust in use: the active tier's (all three are kept equal by the adaptation)."""
        return float(self.controller_switcher.controllers[
            self.controller_switcher.get_active_controller()].hover_thrust)

    def _adapt_hover_thrust(self, state: Dict[str, np.ndarray], gps_ok: bool, mode: FlightMode,
                            status: Dict) -> bool:
        """One step of the in-flight hover adaptation (HOVER_ADAPT_*); True if it ran this step."""
        learned_time = float(status['bias_learned_time'][1])
        learned_now = learned_time > self._vertical_learned_time
        self._vertical_learned_time = learned_time
        self.hover_adapting = False
        steady = abs(float(state['velocity'][2])) < self.HOVER_ADAPT_SPEED
        supervisor = self.supervisor
        flying = (mode in (FlightMode.TRACK, FlightMode.HOVER)
                  or (mode == FlightMode.TAKEOFF and supervisor.takeoff_ramp_done() and not supervisor.landed))
        if not (self.adapt_hover and flying and supervisor.blind_landing is None and gps_ok
                and status['position_trusted'] and status['bias_learned'] and learned_now
                and 2 in status['fused'].get('gps_position', ()) and steady):
            return False
        hover = self.current_hover_thrust()
        target = hover * (1.0 + float(status['command_bias'][2]) / GRAVITY)
        step = self.HOVER_ADAPT_RATE * self.hover_thrust * self.dt
        low, high = self.hover_adapt_bounds
        new = min(max(hover + min(max(target - hover, -step), step), low), high)
        self.hover_adapting = True
        if new != hover:
            self.controller_switcher.set_hover_thrust(new)
            self.cbf_filter.set_hover_thrust(new)
            self.ekf.set_hover_thrust(new)
        return True

    def get_status(self) -> Dict:
        """The core's status (W4-06b): the supervisor's (mode, waypoints_reached, mission_complete,
        hover_reason, landed, ...) and the hover thrust: 'hover_thrust' the value in use (adapted in
        flight with adapt_hover), 'hover_thrust_configured' the starting value, 'adapt_hover' and
        'hover_adapting' (the adaptation ran on the last step)."""
        status = self.supervisor.get_status()
        status.update({'hover_thrust': self.current_hover_thrust(),
                       'hover_thrust_configured': self.hover_thrust,
                       'adapt_hover': self.adapt_hover,
                       'hover_adapting': self.hover_adapting})
        return status

    def _planner_target(self, position: np.ndarray, target: np.ndarray) -> np.ndarray:
        """The target the core shows the horizon planner: the setpoint, moved toward the vehicle so
        that it is at most PLANNER_TARGET_RANGE away (same direction)."""
        offset = np.asarray(target, dtype=float) - position
        distance = float(np.linalg.norm(offset))
        if distance <= self.PLANNER_TARGET_RANGE:
            return target
        return position + offset * (self.PLANNER_TARGET_RANGE / distance)

    def _advance_clock(self, t: float) -> Tuple[float, float]:
        """control_step with a caller time t: set self.time, count, return (raw, clamped) dt."""
        t = float(t)
        if not math.isfinite(t):
            raise ValueError(f"control_step: t must be a finite time in seconds, got {t!r}")
        dt_raw = self.dt if self._last_t is None else t - self._last_t
        if dt_raw > self.OVERRUN_FACTOR * self.dt:
            self.overrun_count += 1
        if dt_raw <= 0.0:
            self.nonincreasing_count += 1
        dt_clamped = min(max(dt_raw, self.DT_MIN_FACTOR * self.dt), self.DT_MAX_FACTOR * self.dt)
        self._last_t = t
        self.time = t
        return dt_raw, dt_clamped

    # --- Mission convenience methods ---

    def set_waypoint_mission(self, waypoints: List[np.ndarray]):
        """Load a waypoint mission into the supervisor."""
        self.supervisor.set_waypoints(waypoints)

    def command_hover(self, position: np.ndarray, yaw: float = 0.0):
        """Command hover at a specific position. From the ground (IDLE, LANDED) it lifts off
        without the take-off phase (FlightModeSupervisor.command_hover; W4-06b, NIT-4)."""
        self.supervisor.command_hover(position, yaw)

    def command_land(self):
        """Initiate controlled landing: down to touchdown, then LANDED (thrust 0)."""
        self.supervisor.command_land()

    def resume_mission(self) -> bool:
        """Back to the mission from HOVER at once (T2, K08); after a GPS-loss hover the supervisor
        also resumes on its own once the GPS has been good for RESUME_DWELL. False if there is
        nothing to resume."""
        return self.supervisor.resume_mission(self.time)

    def command_takeoff(self, altitude: Optional[float] = None) -> bool:
        """Take off from the ground (IDLE or LANDED) to `altitude` m (default 5 m) above it; then
        the loaded mission (TRACK), or HOVER there. False in any other phase. An altitude below the
        safety filter's floor (2 m above the ground) raises ValueError (W4-06b, NIT-5): the take-off
        would end in HOVER inside the floor's band, where the filter pushes up (0.60 -> 0.66 at 1 m)."""
        floor = -float(self.cbf_filter.altitude_max)
        if altitude is not None and float(altitude) < floor:
            raise ValueError(f"take-off altitude {altitude!r} m is below the safety filter's floor, "
                             f"{floor:g} m above the ground")
        return self.supervisor.command_takeoff(altitude)

    def command_emergency(self):
        """Trigger emergency mode."""
        self.supervisor.command_emergency()

    def start_mission(self):
        """Start the mission."""
        if not self.mission_feasible:
            logger.error("Cannot start mission - pre-flight check failed!")
            return False
        self.mission_active = True
        logger.info("Mission started")
        return True

    def stop_mission(self):
        """Stop the mission."""
        self.mission_active = False
        logger.info("Mission stopped")


# Test the complete system
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("\n" + "=" * 60)
    print("ADAPTIVE DRONE CONTROL SYSTEM TEST")
    print("=" * 60)

    controller = AdaptiveDroneController(dt=0.02)

    # Test 1: Pre-flight check with GOOD conditions
    print("\n" + "=" * 60)
    print("TEST 1: Pre-flight Check - NOMINAL CONDITIONS")
    print("=" * 60)

    good_conditions = {
        'gps_satellites': 12.0,
        'gps_hdop': 1.0,
        'imu_temperature': 25.0,
        'imu_calibrated': 1.0,
        'battery_voltage': 12.4,
        'motor_temperature': 25.0,
        'wind_speed': 1.5,
        'disturbance': 0.5,
    }

    mission = {
        'target_position': np.array([10.0, 5.0, -8.0]),
        'waypoints': [np.array([10.0, 5.0, -8.0])]
    }

    feasible, msg = controller.pre_flight_check(good_conditions, mission)
    print(f"\nResult: {msg}")
    print(f"Feasible: {feasible}\n")

    # Test 2: Simulate a few control steps
    if feasible:
        print("=" * 60)
        print("TEST 2: Simulating Flight")
        print("=" * 60)

        controller.start_mission()

        for i in range(5):
            raw_sensors = {
                'gps': {
                    'position': np.array([float(i) * 0.5, 0.0, -5.0]),
                    'velocity': np.array([0.1, 0.0, 0.0]),
                    'valid': True,
                    'satellites': 12,
                    'hdop': 1.0
                },
                'imu': {
                    'attitude': np.array([0.0, 0.0, 0.0]),
                    'rates': np.array([0.0, 0.0, 0.0]),
                    'valid': True,
                    'calibrated': True,
                    'temperature': 25.0
                },
                'battery': {'voltage': 12.4},
                'motors': {'temperature': 30.0}
            }

            control, telemetry = controller.control_step(raw_sensors)

            print(f"\nStep {i+1}:")
            print(f"  Position: {telemetry['position']}")
            print(f"  Controller: {telemetry['active_controller']}")
            print(f"  Flight Mode: {telemetry['flight_mode']}")
            print(f"  CBF Intervened: {telemetry['cbf_intervened']}")
            print(f"  Thrust: {control['thrust']:.3f}")

        controller.stop_mission()

    # Test 3: Pre-flight check with BAD conditions
    print("\n" + "=" * 60)
    print("TEST 3: Pre-flight Check - EXTREME CONDITIONS")
    print("=" * 60)

    bad_conditions = {
        'gps_satellites': 3.0,
        'gps_hdop': 6.0,
        'imu_temperature': 60.0,
        'imu_calibrated': 0.0,
        'battery_voltage': 10.5,
        'motor_temperature': 85.0,
        'wind_speed': 12.0,
        'disturbance': 8.0,
    }

    controller2 = AdaptiveDroneController(dt=0.02)
    feasible, msg = controller2.pre_flight_check(bad_conditions, mission)
    print(f"\nResult: {msg}")
    print(f"Feasible: {feasible}\n")

    print("=" * 60)
    print("SYSTEM TEST COMPLETE")
    print("=" * 60)
