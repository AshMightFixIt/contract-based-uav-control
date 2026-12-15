"""
Flight Mode Supervisor
Manages mission-level flight modes and delegates control selection.

Does NOT compute control — generates setpoints and selects controller.
Supports three-tier controller selection: PID > MPC > H-inf.

Flight Modes (the phases of a whole flight, W4-06 T1):
- IDLE: on the ground before take-off (disarmed, or armed and waiting). The core
  sends thrust 0 and level attitude and runs no tier.
- TAKEOFF: climb from the ground to the take-off height (command_takeoff), the
  setpoint ramped at TAKEOFF_SPEED; it ends there once the estimator's bias is
  learned (bias_learned), at the height or settled near it (a hover-thrust error
  leaves an offset, W4-06b), then TRACK (a mission is loaded) or HOVER.
- TRACK: Follow waypoints using position setpoints
- HOVER: Hold position (e.g. after GPS loss or mission complete)
- LAND: descent to touchdown (command_land), then LANDED
- LANDED: on the ground after touchdown; thrust 0, as IDLE
- EMERGENCY: Immediate stabilization at safe altitude

Without on_ground=True or command_takeoff the supervisor starts in HOVER and a
mission starts TRACK at once: today's start in the air.

Back to the mission (T2, K08): a HOVER after a GPS loss resumes what it interrupted (TRACK) on
its own once the GPS has been good, with a trusted position, for RESUME_DWELL (auto_resume), and
resume_mission() resumes at once. A HOVER whose position estimate is untrusted for
UNTRUSTED_HOVER_LIMIT lands (PX4's failsafe lands at once without a position).

Landing without a measured height (W4-06b, B-2): the landing's touchdown needs a trusted height
(height_trusted: the core's, from the estimator), not a trusted horizontal position. Without one
(fusion without GPS) the landing is the open-loop one (BLIND_*): the thrust measured over the last
second with GPS, a predicted descent and a timed LANDED; when the height is measured again the
closed-loop landing and its touchdown detector take over. A GPS loss in TAKEOFF always lands open
loop.
A reset of the estimate (the estimator's reset counters, after a GPS outage) keeps the intended
setpoint: the setpoint is shifted by the jump and the shift returns to zero at
RESET_RETURN_SPEED_XY / _Z, so the vehicle flies back at a limited speed.

Mission status (get_status, K07): waypoints_reached counts the waypoints
confirmed reached (0 to N) and mission_complete is True only once the last one
is; a hover for any other reason (a GPS loss on the way, say) is not complete.

The ground (ground_z) is the estimated z where the take-off starts; without a
take-off it is the NED origin, as the legacy code assumed. landed is True in
IDLE and LANDED and during the take-off until the vehicle is LIFTOFF_HEIGHT
above the ground (the core passes it to the estimator's set_landed once the
supervisor has used a ground phase, ground_tracking).
"""

import math
from collections import deque

import numpy as np
from typing import Dict, Tuple, List, Optional
from enum import Enum
import logging

from ..contracts.envelope import emergency_wind_threshold
from ..frames import GRAVITY
from ..interfaces import SwitchPriority

logger = logging.getLogger(__name__)


class FlightMode(Enum):
    IDLE = "idle"
    TAKEOFF = "takeoff"
    TRACK = "track"
    HOVER = "hover"
    LAND = "land"
    LANDED = "landed"
    EMERGENCY = "emergency"


# The phases on the ground: the core sends thrust 0 and runs no tier
GROUND_MODES = (FlightMode.IDLE, FlightMode.LANDED)


class FlightModeSupervisor:
    """
    Higher-level layer managing mission logic.

    Generates setpoints and selects PID or H-inf based on
    flight mode, contract status, and sensor availability.
    """

    # After a GPS loss, the hover point is captured once the estimated speed is below this (m/s),
    # or after HOVER_BRAKE_TIME of braking at the latest: a tier whose integral pushes on (an H-inf
    # already active in the cruise keeps its drag compensation) would otherwise hold the speed above
    # it, and with the point following the vehicle nothing would ever unwind the integral (G1.6: a
    # creep at 0.7-1 m/s that never stopped). From 10 m/s the tiers' 0.22 rad tilt brakes in 4-5 s.
    HOVER_BRAKE_SPEED = 0.3
    HOVER_BRAKE_TIME = 5.0      # s
    # The hover reasons of a lost position: the GPS, or an untrusted estimate (T7); both resume (T2)
    POSITION_LOSS_REASONS = ('gps_loss', 'position_untrusted')

    # Take-off (T1). The setpoint climbs at TAKEOFF_SPEED from the ground to TAKEOFF_ALTITUDE (or
    # command_takeoff's altitude): at most 2 m/s, where the estimator learns its vertical bias
    # (W4-08b: VERTICAL_LEARN_SPEED; PX4's MPC_TKO_SPEED is 1.5 m/s), so it learns while climbing.
    # The take-off ends once the ramp is done, the vehicle is airborne and the estimator reports
    # bias_learned (until then dead reckoning cannot know a hover-thrust error), and then:
    # - at once within TAKEOFF_TOLERANCE of the height;
    # - or once the vertical speed has stayed below TAKEOFF_SETTLE_SPEED for TAKEOFF_SETTLE_TIME
    #   within TAKEOFF_BAND x the take-off altitude of the height (W4-06b, B-1): with a hover-thrust
    #   error the tiers hold a steady offset (they have no vertical integrator; 3.00, 4.35 and
    #   6.22 m instead of 5 m with 20, 10 and -18 % errors), so the 0.3 m test alone never ended
    #   the take-off and the mission never started. The core's in-flight hover adaptation
    #   (adapt_hover) then removes the offset in TRACK/HOVER;
    # - or at the latest TAKEOFF_TIMEOUT after the ramp, wherever it is.
    TAKEOFF_ALTITUDE = 5.0      # m above the ground
    TAKEOFF_SPEED = 1.0         # m/s
    TAKEOFF_TOLERANCE = 0.3     # m
    TAKEOFF_SETTLE_SPEED = 0.2  # m/s
    TAKEOFF_SETTLE_TIME = 1.0   # s
    TAKEOFF_BAND = 0.5          # x the take-off altitude: 2.5 m around a 5 m take-off height
    TAKEOFF_TIMEOUT = 10.0      # s after the ramp: twice the 5 m ramp, plenty for any tier to settle
    LIFTOFF_HEIGHT = 0.5        # m above the ground: airborne from here (the estimator's GROUND_CLEARANCE)

    # Landing (T1): the setpoint descends at LAND_SPEED, at LAND_CRAWL_SPEED in the last
    # LAND_CRAWL_HEIGHT (PX4: MPC_LAND_SPEED, MPC_LAND_CRWL), and on below the ground until touchdown
    # is detected, so the controller presses the vehicle down. (W4-06b: it stopped 0.5 m below the
    # ground; the tiers have no vertical integrator, so with a hover-thrust error not yet learned
    # they hold the vehicle above their setpoint, by up to 2.6 m at 21 % (T6b), and a landing whose
    # GPS came back mid-way hung 1.26 m up for good with plant 0.60 / core 0.728.) Touchdown: within
    # LAND_DETECT_HEIGHT of the ground and below LAND_DETECT_SPEED vertically for LAND_DETECT_TIME.
    LAND_SPEED = 0.5            # m/s
    LAND_CRAWL_HEIGHT = 1.5     # m
    LAND_CRAWL_SPEED = 0.3      # m/s
    LAND_DETECT_HEIGHT = 0.3    # m
    LAND_DETECT_SPEED = 0.2     # m/s
    LAND_DETECT_TIME = 1.0      # s
    LAND_DETECT_DRIFT = 0.05    # m: sinking more than this during the dwell restarts it (W4-06b)

    # The open-loop landing (T1; W4-06b, B-2): after a GPS loss during the take-off (W4-08b handoff:
    # the vertical estimate cannot know a hover-thrust error yet, 20 %: 41-43 m up in 8 s, or the
    # ground in 2.7 s; and W4-06b: even with bias_learned just True the residual took the vehicle
    # 112 m up in 34 s on dead reckoning), and for any landing without a measured height (the T2 time
    # limit, a loss during a landing). It does not use the estimated height. The thrust that held
    # the vehicle is measured over the last BLIND_WINDOW with GPS (its vertical component, thrust x
    # cos(roll) cos(pitch)), corrected by the measured vertical acceleration (thrust * g / (g - a_z):
    # the hover thrust of the vehicle as it really is); the vehicle is braked at BLIND_BRAKE_ACCEL to
    # a BLIND_DESCENT_SPEED descent, held with BLIND_SINK_ACCEL more downward demand (so that a
    # thrust measured a little high still descends), the thrust divided by the measured tilt's
    # cos(roll) cos(pitch); and LANDED (thrust 0) BLIND_TIME_MARGIN times the touchdown time predicted
    # from the estimated height after the start, or 2 s after the one predicted from its bound (the
    # estimated height plus 3 epv, W4-06b: after 25 s of dead reckoning epv is about 25 m), if later.
    BLIND_WINDOW = 1.0          # s
    BLIND_BRAKE_ACCEL = 1.0     # m/s^2
    BLIND_DESCENT_SPEED = 0.5   # m/s
    BLIND_SINK_ACCEL = 0.1      # m/s^2
    BLIND_TIME_MARGIN = 1.5

    # Back to the mission (T2, K08): a HOVER after a GPS loss resumes on its own once the GPS has
    # been good, with a trusted position, for this long.
    RESUME_DWELL = 2.0          # s
    # A HOVER (any reason) whose position is untrusted (the estimator's position_trusted: eph > 5 m
    # or, while no height is measured, epv > 3.5 m) for this long lands: closed loop with a measured
    # height (pass-through: PX4's z valid, epv <= 3.5 m), else open loop (W4-06b). The clock starts when the
    # flag drops, not at the loss: 1.7 s after any GPS loss without a wind sensor (the gust limit),
    # 2.8-3.1 s in hover with one (W4-08b round 3). 20 s: G1.6's 20 s hover outage holds within
    # 0.65 m (untrusted for about 17 s); the dead-reckoned estimate keeps worsening after that.
    UNTRUSTED_HOVER_LIMIT = 20.0  # s
    # After a reset of the estimate (W4-08b: xy_reset_counter / delta_xy, z_reset_counter / delta_z)
    # the setpoint keeps its intended point and the vehicle returns to it at these speeds. 1.5 m/s
    # keeps the PID's overshoot of the moving setpoint (2.97 m/s peak after G1.6's 13 m reset) near
    # the tiers' 2 m/s velocity-error assumption, so a nominal tier flies the return (11.4 s); at
    # 2 m/s the PID peaked at 3.69 m/s, the policy handed the return to the H-inf and it took 15.5 s.
    RESET_RETURN_SPEED_XY = 1.5   # m/s
    RESET_RETURN_SPEED_Z = 1.0    # m/s

    def __init__(self, dt: float = 0.02, *, on_ground: bool = False):
        """on_ground: start in IDLE on the ground (command_takeoff to fly); False (default): start
        in HOVER in the air, as before W4-06."""
        self.dt = dt
        self.mode = FlightMode.IDLE if on_ground else FlightMode.HOVER
        self.previous_mode = None

        # Waypoint tracking
        self.waypoints: List[np.ndarray] = []
        self.current_waypoint_idx = 0
        self.waypoint_tolerance = 1.5  # meters
        # Require distance to be below tolerance for multiple consecutive checks
        self.waypoint_confirm_count = 0
        self.waypoint_confirm_threshold = 5  # Need 5 consecutive checks within tolerance
        self.last_distance = float('inf')
        # Mission status (K07): waypoints confirmed reached, and whether the last one is
        self.waypoints_reached = 0
        self.mission_complete = False

        # Hover state; hover_braking: after a GPS loss, braking before the hover point is captured;
        # hover_reason: why the vehicle hovers ('commanded', 'mission_complete', 'gps_loss',
        # 'position_untrusted', 'takeoff', 'emergency_over'; None outside HOVER and at the legacy start)
        self.hover_position = np.array([0.0, 0.0, -5.0])
        self.hover_yaw = 0.0
        self.hover_braking = False
        self.hover_brake_start = 0.0
        self.hover_reason: Optional[str] = None

        # The ground (T1): its z, whether the supervisor has used a ground phase (then the core feeds
        # landed to the estimator), and whether the vehicle is on it
        self.ground_z = 0.0
        self.ground_tracking = bool(on_ground)
        self.landed = bool(on_ground)

        # Take-off state
        self.takeoff_altitude = self.TAKEOFF_ALTITUDE
        self.takeoff_start: Optional[np.ndarray] = None   # captured at the first TAKEOFF update
        self.takeoff_setpoint_z = 0.0
        self.takeoff_target_z = 0.0
        self.takeoff_yaw = 0.0
        self.takeoff_ramp_end: Optional[float] = None     # when the ramp reached the height (B-1)
        self.takeoff_settled_since: Optional[float] = None
        self.bias_learned = True                          # the estimator's, from update()

        # Landing state
        self.landing_descent_rate = self.LAND_SPEED  # m/s (positive = downward in NED)
        self.landing_start_position = None
        self.landing_start_time = 0.0
        self.landing_setpoint_z = 0.0
        self.landing_yaw = 0.0
        self.touchdown_since: Optional[float] = None
        self.touchdown_height = 0.0
        self.landed_time: Optional[float] = None
        # The open-loop landing after a take-off GPS loss (BLIND_*): None, or its profile
        self.blind_landing: Optional[Dict] = None
        # (thrust, measured vz) of the last BLIND_WINDOW with GPS (note_thrust)
        self._thrust_window = deque(maxlen=max(2, int(round(self.BLIND_WINDOW / dt))))
        self._last_vz: Optional[float] = None

        # Emergency state. The wind above which EMERGENCY starts: the planner contract set's
        # emergency_wind_threshold() (15.0 m/s, H-infinity's limit; W4-06, T8), read once
        self.emergency_altitude = -5.0
        self.emergency_wind = emergency_wind_threshold()

        # Mode transition cooldown
        self.last_transition_time = 0.0
        self.transition_cooldown = 1.0  # seconds

        # Sensor availability; the estimator's position_trusted (from update's estimator_status);
        # W4-06b: whether the height is measured (height_trusted, from the core) and the estimator's epv
        self.gps_available = True
        self.position_trusted = True
        self.height_trusted = True
        self.epv = 0.0

        # Back to the mission (T2): resume on its own (auto_resume), the mode a GPS-loss hover
        # interrupted, since when the GPS has been good, since when the position is untrusted
        self.auto_resume = True
        self.resume_mode: Optional[FlightMode] = None
        self.position_good_since: Optional[float] = None
        self.untrusted_since: Optional[float] = None
        # Reset events (T2): the estimator's last counters, and the setpoint shift still to return
        self._reset_counters: Optional[Tuple] = None
        self.reset_offset = np.zeros(3)

        # The priority of the last controller selection (_select_controller)
        self.selection_priority = SwitchPriority.NORMAL

        logger.info("Flight Mode Supervisor initialized")

    # --- commands -------------------------------------------------------------------------------

    def set_waypoints(self, waypoints: List[np.ndarray]):
        """Load a waypoint mission. In the air it starts at once (TRACK); on the ground (IDLE,
        TAKEOFF, LANDED) it starts when the take-off ends."""
        self.waypoints = [wp.copy() for wp in waypoints]
        self.current_waypoint_idx = 0
        self.waypoint_confirm_count = 0
        self.last_distance = float('inf')
        self.waypoints_reached = 0
        self.mission_complete = False
        if self.mode not in (FlightMode.IDLE, FlightMode.TAKEOFF, FlightMode.LANDED):
            self._set_mode(FlightMode.TRACK, None)
        logger.info(f"Waypoint mission loaded: {len(waypoints)} waypoints")

    def command_hover(self, position: np.ndarray, yaw: float = 0.0):
        """Command hover at a specific position.

        From the ground (IDLE or LANDED; W4-06b, NIT-4) it lifts off straight into HOVER at that
        point, without the take-off phase: no ramp (the tiers fly to the point at once), no wait for
        bias_learned, and a GPS loss is a HOVER on dead reckoning, not the take-off's open-loop
        landing. Use command_takeoff to take off; this stays for callers that want that lift-off (G1.6
        measures the estimator through it). A warning is logged."""
        if self.mode in GROUND_MODES:
            logger.warning("command_hover on the ground: lifting off without the take-off phase "
                           "(command_takeoff is the take-off)")
        self.hover_position = position.copy()
        self.hover_yaw = yaw
        self.hover_braking = False
        self.hover_reason = 'commanded'
        self._set_mode(FlightMode.HOVER, None)

    def command_takeoff(self, altitude: Optional[float] = None) -> bool:
        """Take off from the ground (IDLE or LANDED) to altitude m above it (default
        TAKEOFF_ALTITUDE). Returns False, and changes nothing, in any other phase."""
        if self.mode not in (FlightMode.IDLE, FlightMode.LANDED):
            logger.warning(f"command_takeoff ignored in {self.mode.value}")
            return False
        altitude = self.TAKEOFF_ALTITUDE if altitude is None else float(altitude)
        if not (math.isfinite(altitude) and altitude > 0.0):
            raise ValueError(f"take-off altitude must be a height > 0 m, got {altitude!r}")
        self.takeoff_altitude = altitude
        self.takeoff_start = None
        self.takeoff_ramp_end = None
        self.takeoff_settled_since = None
        self.ground_tracking = True
        self._set_mode(FlightMode.TAKEOFF, None)
        return True

    def command_land(self):
        """Initiate controlled landing (to touchdown, then LANDED)."""
        self.landing_start_position = None
        self.blind_landing = None
        self.touchdown_since = None
        self.ground_tracking = True
        self._set_mode(FlightMode.LAND, None)

    def command_emergency(self):
        """Trigger emergency mode."""
        self._set_mode(FlightMode.EMERGENCY, None)

    def note_thrust(self, thrust: float, attitude=None):
        """The thrust sent this step (after the safety filter) and the estimated attitude; the core
        calls it every step. Its vertical component, thrust x cos(roll) cos(pitch) (W4-06b: a
        cruise's tilt otherwise read as 2-5 % more hover thrust), is kept with the step's measured
        vertical speed over the last BLIND_WINDOW while the GPS is good, for the open-loop landing."""
        thrust = float(thrust)
        if attitude is not None:
            thrust *= math.cos(float(attitude[0])) * math.cos(float(attitude[1]))
        if self.gps_available and self._last_vz is not None and math.isfinite(thrust):
            self._thrust_window.append((thrust, self._last_vz))

    # --- the tick ---------------------------------------------------------------------------------

    def update(self,
               state: Dict[str, np.ndarray],
               system_conditions: Dict[str, float],
               recommended_controller: str,
               gps_available: bool,
               current_time: float,
               *,
               estimator_status: Optional[Dict] = None) -> Tuple[Dict, str]:
        """
        Main supervisor tick.

        Args:
            state: Current state dict (position, velocity, attitude, rates)
            system_conditions: Wind speed, disturbance, errors
            recommended_controller: Contract-based recommendation ('PID', 'MPC', or 'Hinf')
            gps_available: Whether GPS sensor contract is satisfied
            current_time: Simulation time
            estimator_status: optional, ContractAwareEKF.get_status() (bias_learned, position_trusted,
                epv and the reset counters are read), plus the core's height_trusted (W4-06b)

        Returns:
            (setpoint, controller_name)
        """
        self.gps_available = gps_available
        self._last_vz = float(state['velocity'][2]) if gps_available else None
        if estimator_status is not None:
            self.bias_learned = bool(estimator_status.get('bias_learned', True))
            self.position_trusted = bool(estimator_status.get('position_trusted', True))
            self.epv = float(estimator_status.get('epv', 0.0) or 0.0)
            self._note_resets(estimator_status)
        # The height (W4-06b, B-2): the core's height_trusted; without it, the GPS and the position
        self.height_trusted = bool((estimator_status or {}).get(
            'height_trusted', gps_available and self.position_trusted))

        # Check automatic mode transitions
        self._check_transitions(state, system_conditions, gps_available, current_time)
        self._update_hover_brake(state, current_time)
        self._update_phase(state, current_time)
        self._decay_reset_offset()

        # Generate setpoint for current mode
        setpoint = self._generate_setpoint(state, current_time)

        # Select controller (supervisor may override recommendation)
        controller = self._select_controller(recommended_controller)

        return setpoint, controller

    def _set_mode(self, mode: FlightMode, current_time: Optional[float]):
        """Change mode (and log it); current_time restarts the mode cooldown when given."""
        if mode == self.mode:
            return
        old_mode, self.mode = self.mode, mode
        self.previous_mode = old_mode
        if mode != FlightMode.HOVER:
            self.hover_reason = None
            self.hover_braking = False
        if current_time is not None:
            self.last_transition_time = current_time
        logger.warning(f"FLIGHT MODE: {old_mode.value} -> {mode.value}")

    def _start_hover(self, state, reason: str, braking: bool, current_time: float):
        if reason in self.POSITION_LOSS_REASONS:
            self.resume_mode = self.mode if self.mode in (FlightMode.TRACK, FlightMode.TAKEOFF) else None
            self.position_good_since = None
        self.hover_position = state['position'].copy()
        self.hover_yaw = state['attitude'][2]
        self._set_mode(FlightMode.HOVER, current_time)
        self.hover_reason = reason
        self.hover_braking = braking
        self.hover_brake_start = current_time

    def _check_transitions(self, state, conditions, gps_available, current_time):
        """Automatic mode transitions based on conditions.

        Safety transitions happen on the step their condition appears, whatever the mode
        cooldown (W4-06, P1.5, K14): EMERGENCY on a wind above emergency_wind or a disturbance
        above 5, and on a GPS loss HOVER in TRACK and the take-off's reaction (TAKEOFF). The others
        (the recovery from EMERGENCY) wait transition_cooldown after the last transition, as before.
        On the ground (IDLE, LANDED) nothing changes by itself.
        """
        if self.mode in GROUND_MODES:
            return
        old_mode = self.mode
        wind = conditions.get('wind_speed', 0.0)
        disturbance = conditions.get('disturbance', 0.0)

        # EMERGENCY takes priority: only for truly dangerous conditions
        # H-inf handles wind up to 25 m/s in TRACK mode; emergency is for
        # extreme disturbances or loss of controllability
        # (NIT-2, W4-06b) Since W4-06 T3 the core passes disturbance 0 (conditions.py: the contracts'
        # disturbance is a torque and nothing has a torque path; handed to W4-11), so its two tests
        # here (> 5 into EMERGENCY, < 3 out of it) never decide anything when the core calls. They are
        # kept for a caller that passes a disturbance, and for W4-11's measured one.
        if self.mode != FlightMode.EMERGENCY and (self.mode != FlightMode.TAKEOFF or not self.landed):
            if wind > self.emergency_wind or disturbance > 5.0:
                self.emergency_altitude = min(state['position'][2] - 2.0, self.ground_z - 5.0)
                self.emergency_position = state['position'].copy()
                self.blind_landing = None
                self._set_mode(FlightMode.EMERGENCY, current_time)

        # GPS loss (or an untrusted position, T7) during TRACK -> HOVER where the vehicle stops
        # (brake, then hold)
        position_ok = gps_available and self.position_trusted
        if self.mode == FlightMode.TRACK and not position_ok:
            self._start_hover(state, 'gps_loss' if not gps_available else 'position_untrusted',
                              True, current_time)

        # GPS loss during the take-off (W4-08b handoff: react to the loss itself; an untrusted
        # position alike)
        if self.mode == FlightMode.TAKEOFF and not position_ok:
            self._takeoff_gps_loss(state, current_time)

        if self.mode == FlightMode.HOVER:
            self._check_hover(state, gps_available, current_time)

        # Recovery from EMERGENCY -> HOVER when conditions improve (after the mode cooldown)
        if (self.mode == old_mode == FlightMode.EMERGENCY
                and current_time - self.last_transition_time >= self.transition_cooldown):
            rates_norm = np.linalg.norm(state['rates'])
            if wind < 5.0 and disturbance < 3.0 and rates_norm < 0.5:
                self._start_hover(state, 'emergency_over', False, current_time)

    def _check_hover(self, state, gps_available, current_time):
        """HOVER: the time limit on an untrusted position (any reason), then the resumption after a
        GPS-loss hover (auto_resume, RESUME_DWELL of good GPS with a trusted position)."""
        if self.position_trusted:
            self.untrusted_since = None
        elif self.untrusted_since is None:
            self.untrusted_since = current_time
        elif current_time - self.untrusted_since >= self.UNTRUSTED_HOVER_LIMIT - 1e-9:
            logger.warning(f"Position untrusted for {self.UNTRUSTED_HOVER_LIMIT:.0f} s in HOVER: landing")
            self.untrusted_since = None
            self.command_land()
            self.last_transition_time = current_time
            return
        if self.hover_reason not in self.POSITION_LOSS_REASONS:
            return
        if not (gps_available and self.position_trusted):
            self.position_good_since = None
            return
        if self.position_good_since is None:
            self.position_good_since = current_time
        if self.auto_resume and current_time - self.position_good_since >= self.RESUME_DWELL - 1e-9:
            self.resume_mission(current_time)

    def resume_mission(self, current_time: Optional[float] = None) -> bool:
        """Back to the mission from HOVER (T2, K08): what a GPS-loss hover interrupted (TRACK or the
        take-off), else TRACK if waypoints are left. False, and nothing changes, outside HOVER or
        with nothing to resume (the mission is complete, or none is loaded)."""
        if self.mode != FlightMode.HOVER:
            return False
        target = self.resume_mode
        if target is None or (target == FlightMode.TRACK and (self.mission_complete or not self.waypoints)):
            target = FlightMode.TRACK if self.waypoints and not self.mission_complete else None
        if target is None:
            return False
        self.resume_mode = None
        self.position_good_since = None
        self.untrusted_since = None
        self._set_mode(target, current_time)
        logger.info(f"Mission resumed: {target.value}")
        return True

    def _note_resets(self, status: Dict):
        """A reset of the estimate (T2; W4-08b's reset events): the setpoint is shifted by the jump
        of the published position, so the controller sees no step, and the shift returns to zero at
        RESET_RETURN_SPEED_* (_decay_reset_offset): the vehicle flies back to the intended point at
        a limited speed. PX4 shifts its setpoints by the delta and keeps them there, which keeps a
        real drift (a 12.9 m gust drift in G1.6); here the intended point is kept."""
        counters = (status.get('xy_reset_counter', 0), status.get('z_reset_counter', 0))
        previous, self._reset_counters = self._reset_counters, counters
        if previous is None or self.mode in GROUND_MODES:
            return
        if counters[0] != previous[0]:
            self.reset_offset[0:2] += np.asarray(status.get('delta_xy', np.zeros(2)), dtype=float)
        if counters[1] != previous[1]:
            self.reset_offset[2] += float(status.get('delta_z', 0.0))

    def _decay_reset_offset(self):
        if self.mode in GROUND_MODES or self.hover_braking or self.blind_landing is not None:
            self.reset_offset[:] = 0.0
            return
        horizontal = float(np.hypot(self.reset_offset[0], self.reset_offset[1]))
        if horizontal > 0.0:
            self.reset_offset[0:2] *= max(horizontal - self.RESET_RETURN_SPEED_XY * self.dt, 0.0) / horizontal
        vertical = self.reset_offset[2]
        if vertical != 0.0:
            self.reset_offset[2] = math.copysign(max(abs(vertical) - self.RESET_RETURN_SPEED_Z * self.dt, 0.0),
                                                 vertical)

    def _with_reset_offset(self, setpoint: Dict) -> Dict:
        """The setpoint shifted by the reset offset still to return, moving back at the return speeds."""
        offset = self.reset_offset
        if not offset.any() or self.mode in GROUND_MODES or self.blind_landing is not None:
            return setpoint
        setpoint = dict(setpoint)
        setpoint['position'] = setpoint['position'] + offset
        velocity = np.array(setpoint.get('velocity', np.zeros(3)), dtype=float)
        horizontal = float(np.hypot(offset[0], offset[1]))
        if horizontal > 0.0:
            velocity[0:2] -= offset[0:2] / horizontal * self.RESET_RETURN_SPEED_XY
        if offset[2] != 0.0:
            velocity[2] -= math.copysign(self.RESET_RETURN_SPEED_Z, offset[2])
        setpoint['velocity'] = velocity
        return setpoint

    def _takeoff_gps_loss(self, state, current_time):
        """A GPS loss (or an untrusted position) during the take-off. Still on the ground: abort
        (IDLE). Airborne: the open-loop landing (BLIND_*), whether or not bias_learned (W4-06b,
        B-2 b): before it the dead-reckoned height cannot know a hover-thrust error, and the flag
        that says so (position_trusted) can come only 0.42 s before ground contact (W4-08b); just
        after it the residual of the bias still carried the vehicle away on dead reckoning (112 m
        up 34 s after a loss 4 s into the climb, R-06). So the loss itself is the trigger."""
        if self.landed:
            self._set_mode(FlightMode.IDLE, current_time)
            return
        self._start_blind_landing(state, current_time, 'take-off GPS loss', from_window=True)

    def _start_blind_landing(self, state, current_time, why: str, from_window: bool = False):
        """LAND, open loop (BLIND_*), from where the vehicle is. from_window: the vertical speed at
        the start is the last measured one (the GPS was lost on this step), else the estimate's."""
        self.blind_landing = self._blind_profile(state, current_time, from_window)
        self.landing_start_position = state['position'].copy()
        self.landing_start_time = current_time
        self.landing_yaw = float(state['attitude'][2])
        self.touchdown_since = None
        self._set_mode(FlightMode.LAND, current_time)
        hover = self.blind_landing['hover']
        logger.warning(f"{why}: open-loop landing (hover thrust measured "
                       f"{'none' if hover is None else f'{hover:.3f}'}, LANDED after "
                       f"{self.blind_landing['landed_after']:.1f} s)")

    def _end_blind_landing(self, state):
        """The height is measured again during the open-loop landing (W4-06b, B-2 c): the closed-loop
        landing takes over from where the vehicle is, with its touchdown detector."""
        self.blind_landing = None
        self.reset_offset[:] = 0.0
        self.landing_setpoint_z = float(state['position'][2])
        self.touchdown_since = None
        logger.info("Height measured again: the closed-loop landing takes over")

    def _blind_profile(self, state, current_time, from_window: bool = False) -> Dict:
        """The open-loop landing (BLIND_*): the measured hover thrust (vertical component), the start
        height h0 (the estimate, for the setpoint) and its bound h0 + 3 epv (for the timing)."""
        g = GRAVITY
        samples = list(self._thrust_window)
        v0 = float(state['velocity'][2])
        if len(samples) >= 2:
            thrust = float(np.mean([s[0] for s in samples]))
            accel = (samples[-1][1] - samples[0][1]) / ((len(samples) - 1) * self.dt)
            if from_window:
                v0 = samples[-1][1]
            hover = thrust * g / max(g - accel, 0.5 * g)
        else:
            hover = None
        h0 = self.ground_z - float(state['position'][2])
        a_brake, v_d, a_sink = self.BLIND_BRAKE_ACCEL, self.BLIND_DESCENT_SPEED, self.BLIND_SINK_ACCEL
        t_brake = max((v_d - v0) / a_brake, 0.0)

        def touchdown_time(height):
            # height left after the brake (NED velocity v0 -> v_d at +a_brake), then
            # h = h_brake - v_d t - a_sink t^2 / 2 = 0
            h_brake = height - (v0 * t_brake + 0.5 * a_brake * t_brake ** 2)
            return t_brake + (-v_d + math.sqrt(v_d * v_d + 2.0 * a_sink * max(h_brake, 0.0))) / a_sink

        t_touchdown = touchdown_time(h0)
        t_bound = touchdown_time(h0 + 3.0 * self.epv)
        return {'start': current_time, 'hover': hover, 'v0': v0, 'h0': h0, 't_brake': t_brake,
                'touchdown': t_touchdown, 'height_bound': h0 + 3.0 * self.epv,
                'landed_after': max(self.BLIND_TIME_MARGIN * t_touchdown, t_touchdown + 2.0, t_bound + 2.0)}

    def _update_phase(self, state, current_time):
        """The take-off and landing progress: lift-off, the take-off's end, touchdown."""
        height = self.ground_z - float(state['position'][2])
        if self.mode == FlightMode.TAKEOFF:
            if self.takeoff_start is None:              # the first take-off step: the ground is here
                self.takeoff_start = state['position'].copy()
                self.ground_z = float(state['position'][2])
                self.takeoff_setpoint_z = self.ground_z
                self.takeoff_target_z = self.ground_z - self.takeoff_altitude
                self.takeoff_yaw = float(state['attitude'][2])
                height = 0.0
            if self.landed and height > self.LIFTOFF_HEIGHT:
                self.landed = False
            self.takeoff_setpoint_z = max(self.takeoff_setpoint_z - self.TAKEOFF_SPEED * self.dt,
                                          self.takeoff_target_z)
            if self._takeoff_done(state, current_time):
                if self.waypoints and not self.mission_complete:
                    self._set_mode(FlightMode.TRACK, current_time)
                else:
                    self.hover_position = np.array([self.takeoff_start[0], self.takeoff_start[1],
                                                    self.takeoff_target_z])
                    self.hover_yaw = self.takeoff_yaw
                    self._set_mode(FlightMode.HOVER, current_time)
                    self.hover_reason = 'takeoff'
        elif self.mode == FlightMode.LAND:
            if self.landing_start_position is None:
                self.landing_start_position = state['position'].copy()
                self.landing_start_time = current_time
                self.landing_setpoint_z = float(state['position'][2])
                self.landing_yaw = float(state['attitude'][2])
                self.touchdown_since = None
            # W4-06b (B-2): the closed-loop landing needs a measured height (height_trusted:
            # pass-through, PX4's z valid with epv <= 3.5 m, whatever its eph; fusion, a GPS height
            # fused). Without one the estimated height cannot say where the ground is: declared from
            # it, LANDED cut the thrust 6 m up (G1.6, 40 s), and waiting for a trusted position never
            # ended (hovering at 0.02-0.49 m, or at min_thrust in pass-through, R-06). So it lands open
            # loop on the measured thrust with a timed LANDED. Once the height is measured again: in
            # the air, the closed-loop landing takes over from there; at the ground (within
            # LAND_DETECT_HEIGHT) the open-loop thrust stays and the touchdown detector decides on the
            # measured height (handed to a tier there, a core hover thrust above the vehicle's lifted
            # it off again: a second contact 8 s later, plant 0.5 / core 0.6, G1.6 SF-3).
            if self.blind_landing is None and not self.height_trusted:
                self._start_blind_landing(state, current_time, 'Landing without a measured height')
            if self.blind_landing is not None:
                if self.height_trusted and height > self.LAND_DETECT_HEIGHT:
                    self._end_blind_landing(state)
                elif current_time - self.blind_landing['start'] >= self.blind_landing['landed_after']:
                    self._touchdown(current_time)
                    return
                elif not self.height_trusted:
                    self.touchdown_since = None
                    return
            if self.blind_landing is None:
                rate = self.LAND_SPEED if self.ground_z - self.landing_setpoint_z > self.LAND_CRAWL_HEIGHT \
                    else self.LAND_CRAWL_SPEED
                self.landing_setpoint_z += rate * self.dt
            # Touchdown: near the ground and still, with the vehicle pressed down (the open-loop
            # thrust, below the hover, or the closed-loop setpoint at or under the ground), and not
            # sinking: the dwell restarts whenever the height drops LAND_DETECT_DRIFT below where it
            # began. (W4-06b: handed over 0.44 m up in a 1 m/s descent, the H-inf braked and held the
            # vehicle 0.22 m up while its setpoint was still above the ground, then crept down at
            # 0.05-0.13 m/s; near and slow for 1 s, LANDED cut the thrust 0.22 and 0.15 m up.)
            pressed = self.blind_landing is not None or self.landing_setpoint_z >= self.ground_z
            near = (pressed and height <= self.LAND_DETECT_HEIGHT
                    and abs(float(state['velocity'][2])) <= self.LAND_DETECT_SPEED)
            if not near:
                self.touchdown_since = None
            elif self.touchdown_since is None or height < self.touchdown_height - self.LAND_DETECT_DRIFT:
                self.touchdown_since, self.touchdown_height = current_time, height
            elif current_time - self.touchdown_since >= self.LAND_DETECT_TIME - 1e-9:
                self._touchdown(current_time)
        elif self.mode != FlightMode.LANDED and self.mode != FlightMode.IDLE:
            self.landed = False

    def takeoff_ramp_done(self) -> bool:
        """In TAKEOFF, the setpoint's ramp has reached the take-off height."""
        return (self.mode == FlightMode.TAKEOFF and self.takeoff_start is not None
                and self.takeoff_setpoint_z == self.takeoff_target_z)

    def _takeoff_done(self, state, current_time) -> bool:
        """The take-off's end (TAKEOFF_* above): the ramp done, airborne, bias_learned, and at the
        height, or settled within the band, or TAKEOFF_TIMEOUT after the ramp."""
        if not self.takeoff_ramp_done():
            return False
        if self.takeoff_ramp_end is None:
            self.takeoff_ramp_end = current_time
        offset = abs(float(state['position'][2]) - self.takeoff_target_z)
        if offset <= self.TAKEOFF_BAND * self.takeoff_altitude and \
                abs(float(state['velocity'][2])) < self.TAKEOFF_SETTLE_SPEED:
            if self.takeoff_settled_since is None:
                self.takeoff_settled_since = current_time
        else:
            self.takeoff_settled_since = None
        if self.landed or not self.bias_learned:
            return False
        settled = (self.takeoff_settled_since is not None
                   and current_time - self.takeoff_settled_since >= self.TAKEOFF_SETTLE_TIME - 1e-9)
        timed_out = current_time - self.takeoff_ramp_end >= self.TAKEOFF_TIMEOUT - 1e-9
        if (settled or timed_out) and offset > self.TAKEOFF_TOLERANCE:
            logger.warning(f"Take-off ends {offset:.2f} m from its height "
                           f"({'settled' if settled else 'timeout'}): a hover-thrust error")
        return offset <= self.TAKEOFF_TOLERANCE or settled or timed_out

    def _touchdown(self, current_time):
        self.landed = True
        self.landed_time = current_time
        self.blind_landing = None
        self._set_mode(FlightMode.LANDED, current_time)
        logger.info("Touchdown: LANDED")

    def _update_hover_brake(self, state, current_time):
        """HOVER after a GPS loss holds where the vehicle stops, as PX4's Hold does (W4-06; the
        W4-08b handoff's choice): while braking the hover point follows the estimated position
        (with zero velocity), so the controller only damps the speed, and it is captured once the
        estimated speed is below HOVER_BRAKE_SPEED. Returning to the point of the loss instead
        means flying back the braking distance (up to 18 m from a 10 m/s cruise) on dead
        reckoning, and the H-infinity tier, forced at once since T4, swung 2.5 m about it (G1.6).
        """
        if not self.hover_braking:
            return
        if self.mode != FlightMode.HOVER:
            self.hover_braking = False
            return
        self.hover_position = state['position'].copy()
        if (np.linalg.norm(state['velocity']) < self.HOVER_BRAKE_SPEED
                or current_time - self.hover_brake_start >= self.HOVER_BRAKE_TIME - 1e-9):
            self.hover_braking = False

    # --- setpoints ----------------------------------------------------------------------------------

    def _generate_setpoint(self, state, current_time) -> Dict:
        """Generate setpoint for current mode (shifted by a reset offset still to return, T2)."""
        return self._with_reset_offset(self._mode_setpoint(state, current_time))

    def _mode_setpoint(self, state, current_time) -> Dict:
        """The current mode's own setpoint."""
        if self.mode == FlightMode.TRACK:
            return self._setpoint_track(state)
        elif self.mode == FlightMode.HOVER:
            return self._setpoint_hover()
        elif self.mode == FlightMode.TAKEOFF:
            return self._setpoint_takeoff(state)
        elif self.mode == FlightMode.LAND:
            return self._setpoint_land(state, current_time)
        elif self.mode == FlightMode.EMERGENCY:
            return self._setpoint_emergency(state)
        elif self.mode in GROUND_MODES:
            return {'position': state['position'].copy(), 'velocity': np.zeros(3),
                    'yaw': state['attitude'][2]}
        return self._setpoint_hover()

    def _setpoint_track(self, state) -> Dict:
        """Track waypoints sequentially with robust detection."""
        if not self.waypoints:
            return self._setpoint_hover()

        target = self.waypoints[self.current_waypoint_idx]
        dist = np.linalg.norm(target - state['position'])

        # Robust waypoint detection: require multiple consecutive checks within tolerance
        # AND distance should not be increasing significantly
        if dist < self.waypoint_tolerance:
            # Check if we're not moving away
            if dist <= self.last_distance + 0.2:  # Allow small increase due to noise
                self.waypoint_confirm_count += 1
            else:
                self.waypoint_confirm_count = max(0, self.waypoint_confirm_count - 1)
        else:
            self.waypoint_confirm_count = 0

        self.last_distance = dist

        # Only advance if consistently within tolerance
        if self.waypoint_confirm_count >= self.waypoint_confirm_threshold:
            self.waypoint_confirm_count = 0  # Reset for next waypoint
            self.last_distance = float('inf')
            self.waypoints_reached = self.current_waypoint_idx + 1

            if self.current_waypoint_idx < len(self.waypoints) - 1:
                self.current_waypoint_idx += 1
                target = self.waypoints[self.current_waypoint_idx]
                logger.info(f"Waypoint {self.current_waypoint_idx} reached (dist={dist:.2f}m), "
                           f"advancing to WP{self.current_waypoint_idx + 1}")
            else:
                self.hover_position = target.copy()
                self.mission_complete = True
                self._set_mode(FlightMode.HOVER, None)
                self.hover_reason = 'mission_complete'
                logger.info("All waypoints reached, switching to HOVER")
                return self._setpoint_hover()

        return {
            'position': target.copy(),
            'velocity': np.zeros(3),
            'yaw': 0.0
        }

    def _setpoint_hover(self) -> Dict:
        """Hold position."""
        return {
            'position': self.hover_position.copy(),
            'velocity': np.zeros(3),
            'yaw': self.hover_yaw
        }

    def _setpoint_takeoff(self, state) -> Dict:
        """Climb straight up from where the take-off started, the setpoint ramped at TAKEOFF_SPEED."""
        start = self.takeoff_start if self.takeoff_start is not None else state['position']
        ramping = self.takeoff_setpoint_z > self.takeoff_target_z
        return {
            'position': np.array([start[0], start[1], self.takeoff_setpoint_z]),
            'velocity': np.array([0.0, 0.0, -self.TAKEOFF_SPEED if ramping else 0.0]),
            'yaw': self.takeoff_yaw,
        }

    def _setpoint_land(self, state, current_time) -> Dict:
        """Controlled descent to touchdown (T1).

        NED frame: negative Z = altitude above ground. The setpoint descends from where the
        landing starts at LAND_SPEED, at LAND_CRAWL_SPEED in the last LAND_CRAWL_HEIGHT above the
        ground, and on below it until touchdown is detected in _update_phase. (It used to stop at
        z = -0.5, inside the safety filter's 2 m band that held the vehicle at 2 m; W4-06b: and then
        at 0.5 m below the ground, which a tier's offset could hold the vehicle above.)
        The open-loop landing (blind_landing) adds the thrust to send ('thrust').
        """
        start = self.landing_start_position if self.landing_start_position is not None else state['position']
        if self.blind_landing is not None:
            return self._setpoint_blind(start, state, current_time)
        rate = self.LAND_SPEED if self.ground_z - self.landing_setpoint_z > self.LAND_CRAWL_HEIGHT \
            else self.LAND_CRAWL_SPEED
        return {
            'position': np.array([start[0], start[1], self.landing_setpoint_z]),
            'velocity': np.array([0.0, 0.0, rate]),
            'yaw': self.landing_yaw,
        }

    def _setpoint_blind(self, start, state, current_time) -> Dict:
        """The open-loop landing's setpoint: the horizontal hold, the predicted height and vertical
        speed, and the thrust: the measured hover thrust times 1 - a / g, over the measured tilt's
        cos(roll) cos(pitch) (at most 30 degrees counted)."""
        profile = self.blind_landing
        t = current_time - profile['start']
        a_brake, a_sink, v_d = self.BLIND_BRAKE_ACCEL, self.BLIND_SINK_ACCEL, self.BLIND_DESCENT_SPEED
        if t < profile['t_brake']:
            accel, vz = a_brake, profile['v0'] + a_brake * t
            fallen = profile['v0'] * t + 0.5 * a_brake * t * t
        else:
            tb, s = profile['t_brake'], t - profile['t_brake']
            accel, vz = a_sink, v_d + a_sink * s
            fallen = profile['v0'] * tb + 0.5 * a_brake * tb * tb + v_d * s + 0.5 * a_sink * s * s
        setpoint = {
            'position': np.array([start[0], start[1], min(self.ground_z - profile['h0'] + fallen, self.ground_z)]),
            'velocity': np.array([0.0, 0.0, vz]),
            'yaw': self.landing_yaw,
        }
        if profile['hover'] is not None:
            tilt = max(math.cos(float(state['attitude'][0])) * math.cos(float(state['attitude'][1])),
                       math.cos(math.radians(30.0)))
            setpoint['thrust'] = profile['hover'] * (1.0 - accel / GRAVITY) / tilt
        return setpoint

    def _setpoint_emergency(self, state) -> Dict:
        """Hold captured position at safe altitude, level attitude, zero velocity."""
        hold_pos = getattr(self, 'emergency_position', state['position'])
        return {
            'position': np.array([
                hold_pos[0],
                hold_pos[1],
                self.emergency_altitude
            ]),
            'velocity': np.zeros(3),
            'yaw': state['attitude'][2]
        }

    def _select_controller(self, recommended: str) -> str:
        """
        Select controller based on flight mode and contract recommendation.

        Mode overrides:
        - EMERGENCY / LAND -> always H-inf
        - HOVER without GPS, or with an untrusted position (T7) -> H-inf
        Otherwise, use the contract-recommended controller.

        Sets selection_priority: SwitchPriority.EMERGENCY for an override (the core then
        switches at once, skipping the switcher's cooldown; W4-06, P1.5, K14), NORMAL for the
        recommendation.
        """
        forced = (self.mode in (FlightMode.EMERGENCY, FlightMode.LAND)
                  or (self.mode == FlightMode.HOVER and not (self.gps_available and self.position_trusted)))
        self.selection_priority = SwitchPriority.EMERGENCY if forced else SwitchPriority.NORMAL
        return 'Hinf' if forced else recommended

    def get_mode(self) -> FlightMode:
        return self.mode

    def on_the_ground(self) -> bool:
        """True in IDLE and LANDED: the core then sends thrust 0 and runs no tier."""
        return self.mode in GROUND_MODES

    def get_current_setpoint(self, state: Dict[str, np.ndarray], current_time: float) -> Dict:
        """Get the current setpoint without running transitions."""
        return self._generate_setpoint(state, current_time)

    def get_status(self) -> Dict:
        """mode, waypoint_idx (the waypoint aimed at, 0 to N - 1), waypoint_count (N),
        gps_available; W4-06 (T1, K07): waypoints_reached (0 to N, confirmed reached),
        mission_complete (the last one is), hover_reason, landed, ground_z."""
        return {
            'mode': self.mode.value,
            'waypoint_idx': self.current_waypoint_idx,
            'waypoint_count': len(self.waypoints),
            'waypoints_reached': self.waypoints_reached,
            'mission_complete': self.mission_complete,
            'hover_reason': self.hover_reason if self.mode == FlightMode.HOVER else None,
            'position_trusted': self.position_trusted,
            'landed': self.landed,
            'ground_z': self.ground_z,
            'gps_available': self.gps_available
        }


if __name__ == "__main__":
    print("=" * 60)
    print("Flight Mode Supervisor Test")
    print("=" * 60)

    supervisor = FlightModeSupervisor()

    state = {
        'position': np.array([0.0, 0.0, -5.0]),
        'velocity': np.array([0.0, 0.0, 0.0]),
        'attitude': np.array([0.0, 0.0, 0.0]),
        'rates': np.array([0.0, 0.0, 0.0])
    }

    # Test 1: Waypoint tracking with PID
    print("\n[TEST 1] Waypoint tracking, nominal conditions")
    supervisor.set_waypoints([
        np.array([5.0, 0.0, -5.0]),
        np.array([5.0, 5.0, -8.0]),
    ])
    conditions = {'wind_speed': 1.0, 'disturbance': 0.5}
    setpoint, ctrl = supervisor.update(state, conditions, recommended_controller='PID', gps_available=True, current_time=0.0)
    print(f"  Mode: {supervisor.get_mode().value}, Controller: {ctrl}")
    print(f"  Setpoint: {setpoint['position']}")

    # Test 2: Wind → MPC recommended
    print("\n[TEST 2] Moderate wind -> MPC recommended")
    conditions = {'wind_speed': 4.0, 'disturbance': 1.0}
    setpoint, ctrl = supervisor.update(state, conditions, recommended_controller='MPC', gps_available=True, current_time=2.0)
    print(f"  Mode: {supervisor.get_mode().value}, Controller: {ctrl}")

    # Test 3: GPS loss -> HOVER (overrides recommendation)
    print("\n[TEST 3] GPS loss during tracking -> H-inf override")
    conditions = {'wind_speed': 1.0, 'disturbance': 0.5}
    setpoint, ctrl = supervisor.update(state, conditions, recommended_controller='PID', gps_available=False, current_time=4.0)
    print(f"  Mode: {supervisor.get_mode().value}, Controller: {ctrl}")
    print(f"  Hover position: {setpoint['position']}")
    print(f"  Status: {supervisor.get_status()}")

    # Test 4: Severe wind -> EMERGENCY
    print("\n[TEST 4] Severe wind -> EMERGENCY (H-inf forced)")
    supervisor.mode = FlightMode.TRACK
    conditions = {'wind_speed': 16.0, 'disturbance': 6.0}
    setpoint, ctrl = supervisor.update(state, conditions, recommended_controller='Hinf', gps_available=True, current_time=6.0)
    print(f"  Mode: {supervisor.get_mode().value}, Controller: {ctrl}")

    # Test 5: Recovery from emergency
    print("\n[TEST 5] Recovery from EMERGENCY")
    conditions = {'wind_speed': 2.0, 'disturbance': 1.0}
    state['rates'] = np.array([0.1, 0.1, 0.0])
    setpoint, ctrl = supervisor.update(state, conditions, recommended_controller='PID', gps_available=True, current_time=8.0)
    print(f"  Mode: {supervisor.get_mode().value}, Controller: {ctrl}")

    # Test 6: Landing (H-inf always)
    print("\n[TEST 6] Landing command -> H-inf always")
    supervisor.command_land()
    setpoint, ctrl = supervisor.update(state, conditions, recommended_controller='PID', gps_available=True, current_time=10.0)
    print(f"  Mode: {supervisor.get_mode().value}, Controller: {ctrl}")
    print(f"  Landing setpoint: {setpoint['position']}")

    # Test 7: Ground start and take-off
    print("\n[TEST 7] Ground start, take-off")
    supervisor = FlightModeSupervisor(on_ground=True)
    ground = dict(state, position=np.zeros(3), rates=np.zeros(3))
    print(f"  Mode: {supervisor.get_mode().value}, landed: {supervisor.landed}")
    supervisor.command_takeoff(5.0)
    setpoint, ctrl = supervisor.update(ground, conditions, recommended_controller='PID', gps_available=True, current_time=0.0)
    print(f"  Mode: {supervisor.get_mode().value}, setpoint: {setpoint['position']}")

    print("\n" + "=" * 60)
    print("Flight Mode Supervisor Test Complete")
    print("=" * 60)
