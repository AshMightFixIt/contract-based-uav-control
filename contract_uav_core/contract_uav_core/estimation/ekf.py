"""
Contract-Aware Extended Kalman Filter
State estimation with formal contract-based sensor fusion

Key Innovation:
- EKF checks sensor quality contracts before fusion
- Degrades gracefully when sensors violate contracts
- Provides formal guarantees on estimation accuracy

A constant-velocity, constant-rate model of [position, velocity, attitude,
rates] (NED, see interfaces.py), at the step predict() is given.

What W4-08 changed (K17, the core half of A-F7):
- Only measurements that are present, finite and not flagged invalid are fused
  (per-axis flags as in PX4's vehicle_local_position); before, a missing one was
  fused as zeros. Each is gated on its normalised innovation; 10 rejects in a row
  reset its rows to it (T1, T2).
- The heading is wrapped to (-pi, pi], in the innovation and the state (T3).
- The process noise is per second. Without GPS the velocity is kept, with a
  variance that covers any velocity within NO_GPS_SPEED_LIMIT, and the position
  is flagged untrusted once eph > POSITION_UNTRUSTED_EPH (T4).
- When GPS returns, the published position glides back at <= 2 m/s (T5).
- gps_ok / imu_ok come from the sensor contract (sensor_limits.py, T6).
- mode='passthrough' takes PX4's own estimate, with its eph / epv covariance (T7).
- The estimator contract is checked with its own quantities and inputs (T8).
- The filter works on six independent 2-state blocks (see PAIRS): the same
  numbers as the 12x12 form, up to rounding, at a fraction of the cost.

What W4-08b changed (closed loop without GPS):
- Without GPS velocity, the velocity follows the acceleration of the command
  just sent (predict's accel_cmd, or set_command; estimation/command.py) plus a
  bias learned while GPS was there (time constant 1 s), with a variance sized
  for the remaining mismatch and capped by the speed envelope (T1). Keeping the last velocity was
  right only when nobody steers: in closed loop the vehicle ran away.
- A GPS return more than RESET_OFFSET (5 m) away is reset, not glided, with a
  PX4-style reset event in get_status(); in pass-through, PX4's own reset
  counters reset too (T2). Smaller offsets still glide at <= 2 m/s.
- Fix round (review R-08b): the held bias is scheduled by the speed between
  the last learned one and a low-speed anchor, its error grows the velocity
  variance, and the envelope widens to the speeds flown (B-1); it is bounded
  and not learned near the ground (S-2).
- Round 2 (review R-08B):
  - NB-1: the vertical bias (a hover-thrust error) is learned only in near-steady
    vertical flight and held unscheduled; until a channel's bias has been learned,
    its held uncertainty is sized to the bias bound; the learning state is published.
  - SF-1: the held horizontal bias turns with the direction of travel.
  - SF-2: set_landed() is an explicit ground input.
  - SF-3: set_wind() widens the speed envelope by the measured wind and its change.
  - H-3: set_hover_thrust() shifts the vertical bias when the hover thrust changes.
- Round 3 (review R-08B, round 2 re-check):
  - R2-SF-1: without a wind measurement a wind change is unseen: the envelope allows one up to
    the gust limit (UNSEEN_GUST_LIMIT, 6 m/s; gust_limit, set_gust_limit()).
  - R2-SF-2: the epv test of position_trusted applies to the estimator's own height only: not to
    a measured one's accuracy (PX4's epv in pass-through), only to the glide's offset from it.
"""

import math
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from ..contracts.monitor import HierarchicalContractMonitor
from ..contracts.spec import ContractMetrics
from .sensor_limits import sensor_limits
from ..frames import GRAVITY

logger = logging.getLogger(__name__)


def wrap_angle(angle: float) -> float:
    """angle wrapped to (-pi, pi]; an angle already in (-pi, pi] is returned unchanged."""
    if -np.pi < angle <= np.pi:
        return angle
    wrapped = angle - 2.0 * np.pi * np.ceil((angle - np.pi) / (2.0 * np.pi))
    return wrapped + 2.0 * np.pi if wrapped <= -np.pi else wrapped


class ContractAwareEKF:
    """
    Extended Kalman Filter with contract-based sensor selection

    State vector: [x, y, z, vx, vy, vz, roll, pitch, yaw, p, q, r]
    - Position: x, y, z (m)
    - Velocity: vx, vy, vz (m/s)
    - Attitude: roll, pitch, yaw (rad)
    - Angular rates: p, q, r (rad/s)

    The model, the process and measurement noise and the measurements never couple
    two of the six pairs (a quantity and its rate) in PAIRS, so the covariance is
    block diagonal in them, and it is kept as six 2x2 blocks [P_aa, P_ab, P_bb]:
    predict and update are closed forms per pair, with no 12x12 product or inverse.
    The P property assembles the 12x12 matrix, read-only (and takes one back, if it has
    that structure); assign a whole matrix to change it: writing one element raises.
    """

    # The measurements update() reads (keys of its `measurements` dict, each shape (3,))
    # and the state rows each one observes (H is the identity on those rows).
    MEASUREMENT_ROWS = {
        'gps_position': (0, 1, 2),
        'gps_velocity': (3, 4, 5),
        'imu_attitude': (6, 7, 8),
        'imu_rates': (9, 10, 11),
    }
    YAW = 8  # state row of the heading, kept in (-pi, pi]
    # The six independent pairs (quantity row, rate row), and each row's (pair, slot 0 or 1)
    PAIRS = ((0, 3), (1, 4), (2, 5), (6, 9), (7, 10), (8, 11))
    _FIRST = np.array([a for a, _ in PAIRS])
    _SECOND = np.array([b for _, b in PAIRS])
    _SLOT = {row: (j, k) for j, pair in enumerate(PAIRS) for k, row in enumerate(pair)}
    # Per-axis validity flags in sensors['gps'] (PX4 vehicle_local_position names; see
    # interfaces.py): measurement -> {flag: components it covers}. An absent flag counts as valid.
    GPS_AXIS_FLAGS = {
        'gps_position': {'xy_valid': (0, 1), 'z_valid': (2,)},
        'gps_velocity': {'v_xy_valid': (0, 1), 'v_z_valid': (2,)},
    }

    # Innovation gate (T2): a measurement whose normalised innovation squared
    # y' S^-1 y exceeds the chi-square 99.9 % quantile for its number of components is rejected.
    # The components of one measurement lie in different pairs, so S is diagonal for it.
    CHI2_GATE = {1: 10.828, 2: 13.816, 3: 16.266}
    # After this many rejects in a row, the measurement's rows are reset to it ...
    GATE_RESET_COUNT = 10
    # ... with a wide covariance: this factor times the measurement noise R.
    RESET_VARIANCE_FACTOR = 10.0

    # Process noise (T4). self.Q holds the noise per Q_REFERENCE_DT, the 50 Hz step it was
    # tuned for; predict(dt) scales it by dt / Q_REFERENCE_DT, so the covariance grows per
    # second, not per call.
    Q_REFERENCE_DT = 0.02  # s
    # Without GPS velocity a velocity component keeps its last value, v_i. The vehicle may
    # then brake (the supervisor answers a GPS loss with HOVER), accelerate or turn, but its
    # speed stays within NO_GPS_SPEED_LIMIT per axis, so the error of the kept value is at
    # most |v_i| + limit_i. Its variance is therefore raised to ((|v_i| + limit_i) / 3)^2,
    # so that 3 sigma covers any velocity in that envelope, and is held there (no further
    # velocity process noise). The position error, the integral of the velocity error, then
    # stays inside 3 sigma for any manoeuvre within the envelope (review R-08, S-1).
    # The limits are the speeds the benchmark vehicle can fly (its simulation clips the
    # horizontal speed at 3 m/s and the vertical at 2 m/s); set them from the airframe.
    NO_GPS_SPEED_LIMIT = (3.0, 3.0, 2.0)  # m/s, x y z
    # (Fix round, R-08b B-1: the core itself cruises faster, 10 m/s on the reference plant, so
    # each limit is raised to the largest speed flown on that axis with GPS: _speed_limit.)
    # W4-08b, T1: with a command (predict's accel_cmd, or set_command), a velocity component
    # without GPS velocity is instead propagated with the commanded acceleration plus
    # command_bias (below), and the position with it, so the estimate follows the vehicle's
    # response to its own commands (estimation/command.py). Its variance then grows from its
    # value at the loss by the mismatch noise: white acceleration noise of this spectral
    # density, for what the bias does not cover (attitude lag, a change of drag or wind after
    # the loss), sized from the closed-loop runs in the W4-08b report (worst error <= 0.15 of
    # its 3 sigma). The speed envelope still caps it: the error of an estimate v_i cannot
    # exceed |v_i| + limit_i, so the variance never exceeds ((|v_i| + limit_i) / 3)^2.
    COMMAND_MISMATCH_PSD = 0.09   # (m/s^2)^2 / Hz: sigma 0.3 m/s^2 over one second
    # command_bias: the acceleration the vehicle had beyond its command while GPS velocity was
    # fused (drag, wind, a hover-thrust error), learned per axis by a critically damped
    # second-order observer of the fused velocity with this time constant, and held without
    # GPS. The time constant trades noise for tracking (closed loop, 1 cm/s velocity noise;
    # W4-08b report): with 1 s a 20 s hover outage drifted at most 0.65 m over 6 seeds (0.5 s:
    # 1.25 m, 2 s: 0.31 m), and a wind change is followed within about 4 s (in a saturating
    # 9 m/s wind the estimate ended 5.8 m off after 8 s; 0.5 s: 3.0 m, 2 s: 12.2 m).
    COMMAND_BIAS_TIME = 1.0       # s
    # The bias is bounded to what it can plausibly be (fix round, review R-08b S-2). Horizontally
    # the norm stays within the largest horizontal acceleration the tiers command (the MPC's
    # max_lateral_accel, 3 m/s^2; the PID's and H-inf's 0.22 rad tilt gives 2.2 m/s^2): a
    # drag the vehicle can hold against. Vertically, a hover-thrust error of up to +-50 %
    # (|hover_true / hover_tier - 1| g <= 0.5 g; a plant hover of 0.65 against the tiers' 0.5 is
    # +30 %, and a +-20 % bound, 0.25 g, sank it into the ground). Unbounded, ground contact
    # taught it +8.8 m/s^2 (0.9 g); that is excluded below, not by this bound.
    BIAS_LIMIT_XY = 3.0                   # m/s^2, norm
    BIAS_LIMIT_Z = 0.5 * GRAVITY          # m/s^2
    # Nor is it learned where the vehicle may be on the ground, whose reaction the command model
    # does not know. The flight phases say so through set_landed() (round 2, review R-08B SF-2: PX4's
    # vehicle_land_detected). Until set_landed() is first called, a heuristic stands in for it:
    # within GROUND_CLEARANCE of z = 0, or while the command asks for less than half the hover's
    # specific force (idle, landing, or not yet flying; a_z > g / 2). The heuristic ASSUMES THAT THE
    # NED ORIGIN IS THE GROUND (the take-off point; the CBF filter's "below 0.5 m" does too): taking
    # off from a roof 3 m above the origin, with the core commanding climb thrust while disarmed,
    # it learned the ground's reaction (+1.9 m/s^2) and the vehicle climbed 21-66 m after a GPS loss.
    GROUND_CLEARANCE = 0.5                # m
    # Round 2 (review R-08B NB-1). The vertical bias is mostly a hover-thrust error, which does not
    # depend on the speed: it is not scheduled by |v_z| (with the schedule, a take-off that climbs
    # straight through LOW_SPEED never learned the anchor, and the learned hover error was dropped).
    # What does depend on the vertical speed is the vertical drag the command model leaves out: a
    # take-off climbing at up to 5.8 m/s learned +0.22 m/s^2 of it with matched hover thrust, and
    # held unscheduled that sank the vehicle 6.3 m in an 8 s outage. So the vertical bias is learned
    # only in near-steady vertical flight, |v_z| < VERTICAL_LEARN_SPEED: there the reference plant's
    # vertical drag is below 0.1 m/s^2, and a PX4-style take-off (MPC_TKO_SPEED 1.5 m/s) still
    # learns while it climbs.
    VERTICAL_LEARN_SPEED = 2.0            # m/s
    # A channel's bias (horizontal, vertical) counts as learned once it has been learned in flight
    # for BIAS_LEARNED_TIME (3 T: the observer then holds 80 % of a constant bias). Before that the
    # unlearned part of a bias up to the bound (BIAS_LIMIT_XY, BIAS_LIMIT_Z) is unknown: the
    # critically damped observer leaves the fraction r(t) = e^(-t/T) (1 + t/T) of a constant bias
    # after t of learning (1 at t = 0, 0.59 at 1.4 T, 0.2 at 3 T), so until learned the held bias's
    # sigma is at least bound / 3 * r(t) (_count_learning). 2 s after arming only 33-41 % of a
    # hover-thrust error had been learned, and a sigma sized to that (|bias| / 2) left the vehicle
    # 1.3-1.6 x 3 sigma off.
    BIAS_LEARNED_TIME = 3.0 * COMMAND_BIAS_TIME   # s
    # Held without GPS, the bias must stay right as the speed changes (fix round, review R-08b
    # B-1). It is mostly drag, which goes with the square of the airspeed: learned while
    # cruising at 10 m/s it held -1.9 m/s^2 after the GPS-loss HOVER had stopped the vehicle, and
    # the controller flew on at cruise speed. So, horizontally, the bias is also kept as it was
    # last learned below LOW_SPEED (the anchor: wind drag), and the bias held is scheduled between
    # the anchor and the last learned one by the square of the estimated speed: the learned bias
    # at the speed it was learned at, the anchor at or below LOW_SPEED (_held_bias). In hover it is
    # the learned bias itself. Without an anchor yet, it is zero (no wind). (Round 2: the vertical
    # bias is no longer scheduled, see VERTICAL_LEARN_SPEED; its anchor is the bias itself.)
    # Drag is also a vector along the airspeed: round 2 (review R-08B SF-1) turns the scheduled part
    # with the direction of travel, from the heading it was learned at to the estimated one. Held
    # as a fixed NED vector, it pushed the wrong way on the way back after the brake's overshoot,
    # and at 10.4 m/s the vehicle ran 35.9 m off in 20 s and 61.0 m in 40 s, still moving.
    LOW_SPEED = 1.0                       # m/s
    # And the held bias may be wrong by up to its own size (wind change, a drag law other than
    # quadratic): its velocity variance also grows by (max(|bias|, |anchor|) / BIAS_HOLD_SIGMAS)^2
    # per s^2 of outage. A constant acceleration error e gives a velocity error e t and a
    # position error e t^2 / 2; grown as a random walk (2 t dt per step) the position variance
    # reaches only sigma^2 t^4 / 6, so sigma = |bias| / 2: 3 sigma covers 1.5 times the velocity
    # error and 1.22 times the position error of the whole bias vanishing (with / 3, 0.82: the
    # position left the bound, test_covariance_covers_a_held_bias_that_vanishes).
    BIAS_HOLD_SIGMAS = 2.0
    # When nothing is fused at all (both sensor contracts violated) the covariance grows by
    # this many more times the step's process noise (the legacy 2 Q).
    DEAD_RECKONING_EXTRA_Q = 2.0
    # The position is flagged untrusted once its horizontal uncertainty
    # eph = sqrt(P_xx + P_yy) (PX4's eph convention) exceeds this (T4) ...
    POSITION_UNTRUSTED_EPH = 5.0  # m
    # ... or its vertical one, epv = sqrt(P_zz), exceeds this (round 2, NB-1: a hover-thrust error
    # not yet learned at take-off moves the vehicle vertically only): 3.5 m, about 5 / sqrt(2), the
    # per-axis sigma at which eph reaches its threshold. Taking off with the plant hovering at 0.728
    # and the tiers at 0.6, GPS lost 2 s after arming, it drops at a 3.7 m true error, 0.4 s before
    # ground contact (with 5 m: at 5.0 m, after contact).
    # Round 3 (review R-08B R2-SF-2): it is about the estimator's own height, which is what a
    # hover-thrust error not yet learned moves, so the published epv is tested only while no GPS z
    # position was used in this update (fused or reset; in pass-through, PX4's estimate is invalid or
    # its z_valid is False). A measured height is as good as its source says: in pass-through P_zz is
    # PX4's epv^2, and with a valid PX4 estimate reporting epv 4 m the position was untrusted on every
    # step of a normal flight (W4-06 maps untrusted to a GPS loss); PX4 flags a height it cannot use
    # with z_valid itself. In fusion mode the GPS height is gated and weighted by its own accuracy
    # (gps_noise), and with GPS the filter's epv stays below 1.5 m in the benchmarks. While the height
    # is measured, only the estimator's own part is tested: the glide's vertical offset from the
    # estimate, as eph counts the horizontal one (a return 3.5-5 m off glides untrusted for up to
    # 0.75 s, as at 883c9cd).
    POSITION_UNTRUSTED_EPV = 3.5  # m
    # Round 2 (review R-08B SF-3): an unseen wind change moves the vehicle relative to the estimate,
    # which assumes the drag it learned: the vehicle drifts toward moving with the new air, so its
    # velocity error approaches the change of the wind vector and stays within it. With the measured
    # wind (set_wind), without GPS velocity the horizontal speed envelope widens by the wind speed
    # (_speed_limit), and each horizontal velocity variance is at least (|wind - wind learned| / 3)^2,
    # the change since the bias was last learned (as W4-08's envelope, for the wind). A 6 m/s gust in
    # hover was 1.05 x 3 sigma in velocity, and position_trusted dropped only at a 6.2 m true error.
    # Round 3 (review R-08B R2-SF-1): without a wind measurement (set_wind(None): the ROS node feeds
    # none, and PX4's wind estimate cannot follow a new gust without GPS or an airspeed sensor) the
    # change is unseen, so it is taken as up to the gust limit: the envelope widens by the limit, and
    # each horizontal velocity variance is at least (limit / 3)^2 from the loss on, as if the change
    # came at once. That bounds the velocity error by the limit and the position error by the limit
    # times the outage time, where the gust may come at any moment. Unseen, a 6 m/s gust in hover was
    # 1.05 x 3 sigma in velocity and flagged at 6.18 m (5 m/s across a 10.4 m/s cruise: 1.14 / 1.22).
    # Now 0.26 / 0.46 and flagged at 1.70 s, 0.22 m (in the cruise 0.41 / 0.49). The cost: without a
    # wind sensor any outage is flagged untrusted after about 1.7 s (eph = sqrt(2) limit / 3 t reaches
    # 5 m), the same 8 s hover outage at 5.46 s with a sensor in a steady wind (a 3 m/s limit: 3.16 s).
    # UNSEEN_GUST_LIMIT, the default: 6 m/s, the largest unseen change the G1.6 cases fly, above the
    # largest step of the benchmarks' and the GPS-climb probe's wind profiles (4.9 m/s); the
    # contracts' wind_speed <= 15 m/s bounds the wind itself, not its change within one outage. Set
    # it from the airframe and site (constructor keyword gust_limit, or set_gust_limit); 0 restores
    # W4-08's envelope, which assumed still air. Nothing changes while a wind measurement is present.
    UNSEEN_GUST_LIMIT = 6.0       # m/s

    # mode='passthrough' (T7, decision D7): the accuracy keys in sensors['gps'] (PX4
    # vehicle_local_position: 1-sigma, eph and evh horizontal as sqrt(var_N + var_E), epv and evv
    # vertical) that give the covariance of PX4's position and velocity.
    MODES = ('fusion', 'passthrough')
    PASSTHROUGH_ACCURACY = {'gps_position': ('eph', 'epv'), 'gps_velocity': ('evh', 'evv')}

    # Smooth recovery (T5): while the GPS recovers (from any GPS row coming back after an
    # outage, or a gate reset, until the GPS position is fused again and the published
    # position has caught up), the published position moves at no more than this speed beyond
    # the estimated velocity, whatever moves the estimate, instead of jumping.
    MAX_RECOVERY_SPEED = 2.0  # m/s
    GPS_ROWS = frozenset(range(6))
    POSITION_ROWS = frozenset(range(3))
    # Reset (W4-08b, T2): while recovering, a channel (horizontal, vertical) whose published
    # position is more than RESET_OFFSET from the estimate, with the GPS position of that
    # channel used in this update, is not glided: it is reset to the measurement (position,
    # and velocity if measured), as PX4 does, and the reset is recorded (get_status:
    # xy_reset_counter / delta_xy, z_reset_counter / delta_z, the jump of the published
    # position) so that a controller can shift its setpoints by it. 5 m: a glide then hides
    # at most the error at which the position is already called untrusted
    # (POSITION_UNTRUSTED_EPH), and lasts at most 2.5 s at MAX_RECOVERY_SPEED; a larger real
    # error reaches the controller at once (before: a 52 m error took 26 s). Only for a return
    # after an outage, or an estimate already untrusted (fix round, R-08b S-1): a gate reset of a
    # trusted estimate glides, as a GPS glitch longer than the gate's 0.2 s ends with one.
    RESET_OFFSET = 5.0  # m, horizontal norm and vertical, each
    RESET_CHANNELS = (('xy', (0, 1)), ('z', (2,)))
    # In mode='passthrough', a change of PX4's own reset counter in sensors['gps'] (PX4
    # vehicle_local_position; interfaces.py) is a reset of that channel too, at any size.
    PX4_RESET_COUNTERS = {'xy': 'xy_reset_counter', 'z': 'z_reset_counter'}

    def __init__(self, contract_monitor: HierarchicalContractMonitor, *, mode: str = 'fusion',
                 gust_limit: float = UNSEEN_GUST_LIMIT,
                 no_gps_speed_limit: Optional[Tuple[float, float, float]] = None):
        """mode: 'fusion' (default) fuses GPS and IMU measurements; 'passthrough' (T7) takes
        PX4's own position and velocity estimate as the state (see update()).
        gust_limit: the largest wind change, m/s, assumed without a wind measurement
        (set_gust_limit; default UNSEEN_GUST_LIMIT, 6 m/s).
        no_gps_speed_limit: (x, y, z) m/s, the speed envelope without GPS velocity for this
        vehicle (W4-06, from the airframe); None keeps NO_GPS_SPEED_LIMIT."""
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, not {mode!r}")
        if no_gps_speed_limit is not None:
            limit = tuple(float(v) for v in no_gps_speed_limit)
            if len(limit) != 3 or not all(math.isfinite(v) and v > 0.0 for v in limit):
                raise ValueError(f"no_gps_speed_limit must be 3 finite speeds > 0 m/s, not {no_gps_speed_limit!r}")
            self.NO_GPS_SPEED_LIMIT = limit
        self.mode = mode
        self.contract_monitor = contract_monitor
        self.gust_limit = self.UNSEEN_GUST_LIMIT
        self.set_gust_limit(gust_limit)

        # State dimension
        self.n = 12

        # Initialize state
        self.x = np.zeros(self.n)  # State estimate
        self.P = np.eye(self.n) * 1.0  # Covariance (kept as the pairs' 2x2 blocks)

        # Process noise (motion model uncertainty)
        self.Q = np.diag([
            0.01, 0.01, 0.01,  # Position process noise
            0.1, 0.1, 0.1,     # Velocity process noise
            0.01, 0.01, 0.01,  # Attitude process noise
            0.1, 0.1, 0.1      # Angular rate process noise
        ])

        # Measurement noise (sensor quality)
        self.R_nominal = np.diag([
            1.0, 1.0, 1.0,     # GPS position noise
            0.1, 0.1, 0.1,     # GPS velocity noise
            0.01, 0.01, 0.01,  # IMU attitude noise
            0.05, 0.05, 0.05   # IMU rate noise
        ])

        self.R_degraded = self.R_nominal * 5.0  # Higher uncertainty when GPS bad

        self.dt = 0.02  # 50 Hz update rate
        self.last_update_time = 0.0

        # Sensor quality tracking
        self.sensor_quality = {
            'gps': {'satellites': 0, 'hdop': 100.0, 'valid': False},
            'imu': {'calibrated': False, 'temperature': 25.0, 'valid': False}
        }
        # The latest sensor-contract check (ContractMetrics), set by check_sensor_contracts,
        # and the latest estimator-contract check, set by update (T8)
        self.sensor_metrics: Optional[ContractMetrics] = None
        self.estimator_metrics: Optional[ContractMetrics] = None

        # What the last update() did: 'nominal' | 'degraded' | 'emergency', and per
        # measurement the state rows fused, rejected by the gate, or reset to it
        self.estimation_quality: Optional[str] = None
        self.last_fused: Dict[str, Tuple[int, ...]] = {}
        self.last_rejected: Dict[str, Tuple[int, ...]] = {}
        self.last_reset: Dict[str, Tuple[int, ...]] = {}
        # Rejects in a row per measurement (reset to 0 when it is accepted or absent)
        self.reject_count = {key: 0 for key in self.MEASUREMENT_ROWS}
        # Whether each measurement's innovation has been inside the gate once. Until then
        # the estimate is still converging from the initial guess (zeros, variance 1), so
        # the measurement is fused without gating, as before W4-08.
        self.initialized = {key: False for key in self.MEASUREMENT_ROWS}

        # T4: which velocity components the last update measured (the process noise of the
        # next predict depends on it), the step and process noise of the last predict, and
        # whether the published position is trusted
        self.velocity_observed = np.ones(3, dtype=bool)
        self.last_dt = self.dt
        self._last_q = self.Q.diagonal().tolist()
        self.position_trusted = True
        # W4-08b, T1: the acceleration set_command gave, for the next predict; whether the
        # last predict had a command; the learned bias, and the observer's own velocity
        # (None until the first command)
        self._command: Optional[np.ndarray] = None
        self.command_available = False
        self._step_accel: Optional[List[float]] = None
        self.command_bias = np.zeros(3)
        self._bias_velocity: Optional[List[float]] = None
        # Fix round (B-1): the bias's low-speed anchor, the speeds (horizontal, vertical) it was
        # last learned at, the largest speed per axis flown with GPS, the outage time per axis
        self.command_bias_anchor = np.zeros(3)
        self._bias_speed = [0.0, 0.0]
        self._speed_seen = [0.0, 0.0, 0.0]
        self._outage_time = [0.0, 0.0, 0.0]
        # Round 2 (review R-08B): per channel (horizontal, vertical) the time the bias has been
        # learned in flight, and the floor of its held sigma, bound / 3 * r(t) (NB-1)
        self._learned_time = [0.0, 0.0]
        self._unlearned_sigma = [self.BIAS_LIMIT_XY / 3.0, self.BIAS_LIMIT_Z / 3.0]
        # the unit vector of the horizontal velocity the bias was last learned at (SF-1)
        self._bias_heading: Optional[Tuple[float, float]] = None
        # the ground input, None until set_landed() is called (SF-2)
        self._landed: Optional[bool] = None
        # the measured wind (speed, direction), now and when the horizontal bias was last learned (SF-3)
        self._wind: Optional[Tuple[float, float]] = None
        self._wind_learned: Optional[Tuple[float, float]] = None
        # the hover thrust the commands are normalised with (H-3)
        self._hover_thrust: Optional[float] = None
        # T5: the published position is self.x[0:3] + glide_offset while it glides back
        # (None otherwise); whether the GPS is recovering; the GPS state rows (0-5) used in
        # the last update, and ever
        self.glide_offset: Optional[np.ndarray] = None
        self.recovering = False
        # Fix round (S-1): whether this recovery began with a GPS return after an outage (not
        # only a gate reset of a GPS that never left)
        self._recovery_after_outage = False
        self._gps_rows_offered_last = frozenset()
        self._gps_rows_last = frozenset()
        self._gps_rows_ever = set()
        # T2 (W4-08b): reset events, as PX4 reports them (counter, and the jump of the last
        # one); the measurements fused in this update [(row, value, variance R)]; PX4's last
        # reset counters seen (pass-through)
        self.reset_counter = {'xy': 0, 'z': 0}
        self.reset_delta = {'xy': np.zeros(2), 'z': 0.0}
        self._fused_values: List[Tuple[int, float, float]] = []
        self._px4_counters: Dict[str, Optional[float]] = {'xy': None, 'z': None}

        logger.info("Contract-Aware EKF initialized")

    # --- the covariance, as six 2x2 blocks ---------------------------------------------------

    @property
    def P(self) -> np.ndarray:
        """The 12x12 covariance, assembled from the pairs' blocks: a new, read-only array, so
        writing one element raises instead of being silently lost. Assign a whole matrix to
        change P; get_covariance() returns a writable copy."""
        P = self._assemble_P()
        P.flags.writeable = False
        return P

    def _assemble_P(self) -> np.ndarray:
        blocks = np.array(self._cov)
        P = np.zeros((self.n, self.n))
        P[self._FIRST, self._FIRST] = blocks[:, 0]
        P[self._FIRST, self._SECOND] = blocks[:, 1]
        P[self._SECOND, self._FIRST] = blocks[:, 1]
        P[self._SECOND, self._SECOND] = blocks[:, 2]
        return P

    @P.setter
    def P(self, value):
        value = np.asarray(value, dtype=float)
        if value.shape != (self.n, self.n):
            raise ValueError(f"P must be {self.n}x{self.n}, not {value.shape}")
        blocks = [[float(value[a, a]), float(value[a, b]), float(value[b, b])] for a, b in self.PAIRS]
        previous, self._cov = getattr(self, '_cov', None), blocks
        if not np.array_equal(self._assemble_P(), value):
            self._cov = previous
            raise ValueError("P must be symmetric and couple only the rows of a pair in PAIRS "
                             "(a quantity and its rate)")

    def set_command(self, accel_cmd: Optional[np.ndarray]):
        """The acceleration of the command just sent, for the next predict() (W4-08b, T1).

        NED, m/s^2, gravity included (estimation/command.py makes it from the final thrust).
        The next predict() that is not given accel_cmd itself uses it, once: a step without
        a new command predicts without one. None clears it. The core calls this after each
        control step, so that predict(dt) keeps its one-argument call.
        """
        self._command = None if accel_cmd is None else np.array(accel_cmd, dtype=float)

    def set_landed(self, landed: bool):
        """Whether the vehicle is on the ground (landed, or not yet flying), from the flight phases
        (round 2, review R-08B SF-2; PX4's vehicle_land_detected.landed).

        While landed the ground carries the vehicle, which the command model does not know: the
        command is not used (predict keeps the velocity, as without one), so nothing is learned
        into command_bias and the bias held after take-off holds no ground reaction. Once this has
        been called, it alone decides; before, the heuristic of GROUND_CLEARANCE does (it assumes
        that the NED origin is the ground). It holds until called again.
        W4-06b (review R-06 SF-2): while landed, a velocity component without a GPS velocity in the
        update is fused as zero (LANDED_VELOCITY_SIGMA), as PX4 does at rest on the ground.
        """
        self._landed = bool(landed)

    def set_wind(self, wind: Optional[Dict[str, any]]):
        """The measured wind (round 2, review R-08B SF-3): the raw sensor dict's 'wind', {'speed':
        m/s, 'direction': rad, the horizontal direction it blows toward, atan2(east, north), as the
        benchmarks write it; absent: 0}, or None when there is none. The core passes it every step.
        Without GPS velocity the horizontal speed envelope widens by the speed, and a change of the
        wind since the bias was learned raises the velocity variance (the comment at
        POSITION_UNTRUSTED_EPV).
        A missing, negative or non-finite speed counts as no measurement. It changes no estimate.
        Without a measurement (None, as the ROS node feeds today, or before the first call) a wind
        change is unseen and taken as up to gust_limit (round 3, review R-08B R2-SF-1; set_gust_limit)."""
        try:
            speed = float(wind['speed'])
            direction = float(wind.get('direction', 0.0) or 0.0)
        except (TypeError, KeyError, ValueError, AttributeError):
            self._wind = None
            return
        if math.isfinite(speed) and math.isfinite(direction) and speed >= 0.0:
            self._wind = (speed, direction)
        else:
            self._wind = None

    def set_gust_limit(self, gust_limit: float):
        """The largest change of the horizontal wind, m/s, that may come unseen during a GPS outage
        when there is no wind measurement (round 3, review R-08B R2-SF-1; UNSEEN_GUST_LIMIT, 6 m/s, by
        default). Without GPS velocity and without a measured wind, the horizontal speed envelope then
        widens by it and each horizontal velocity variance is at least (gust_limit / 3)^2. Set it from
        the airframe and site; 0 assumes still air (W4-08's envelope). With a wind measurement it is
        not used. A negative or non-finite value raises ValueError."""
        limit = float(gust_limit)
        if not (math.isfinite(limit) and limit >= 0.0):
            raise ValueError(f"gust_limit must be a finite speed >= 0 m/s, not {gust_limit!r}")
        self.gust_limit = limit

    def set_hover_thrust(self, hover_thrust: float):
        """The hover thrust the commands are normalised with (round 2, review R-08B H-3); the core
        passes the active tier's every step, with set_command.

        The command model scales the thrust by 1 / hover_thrust, so when the hover thrust changes in
        flight (tuning, a PX4 hover-thrust estimate, battery sag) the vertical bias learned with the
        old one is wrong by the change. In hover, where it was learned, the thrust is the true hover
        h with h / old = 1 + b / g (b = command_bias z, NED), so the bias the new value needs is
        (g + b) old / new - g, a shift of (g + b) (old / new - 1). It is applied to command_bias z
        and its anchor at once, instead of relearning it over 3 T; the learning state is kept. The
        first call only records the value. A non-positive or non-finite value is ignored.
        """
        if hover_thrust == self._hover_thrust:         # every step: unchanged
            return
        hover = float(hover_thrust)
        if not (math.isfinite(hover) and hover > 0.0):
            return
        old, self._hover_thrust = self._hover_thrust, hover
        if old is None:
            return
        shift = (GRAVITY + float(self.command_bias[2])) * (old / hover - 1.0)
        limit = self.BIAS_LIMIT_Z
        self.command_bias[2] = min(max(self.command_bias[2] + shift, -limit), limit)
        self.command_bias_anchor[2] = min(max(self.command_bias_anchor[2] + shift, -limit), limit)
        logger.info(f"EKF: hover thrust {old} -> {hover}; vertical bias shifted by {shift:.2f} m/s^2")

    def predict(self, dt: Optional[float] = None, *, accel_cmd: Optional[np.ndarray] = None):
        """
        Prediction step: propagate state forward using motion model

        Constant velocity and constant rates: each quantity += its rate * dt, and per pair
        P <- F P F' + Q with F = [[1, dt], [0, 1]].

        accel_cmd (W4-08b, T1): the NED acceleration the last command produces, m/s^2 with
        gravity (default: the one set_command gave since the last predict, if any). A
        velocity component the last update did not measure (no GPS velocity) is then
        propagated with it plus command_bias, v += a dt and p += v dt + a dt^2 / 2, and its
        variance grows by the mismatch noise (COMMAND_MISMATCH_PSD) instead of being held at
        the speed envelope. A measured component keeps the constant-velocity model, so with
        GPS nothing changes (the update of the step GPS velocity is lost adds the command
        that step's predict left out). Without a command, or with a non-finite one, or while
        set_landed(True) holds (round 2), the velocity is kept, as before. A command that is not
        3 numbers raises ValueError.
        """
        if dt is None:
            dt = self.dt
        dt = float(dt)
        command = self._command if accel_cmd is None else np.array(accel_cmd, dtype=float)
        self._command = None
        accel = None
        if command is not None:
            if command.shape != (3,):
                raise ValueError(f"accel_cmd has shape {command.shape}, expected (3,)")
            accel = command.tolist()
            if not (math.isfinite(accel[0]) and math.isfinite(accel[1]) and math.isfinite(accel[2])):
                accel = None
            elif self._landed:          # on the ground the ground carries it (set_landed, SF-2)
                accel = None
        self.command_available = accel is not None
        self._step_accel = accel

        x = self.x.tolist()
        if accel is None:
            for a, b in self.PAIRS:
                x[a] += dt * x[b]
        else:
            observed = self.velocity_observed.tolist()
            bias = self.command_bias.tolist()
            held = self._held_bias(x[3:6]) if not all(observed) else bias
            for j, (a, b) in enumerate(self.PAIRS):
                if j < 3 and not observed[j]:
                    acc = accel[j] + held[j]
                    x[a] += dt * (x[b] + 0.5 * dt * acc)
                    x[b] += dt * acc
                else:
                    x[a] += dt * x[b]
        self.x = np.array(x)
        self.x[self.YAW] = wrap_angle(self.x[self.YAW])
        if accel is None:                           # the bias observer restarts after a gap
            self._bias_velocity = None
        elif self._bias_velocity is not None:       # its own prediction
            w = self._bias_velocity
            self._bias_velocity = [w[i] + (accel[i] + bias[i]) * dt for i in range(3)]

        # Predict covariance, with the process noise of this step (T4)
        self.last_dt = dt
        q = self._process_noise(dt)
        self._last_q = q
        if accel is not None:
            for i in range(3):
                if not self.velocity_observed[i]:
                    self._outage_time[i] += dt
        for j, (a, b) in enumerate(self.PAIRS):
            paa, pab, pbb = self._cov[j]
            self._cov[j] = [paa + dt * (2.0 * pab + dt * pbb) + q[a], pab + dt * pbb, pbb + q[b]]

    def _process_noise(self, dt: float) -> List[float]:
        """The diagonal of process_noise(dt), as a list."""
        scale = dt / self.Q_REFERENCE_DT
        q = [v * scale for v in self.Q.diagonal().tolist()]
        for i in range(3):
            if not self.velocity_observed[i]:
                # with a command: the mismatch noise (T1, W4-08b), and the held bias's growing
                # error (fix round, B-1); without: held at the speed envelope instead
                # (_after_measurements)
                if self.command_available:
                    tau, sigma_b = self._outage_time[i], self._bias_hold_sigma(i)
                    q[3 + i] = self.COMMAND_MISMATCH_PSD * dt + sigma_b * sigma_b * dt * (2.0 * tau + dt)
                else:
                    q[3 + i] = 0.0
        return q

    def _bias_hold_sigma(self, i: int) -> float:
        """How fast the held bias's error may grow the velocity error of axis i, 1 sigma, m/s^2
        (fix round, B-1): max(|bias|, |anchor|) / BIAS_HOLD_SIGMAS, and at least the unlearned part
        of a bias up to the bound, bound / 3 * r(t) (round 2, NB-1; BIAS_LEARNED_TIME)."""
        held = max(abs(float(self.command_bias[i])), abs(float(self.command_bias_anchor[i])))
        return max(held / self.BIAS_HOLD_SIGMAS, self._unlearned_sigma[0 if i < 2 else 1])

    def _held_bias(self, velocity) -> List[float]:
        """The bias predict adds without GPS velocity. Horizontally (fix round, B-1): the anchor
        (learned below LOW_SPEED) plus f R (learned - anchor), f = (s^2 - L^2) / (s_l^2 - L^2) clipped
        to [0, 1], s the estimated speed |v_xy|, s_l the speed the bias was last learned at,
        L = LOW_SPEED; f = 1 if s_l <= L. Quadratic, as drag is in the airspeed; R turns it from the
        heading it was learned at to the estimated heading (round 2, SF-1), as drag turns with the
        velocity. Vertically the learned bias itself (round 2, NB-1: a hover-thrust error)."""
        b = self.command_bias.tolist()
        held = list(b)
        learned2 = self._bias_speed[0] * self._bias_speed[0]
        low = self.LOW_SPEED * self.LOW_SPEED
        if learned2 > low:
            anchor = self.command_bias_anchor.tolist()
            speed2 = velocity[0] * velocity[0] + velocity[1] * velocity[1]
            f = min(max((speed2 - low) / (learned2 - low), 0.0), 1.0)
            dx, dy = f * (b[0] - anchor[0]), f * (b[1] - anchor[1])
            if f > 0.0 and self._bias_heading is not None:
                speed = math.sqrt(speed2)
                ux, uy = self._bias_heading
                c = (ux * velocity[0] + uy * velocity[1]) / speed     # cos and sin of the turn
                s = (ux * velocity[1] - uy * velocity[0]) / speed
                dx, dy = c * dx - s * dy, s * dx + c * dy
            held[0], held[1] = anchor[0] + dx, anchor[1] + dy
        return held

    def _speed_limit(self, i: int) -> float:
        """The speed envelope of axis i: NO_GPS_SPEED_LIMIT, or the largest speed flown on it with
        GPS velocity if larger (fix round, B-1); horizontally plus the measured wind speed (round 2,
        SF-3: the vehicle may drift with the air), or without a measurement the gust limit (round 3,
        R2-SF-1)."""
        limit = max(self.NO_GPS_SPEED_LIMIT[i], self._speed_seen[i])
        if i < 2:
            limit += self.gust_limit if self._wind is None else self._wind[0]
        return limit

    def _wind_change(self) -> float:
        """|wind - wind learned|, m/s: the change of the measured wind vector since the horizontal
        bias was last learned (round 2, SF-3), 0 if the bias was learned without a measurement; and
        without a measurement now, the gust limit: an unseen change (round 3, R2-SF-1)."""
        if self._wind is None:
            return self.gust_limit
        if self._wind_learned is None:
            return 0.0
        (s1, d1), (s0, d0) = self._wind, self._wind_learned
        return math.sqrt(max(s1 * s1 + s0 * s0 - 2.0 * s1 * s0 * math.cos(d1 - d0), 0.0))

    def process_noise(self, dt: float) -> np.ndarray:
        """The process noise of a step of dt seconds (T4).

        self.Q scaled by dt / Q_REFERENCE_DT (before W4-08: self.Q whatever dt was), with no
        noise on a velocity component the last update did not measure: its variance is held at
        the speed envelope (NO_GPS_SPEED_LIMIT). The first predict after a GPS loss cannot know
        of it yet and adds the nominal velocity noise once (0.1 m^2/s^2 at 50 Hz); the envelope
        that the same update then sets is at least (limit / 3)^2 = 1 m^2/s^2, so it dominates.
        With a command (the last predict's, W4-08b) such a component gets
        COMMAND_MISMATCH_PSD * dt instead, and the envelope only caps it.
        """
        return np.diag(self._process_noise(dt))

    @property
    def last_Q(self) -> np.ndarray:
        """The process noise the last predict added (12x12, diagonal)."""
        return np.diag(self._last_q)

    def update_sensor_quality(self, sensors: Dict[str, any]):
        """
        Record the sensors' quality fields (the raw sensor dict keys are in interfaces.py).

        A missing 'gps' or 'imu' dict counts as an invalid sensor (W4-08): before,
        the last values were kept, so a GPS that disappeared from the dict stayed ok.
        """
        gps = sensors.get('gps') or {}
        self.sensor_quality['gps'] = {
            'satellites': gps.get('satellites', 0),
            'hdop': gps.get('hdop', 100.0),
            'valid': gps.get('valid', False)
        }

        imu = sensors.get('imu') or {}
        self.sensor_quality['imu'] = {
            'calibrated': imu.get('calibrated', False),
            'temperature': imu.get('temperature', 25.0),
            'valid': imu.get('valid', False)
        }

    def check_sensor_contracts(self, timestamp: float) -> Tuple[bool, bool]:
        """
        Check the sensors against the sensor contract the monitor holds.

        Returns (gps_ok, imu_ok), from the contract's limits (estimation/sensor_limits.py,
        W4-08; before, the literals 6 satellites and HDOP < 2.0, and "calibrated" alone):
        - gps_ok: the GPS is flagged valid, satellites >= the contract's minimum (6)
          and HDOP <= its maximum (5.0);
        - imu_ok: the IMU is flagged valid and calibrated, and its temperature is in
          the contract's range (5 to 55 degrees C).
        It also records the sensor contract's runtime check with the monitor, now with
        the contract's own variables (gps_satellites, gps_hdop, imu_temperature,
        imu_calibrated; before, an 'imu_temperature_stable' the contract does not
        have, so its assumptions never held).
        """
        limits = sensor_limits(self.contract_monitor)
        gps = self.sensor_quality['gps']
        imu = self.sensor_quality['imu']
        sensor_state = {
            'gps_satellites': float(gps['satellites']),
            'gps_hdop': float(gps['hdop']),
            'imu_temperature': float(imu['temperature']),
            'imu_calibrated': 1.0 if imu['calibrated'] else 0.0,
        }

        self.sensor_metrics = self.contract_monitor.monitor_runtime(
            component="sensors",
            values=sensor_state,
            timestamp=timestamp
        )

        # NaN fails every comparison, so a NaN field counts as not ok
        gps_ok = (bool(gps['valid'])
                  and sensor_state['gps_satellites'] >= limits.min_satellites
                  and sensor_state['gps_hdop'] <= limits.max_hdop)
        imu_ok = (bool(imu['valid'])
                  and limits.imu_calibrated[0] <= sensor_state['imu_calibrated'] <= limits.imu_calibrated[1]
                  and limits.min_imu_temperature <= sensor_state['imu_temperature']
                  <= limits.max_imu_temperature)

        return gps_ok, imu_ok

    def _components(self, key: str, measurements: Dict[str, np.ndarray],
                    gps: Dict[str, any]) -> Optional[List[Tuple[int, float]]]:
        """[(state row, value)] of one measurement's usable components, or None.

        A component is usable if it is present and finite and no validity flag marks it
        invalid (GPS_AXIS_FLAGS). Before W4-08 a missing measurement was fused as zeros.
        """
        value = measurements.get(key)
        if value is None:
            return None
        z = np.asarray(value, dtype=float)
        if z.shape != (3,):
            raise ValueError(f"measurement {key!r} has shape {z.shape}, expected (3,)")
        dropped = set()
        for flag, components in self.GPS_AXIS_FLAGS.get(key, {}).items():
            if not gps.get(flag, True):
                dropped.update(components)
        rows = self.MEASUREMENT_ROWS[key]
        found = [(rows[i], v) for i, v in enumerate(z.tolist()) if i not in dropped and math.isfinite(v)]
        return found or None

    def _variance(self, row: int) -> float:
        j, k = self._SLOT[row]
        return self._cov[j][2 * k]

    # W4-06 fix round (review R-06 SF-2; a declared exception of W4-06b): while set_landed(True), a
    # velocity component without a GPS (or PX4) velocity in this update is fused as zero, with this
    # sigma, as PX4's EKF2 fuses zero velocity at rest on the ground. Without it, after a landing
    # without GPS the velocity the dead reckoning had at touchdown stayed (-7.55 or +11.9 m/s) and
    # the estimate ran 256-600 m away while the vehicle stood on the ground.
    LANDED_VELOCITY_SIGMA = 0.1   # m/s

    def _fuse_landed_velocity(self):
        """Fuse v = 0 on each velocity component no GPS velocity was used for in this update (while
        set_landed(True)); a scalar Kalman update in its pair's block, as _fuse does."""
        used = set(self.last_fused.get('gps_velocity', ())) | set(self.last_reset.get('gps_velocity', ()))
        r = self.LANDED_VELOCITY_SIGMA ** 2
        for row in (3, 4, 5):
            if row in used:
                continue
            j, _ = self._SLOT[row]
            a, b = self.PAIRS[j]
            paa, pab, pbb = self._cov[j]
            s = pbb + r
            ka, kb = pab / s, pbb / s
            y = 0.0 - float(self.x[b])
            self._cov[j] = [paa - ka * pab, pab - kb * pab, pbb - kb * pbb]
            self.x[a] += ka * y
            self.x[b] += kb * y

    def _set_row(self, row: int, value: float, variance: float):
        """Set one state row to a value, with a variance and no correlation (reset, pass-through)."""
        j, k = self._SLOT[row]
        self.x[row] = value
        self._cov[j][2 * k] = variance
        self._cov[j][1] = 0.0

    def _reset(self, key: str, components, r: Dict[int, float], nis: float):
        """Set a measurement's rows to it (T2): variance RESET_VARIANCE_FACTOR * R, no correlation."""
        for row, value in components:
            self._set_row(row, value, r[row] * self.RESET_VARIANCE_FACTOR)
        self.x[self.YAW] = wrap_angle(self.x[self.YAW])
        logger.warning(f"EKF: {key} rejected {self.GATE_RESET_COUNT} times in a row "
                       f"(NIS {nis:.1f} > {self.CHI2_GATE[len(components)]:.1f}); "
                       f"state reset to the measurement")

    def _fuse(self, measurements: Dict[str, np.ndarray], sensors: Dict[str, any],
              keys: Tuple[str, ...], R: np.ndarray):
        """One Kalman update with the usable, gated measurements among `keys` (T1-T3).

        Only the components that are present, finite and not flagged invalid are used
        (_components); nothing is fused for the others. Each measurement is then gated on
        its normalised innovation (CHI2_GATE): a rejected one is not fused, and after
        GATE_RESET_COUNT rejects in a row its rows are reset to it (_reset), since then the
        measurement is right and the estimate is wrong. A measurement is gated only once its
        innovation has been inside the gate: before that the estimate is still converging
        from the initial guess.
        The accepted components are fused one at a time (scalar updates, which equal the
        joint update since R is diagonal), each in its pair's 2x2 block.
        """
        gps = sensors.get('gps') or {}
        r_all = R.diagonal().tolist()
        if 'gps_position' in keys:
            r_all[0:6] = self.gps_noise(gps, r_all[0:6])
        x = self.x.tolist()
        accepted = []
        for key in self.MEASUREMENT_ROWS:
            components = self._components(key, measurements, gps) if key in keys else None
            if components is None:
                self.reject_count[key] = 0
                continue
            rows = tuple(row for row, _ in components)
            # Normalised innovation squared, heading wrapped (T3); S is diagonal here
            nis = 0.0
            for row, value in components:
                y = value - x[row]
                if row == self.YAW:
                    y = wrap_angle(y)
                nis += y * y / (self._variance(row) + r_all[row])
            inside = nis <= self.CHI2_GATE[len(components)]
            if inside or not self.initialized[key]:
                self.reject_count[key] = 0
                self.initialized[key] = self.initialized[key] or inside
                accepted.extend((row, value, r_all[row]) for row, value in components)
                self.last_fused[key] = rows
            elif self.reject_count[key] + 1 < self.GATE_RESET_COUNT:
                self.reject_count[key] += 1
                self.last_rejected[key] = rows
            else:
                self.reject_count[key] = 0
                self._reset(key, components, {row: r_all[row] for row in rows}, nis)
                x = self.x.tolist()
                self.last_reset[key] = rows

        self._fused_values = accepted              # for a reset on return (T2, W4-08b)
        # Scalar Kalman updates, in measurement order (a pair's quantity before its rate)
        for row, value, r in accepted:
            j, k = self._SLOT[row]
            a, b = self.PAIRS[j]
            paa, pab, pbb = self._cov[j]
            if k == 0:                      # the quantity is measured: H = [1, 0]
                y = value - x[a]
                if a == self.YAW:
                    y = wrap_angle(y)
                s = paa + r
                ka, kb = paa / s, pab / s
                self._cov[j] = [paa - ka * paa, pab - ka * pab, pbb - kb * pab]
            else:                           # its rate is measured: H = [0, 1]
                y = value - x[b]
                s = pbb + r
                ka, kb = pab / s, pbb / s
                self._cov[j] = [paa - ka * pab, pab - kb * pab, pbb - kb * pbb]
            x[a] += ka * y
            x[b] += kb * y
        if accepted:
            self.x = np.array(x)
            self.x[self.YAW] = wrap_angle(self.x[self.YAW])

    def gps_noise(self, gps: Dict[str, any], nominal: List[float]) -> List[float]:
        """The GPS measurement noise of this update: variances of x, y, z, vx, vy, vz (S-3).

        Each is at least the nominal value, and grows with the reported accuracy, so that a
        fix the sensor contract accepts is gated on the noise it actually has:
        - position: eph^2 / 2 for x and y and epv^2 for z when the GPS reports eph / epv
          (PX4's convention, as in pass-through); otherwise (HDOP x UERE)^2 / 2 per axis,
          the sensor contract's predicted position_meas_error (HDOP x UERE is the horizontal
          RMS error, so half its square per axis; z gets the same, as there is no VDOP);
        - velocity: evh^2 / 2 and evv^2 when reported, otherwise the contract's
          velocity_meas_error squared.
        With HDOP 0.8 (UERE 1.5 m: 0.72 m^2) the nominal 1 m^2 is kept, so nominal flight is
        unchanged; at HDOP 5, 28 m^2. Before, R was 1 m^2 whatever the HDOP, and with 3 m of
        noise 58 % of the fixes were rejected.
        """
        bounds = self.sensor_metrics.predicted_bounds if self.sensor_metrics is not None else {}
        pme = bounds.get('position_meas_error_max', 0.0)
        vme = bounds.get('velocity_meas_error_max', 0.0)
        position_var = pme * pme / 2.0
        velocity_var = vme * vme
        reported = [self._accuracy_variance(gps, 'eph', 2.0, position_var),
                    self._accuracy_variance(gps, 'eph', 2.0, position_var),
                    self._accuracy_variance(gps, 'epv', 1.0, position_var),
                    self._accuracy_variance(gps, 'evh', 2.0, velocity_var),
                    self._accuracy_variance(gps, 'evh', 2.0, velocity_var),
                    self._accuracy_variance(gps, 'evv', 1.0, velocity_var)]
        return [max(n, r) for n, r in zip(nominal, reported)]

    def _pass_through(self, measurements: Dict[str, np.ndarray], sensors: Dict[str, any]):
        """mode='passthrough' (T7): PX4's position and velocity become the state.

        measurements['gps_position'] / ['gps_velocity'] are then PX4's own estimate (the node
        sends vehicle_local_position). A component is taken if sensors['gps']['valid'] is set
        and the component is usable as in fusion mode (present, finite, its per-axis flag not
        False): its state row is set to it, its correlations are cleared, and its variance
        comes from PX4's accuracy keys: eph^2 / 2 for x and y, epv^2 for z (evh, evv for the
        velocity). A missing, non-finite or negative accuracy falls back to R_nominal's
        variance. The sensor contract (satellites, HDOP) does not decide this: PX4's estimate
        may be valid without GPS, and its own flags and accuracies say how good it is. An
        invalid component is not used: its row is predicted on, as without GPS in fusion mode.
        """
        gps = sensors.get('gps') or {}
        if not gps.get('valid', False):
            return
        r_nominal = self.R_nominal.diagonal().tolist()
        for key, (horizontal, vertical) in self.PASSTHROUGH_ACCURACY.items():
            components = self._components(key, measurements, gps)
            if components is None:
                continue
            first = self.MEASUREMENT_ROWS[key][0]
            variance = [self._accuracy_variance(gps, horizontal, 2.0, r_nominal[first]),
                        self._accuracy_variance(gps, horizontal, 2.0, r_nominal[first + 1]),
                        self._accuracy_variance(gps, vertical, 1.0, r_nominal[first + 2])]
            for row, value in components:
                self._set_row(row, value, variance[row - first])
            self.last_fused[key] = tuple(row for row, _ in components)

    @staticmethod
    def _accuracy_variance(gps: Dict[str, any], name: str, axes: float, fallback: float) -> float:
        """Per-axis variance from a 1-sigma accuracy over `axes` axes (sigma^2 / axes), or fallback."""
        sigma = gps.get(name)
        try:
            sigma = float(sigma)
        except (TypeError, ValueError):
            return float(fallback)
        if not np.isfinite(sigma) or sigma < 0.0:
            return float(fallback)
        return sigma * sigma / axes

    def update(self,
               measurements: Dict[str, np.ndarray],
               sensors: Dict[str, any],
               timestamp: float) -> Tuple[np.ndarray, bool]:
        """
        Main update function with contract-based sensor fusion

        The sensor contracts choose which sensors may be fused (unchanged):
        - both ok ("nominal"): GPS position and velocity, IMU attitude and rates, R_nominal
          (the GPS part raised to the reported accuracy, gps_noise);
        - IMU ok only ("degraded"): IMU attitude and rates, R_degraded;
        - otherwise ("emergency"): nothing, and the covariance grows by 2 Q more.
        Of those, only the components that are present, finite, not flagged invalid
        and inside the innovation gate are fused (_fuse). In mode='passthrough' the GPS
        rows are not fused: PX4's position and velocity are taken as they are, when
        flagged valid, with their eph / epv covariance (_pass_through, T7). Then (_after_measurements):
        an unmeasured velocity keeps its value with the speed-envelope variance (T4), the
        position is flagged untrusted once eph > POSITION_UNTRUSTED_EPH (T4), and a
        GPS that comes back (any row, either mode) glides in at <= MAX_RECOVERY_SPEED (T5),
        unless the offset exceeds RESET_OFFSET: then it is reset, with a reset event
        (W4-08b, T2).

        Returns: (state_estimate, estimation_contract_satisfied); the state is the
        published one, as get_state()
        """
        # Update sensor quality
        self.update_sensor_quality(sensors)

        # Check sensor contracts
        gps_ok, imu_ok = self.check_sensor_contracts(timestamp)

        # Contract-based fusion strategy
        self.last_fused, self.last_rejected, self.last_reset = {}, {}, {}
        self._fused_values = []
        # the filter's own position uncertainty before this update's measurements, per reset
        # channel (fix round, S-1): eph and sqrt(P_zz) of the prediction
        self._own_sigma_before = {'xy': math.sqrt(self._cov[0][0] + self._cov[1][0]),
                                  'z': math.sqrt(self._cov[2][0])}
        published_before = self._published_position()
        if gps_ok and imu_ok:
            keys, R, estimation_quality = tuple(self.MEASUREMENT_ROWS), self.R_nominal, "nominal"
        elif imu_ok:
            keys, R, estimation_quality = ('imu_attitude', 'imu_rates'), self.R_degraded, "degraded"
        else:
            keys, R, estimation_quality = (), None, "emergency"
        if self.mode == 'passthrough':
            keys = tuple(key for key in keys if key not in self.PASSTHROUGH_ACCURACY)
        if keys:
            self._fuse(measurements, sensors, keys, R)
        else:
            for key in self.reject_count:
                self.reject_count[key] = 0
            # Dead reckoning: prediction already done in predict step; increase uncertainty
            extra = self.DEAD_RECKONING_EXTRA_Q
            for j, (a, b) in enumerate(self.PAIRS):
                self._cov[j][0] += self._last_q[a] * extra
                self._cov[j][2] += self._last_q[b] * extra
        px4_counters = {}
        if self.mode == 'passthrough':
            self._pass_through(measurements, sensors)
            px4_counters = self._px4_reset_counters(sensors)
        if self._landed:
            self._fuse_landed_velocity()
        self._after_measurements(published_before, px4_counters)
        if estimation_quality != self.estimation_quality:
            log = logger.warning if estimation_quality == "emergency" else logger.info
            log(f"EKF fusion: {self.estimation_quality} -> {estimation_quality}")
            self.estimation_quality = estimation_quality

        # Check estimator contract (T8)
        metrics = self.contract_monitor.monitor_runtime(
            component="estimator",
            values=self.estimator_contract_values(),
            timestamp=timestamp
        )
        self.estimator_metrics = metrics

        logger.debug(f"EKF update: {estimation_quality}, contract: {metrics.assumptions_met}")

        return self._published_state(), metrics.guarantees_met

    # The estimator contract's inputs, from the sensor contract's predicted bounds (T8)
    MEAS_ERROR_INPUTS = ('position_meas_error', 'velocity_meas_error', 'rate_meas_error', 'attitude_meas_error')

    def estimator_contract_values(self) -> Dict[str, float]:
        """The values update() checks the estimator contract with (contracts/library.py, EKF_Estimator).

        - Outputs: position_error, velocity_error, attitude_error, the RMS error magnitude
          the published covariance implies, sqrt(trace(P_block)) in m, m/s and rad: the
          same position_error the switching policy feeds the controller contracts
          (switching_policy.py). Before W4-08: the Frobenius norm of each covariance block,
          i.e. a variance (m^2, ...), against bounds in m.
        - Inputs: position_meas_error, velocity_meas_error, rate_meas_error and
          attitude_meas_error, the sensor contract's predicted bounds for the latest sensor
          check (HDOP x UERE, ...). Before W4-08 none was passed, so the contract's
          assumptions never held and its relational bounds lost their input term.
        """
        cov = self._cov
        position_var = cov[0][0] + cov[1][0] + cov[2][0]
        if self.glide_offset is not None:       # get_covariance's P + d d' (T5)
            position_var += float(self.glide_offset @ self.glide_offset)
        values = {
            'position_error': math.sqrt(position_var),
            'velocity_error': math.sqrt(cov[0][2] + cov[1][2] + cov[2][2]),
            'attitude_error': math.sqrt(cov[3][0] + cov[4][0] + cov[5][0]),
        }
        bounds = self.sensor_metrics.predicted_bounds if self.sensor_metrics is not None else {}
        for name in self.MEAS_ERROR_INPUTS:
            if f'{name}_max' in bounds:
                values[name] = float(bounds[f'{name}_max'])
        return values

    def _after_measurements(self, published_before: np.ndarray, px4_counters=None):
        """Book-keeping after an update's measurements (T4, T5; W4-08b T1, T2).

        - The velocity components measured in this update set the next step's process noise,
          and an unmeasured one gets the speed-envelope variance (NO_GPS_SPEED_LIMIT).
        - Glide (T5): the GPS starts recovering when any GPS state row (position or velocity,
          in either mode) is used in this update after an update without it, having been used
          before (not the very first fix), or when the GPS position is reset by the gate. Per
          row, so a horizontal return while z stayed valid (PX4's xy_valid) counts, and so
          does a velocity that comes back while the position is still gated. While recovering,
          the published position moves from where the prediction put it toward the estimate by
          at most MAX_RECOVERY_SPEED * dt per step, whatever moved the estimate. Recovery ends
          when the published position has caught up and the GPS position was fused (not
          rejected) in this update. The filter itself takes the measurements in full: only
          what is published glides, and get_covariance() adds the remaining offset to the
          position covariance, so the covariance stays honest.
        - Reset (W4-08b, T2): a channel whose offset exceeds RESET_OFFSET is reset instead of
          glided (_reset_on_return), and so is one PX4 reports reset (px4_counters).
        - The position is trusted while the published eph <= POSITION_UNTRUSTED_EPH and, without a
          GPS height in this update, the published epv <= POSITION_UNTRUSTED_EPV; with one, while the
          glide's vertical offset is within it (round 2, NB-1; round 3, R2-SF-2).
        """
        used = set()
        for key in ('gps_position', 'gps_velocity'):
            used.update(self.last_fused.get(key, ()), self.last_reset.get(key, ()))
        observed_before = self.velocity_observed
        self.velocity_observed = np.array([row in used for row in (3, 4, 5)])
        if self.command_available:
            dt = self.last_dt
            for i in range(3):
                if observed_before[i] and not self.velocity_observed[i]:
                    # T1, the step GPS velocity is lost: this step's predict still kept the
                    # velocity (it was measured until now), so add the command it left out
                    acc = self._step_accel[i] + float(self.command_bias[i])
                    self.x[3 + i] += acc * dt
                    self.x[i] += 0.5 * acc * dt * dt
        wind_floor = None
        for i in range(3):          # T4, S-1: an unmeasured velocity's error is bounded by the envelope
            if self.velocity_observed[i]:
                self._outage_time[i] = 0.0
                self._speed_seen[i] = max(self._speed_seen[i], abs(float(self.x[3 + i])))
            else:
                bound = (abs(float(self.x[3 + i])) + self._speed_limit(i)) / 3.0
                if self.command_available:
                    # T1 (W4-08b): grown by the mismatch noise in predict; the envelope caps
                    # it, keeping the correlation coefficient (so the block stays positive).
                    # Not below the held bias's own term (fix round, B-1): a wrong bias drives the
                    # vehicle, through the controller, beyond the speeds of the envelope
                    paa, pab, pbb = self._cov[i]
                    cap = max(bound, self._bias_hold_sigma(i) * self._outage_time[i])
                    if i < 2:
                        # Round 2 (SF-3): at least the wind's change since the bias was learned
                        if wind_floor is None:
                            wind_floor = self._wind_change() / 3.0
                        if wind_floor > cap:
                            cap = wind_floor
                        if pbb < wind_floor * wind_floor:       # raising a variance keeps P >= 0
                            pbb = self._cov[i][2] = wind_floor * wind_floor
                    if pbb > cap * cap:
                        self._cov[i] = [paa, pab * cap / math.sqrt(pbb), cap * cap]
                else:
                    self._cov[i][2] = max(self._cov[i][2], bound * bound)

        returned = (used - self._gps_rows_last) & self._gps_rows_ever
        if returned or 'gps_position' in self.last_reset:
            if not self.recovering:
                logger.info(f"EKF: GPS back on state rows {sorted(returned) or 'reset'}; the published "
                            f"position glides at <= {self.MAX_RECOVERY_SPEED} m/s")
                self._recovery_after_outage = False
            self.recovering = True
        # A return after an outage: a GPS row offered again (fused, gated or reset) that was not
        # offered at all in the last update (absent, invalid, or the contract violated). Rows the
        # gate rejected were offered: a glitch is not an outage (fix round, S-1). So an outage whose
        # first returning fixes are gated is taken for a glitch too (round 2, review R-08B NIT-4):
        # the gate's reset after 10 rejects then glides instead of resetting, unless the filter's
        # own sigma before it exceeded POSITION_UNTRUSTED_EPH (_reset_on_return), which it does
        # after about 3 s without GPS. Such a short outage glides an offset of at most about 5 m.
        offered = set(used)
        for key in ('gps_position', 'gps_velocity'):
            offered.update(self.last_rejected.get(key, ()))
        if self.recovering and (offered - self._gps_rows_offered_last) & self._gps_rows_ever:
            self._recovery_after_outage = True
        self._gps_rows_offered_last = frozenset(offered)
        snapped = self._reset_on_return(published_before, used, px4_counters or {})
        if self.recovering:
            offset = published_before - self.x[0:3]
            for channel, rows in self.RESET_CHANNELS:
                if channel in snapped:
                    offset[list(rows)] = 0.0        # reset: published as it is, not glided
            limit = self.MAX_RECOVERY_SPEED * self.last_dt
            distance = float(np.linalg.norm(offset))
            self.glide_offset = offset * (1.0 - limit / distance) if distance > limit else None
            if (self.glide_offset is None and used & self.POSITION_ROWS
                    and 'gps_position' not in self.last_rejected):
                self.recovering = False
                self._recovery_after_outage = False
        self._gps_rows_last = frozenset(used)
        self._gps_rows_ever |= used
        if self.command_available:          # after a reset, so the reset itself teaches nothing
            self._observe_command_bias(observed_before)

        # round 3, R2-SF-2: with the height measured, only the glide's own offset from it is tested
        # against POSITION_UNTRUSTED_EPV, not the measurement's accuracy
        if 2 in used:
            vertical = self.glide_offset is None or abs(float(self.glide_offset[2])) <= self.POSITION_UNTRUSTED_EPV
        else:
            vertical = self._epv() <= self.POSITION_UNTRUSTED_EPV
        self.position_trusted = bool(vertical and self._eph() <= self.POSITION_UNTRUSTED_EPH)

    def _px4_reset_counters(self, sensors: Dict[str, any]) -> Dict[str, float]:
        """PX4's reset counters in sensors['gps'] (pass-through, T2): {channel: value} of those
        present and finite."""
        gps = sensors.get('gps') or {}
        counters = {}
        for channel, key in self.PX4_RESET_COUNTERS.items():
            try:
                value = float(gps.get(key))
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                counters[channel] = value
        return counters

    def _reset_on_return(self, published_before: np.ndarray, used, px4_counters) -> Tuple[str, ...]:
        """Reset the channels too far from the GPS to glide back (T2, W4-08b); returns them.

        A channel ('xy': x and y; 'z') whose GPS position rows are used in this update is
        reset if, while recovering, its published position is more than RESET_OFFSET from the
        estimate (horizontal norm; vertical distance) and either the recovery began with a GPS
        return after an outage (a row offered again after an update without it; a gated row was
        offered) or the filter's own uncertainty of the channel before this update exceeded
        POSITION_UNTRUSTED_EPH (its own: the glide offset itself does not count) - a gate reset of
        a trusted estimate glides, since a GPS glitch longer than 0.2 s ends with one (fix round,
        review R-08b S-1) - or if PX4's reset counter of it changed
        since the last update that used it (pass-through: px4_counters). Reset: the channel's
        position rows fused in this update, and its velocity rows if fused, are set to the
        measurement, variance R, no correlation (rows the gate reset already are, with 10 R;
        in pass-through they are PX4's). The published position then jumps by
        delta = estimate - published_before: reset_counter[channel] += 1 and
        reset_delta[channel] = delta (get_status), as PX4's xy_reset_counter / delta_xy.
        """
        if not (self.recovering or px4_counters):
            return ()
        snapped = []
        offset = published_before - self.x[0:3]
        for channel, rows in self.RESET_CHANNELS:
            if not all(row in used for row in rows):
                continue
            px4_reset = False
            if channel in px4_counters:
                last, self._px4_counters[channel] = self._px4_counters[channel], px4_counters[channel]
                px4_reset = last is not None and px4_counters[channel] != last
            untrusted = self._own_sigma_before[channel] > self.POSITION_UNTRUSTED_EPH
            far = (self.recovering and (self._recovery_after_outage or untrusted)
                   and float(np.linalg.norm(offset[list(rows)])) > self.RESET_OFFSET)
            if not (far or px4_reset):
                continue
            fused = {row: (value, r) for row, value, r in self._fused_values if row < 6}
            for row in rows + tuple(row + 3 for row in rows):
                if row in fused:
                    self._set_row(row, *fused[row])
            delta = self.x[list(rows)] - published_before[list(rows)]
            self.reset_counter[channel] += 1
            self.reset_delta[channel] = delta.copy() if channel == 'xy' else float(delta[0])
            snapped.append(channel)
            logger.info(f"EKF: {channel} position reset by {np.round(delta, 2).tolist()} m "
                           f"({'PX4 reset' if px4_reset else 'GPS back beyond the glide'}); "
                           f"{channel}_reset_counter = {self.reset_counter[channel]}")
        return tuple(snapped)

    def _observe_command_bias(self, observed_before: np.ndarray):
        """Learn command_bias from the fused velocity (T1, W4-08b).

        Per axis, an alpha-beta observer: its velocity w was predicted with the command plus
        the bias (predict); here the error e = v - w against the filter's velocity corrects
        w += 2 (dt / T) e and the bias += (dt / T^2) e, T = COMMAND_BIAS_TIME (critically
        damped, natural frequency 1 / T). Only while GPS velocity is fused on the axis, in
        this update and the one before: otherwise w restarts from the filter's velocity and
        the bias is held, so neither an outage nor the correction at the return teaches it.
        The observer also starts from the filter's velocity at the first command, or after
        a step without one. Not learned where the vehicle may be on the ground (set_landed, or
        without it z within GROUND_CLEARANCE of 0 or a command below half the hover's specific
        force), and clipped to BIAS_LIMIT_XY (horizontal norm) and BIAS_LIMIT_Z (fix round, S-2).
        Round 2: the vertical axis is learned only while |v_z| < VERTICAL_LEARN_SPEED, and the
        learning time per channel is counted (BIAS_LEARNED_TIME; NB-1).
        Kept with the horizontal bias: the heading it was learned at (SF-1).
        And the wind it was learned at (SF-3).
        """
        dt, T = self.last_dt, self.COMMAND_BIAS_TIME
        if self._landed is None:    # the heuristic: the NED origin is the ground (GROUND_CLEARANCE)
            grounded = (self.x[2] > -self.GROUND_CLEARANCE
                        or self._step_accel[2] > 0.5 * GRAVITY)
        else:
            grounded = self._landed
        fresh = self._bias_velocity is None or grounded
        v = self.x[3:6].tolist()
        w = v if fresh else list(self._bias_velocity)
        bias = self.command_bias.tolist()
        steady = -self.VERTICAL_LEARN_SPEED < v[2] < self.VERTICAL_LEARN_SPEED
        learned = 0                     # bit i: axis i learned in this update
        for i in range(3):
            if self.velocity_observed[i] and observed_before[i] and not fresh and (i < 2 or steady):
                e = v[i] - w[i]
                w[i] += 2.0 * dt / T * e
                bias[i] += dt / (T * T) * e
                learned |= 1 << i
            else:
                w[i] = v[i]
        horizontal = math.hypot(bias[0], bias[1])
        if horizontal > self.BIAS_LIMIT_XY:
            bias[0] *= self.BIAS_LIMIT_XY / horizontal
            bias[1] *= self.BIAS_LIMIT_XY / horizontal
        bias[2] = min(max(bias[2], -self.BIAS_LIMIT_Z), self.BIAS_LIMIT_Z)
        self._bias_velocity = w
        self.command_bias = np.array(bias)
        if not learned:
            return
        anchor = self.command_bias_anchor.tolist()
        if learned & 3 == 3:            # the speed, heading and wind it was learned at, the anchor (B-1)
            speed = math.hypot(v[0], v[1])
            self._bias_speed[0] = speed
            if speed < self.LOW_SPEED:
                anchor[0], anchor[1] = bias[0], bias[1]
            else:
                self._bias_heading = (v[0] / speed, v[1] / speed)
            self._wind_learned = self._wind
            self._learned_time[0] += dt
            if self._unlearned_sigma[0] > 0.0:
                self._count_learning(0)
        if learned & 4:                 # the vertical bias is its own anchor (round 2, NB-1)
            self._bias_speed[1] = abs(v[2])
            anchor[2] = bias[2]
            self._learned_time[1] += dt
            if self._unlearned_sigma[1] > 0.0:
                self._count_learning(1)
        self.command_bias_anchor = np.array(anchor)

    def _count_learning(self, channel: int):
        """The floor of a channel's held sigma after its learning time t: bound / 3 * e^(-t/T)
        (1 + t/T) (round 2, NB-1; BIAS_LEARNED_TIME), 0 once learned: from about 1.4 T on,
        |bias| / BIAS_HOLD_SIGMAS already covers the residual r b of a constant bias b, since the
        learned (1 - r) b gives 3 sigma = 1.5 (1 - r) |b| >= r |b|."""
        t = self._learned_time[channel]
        x = t / self.COMMAND_BIAS_TIME
        bound = self.BIAS_LIMIT_XY if channel == 0 else self.BIAS_LIMIT_Z
        self._unlearned_sigma[channel] = (bound / 3.0 * math.exp(-x) * (1.0 + x)
                                          if t < self.BIAS_LEARNED_TIME else 0.0)

    def _eph(self) -> float:
        """sqrt(P_xx + P_yy) of the published position (get_covariance), in m."""
        var = self._cov[0][0] + self._cov[1][0]
        if self.glide_offset is not None:
            var += float(self.glide_offset[0] ** 2 + self.glide_offset[1] ** 2)
        return math.sqrt(var)

    def _epv(self) -> float:
        """sqrt(P_zz) of the published position (get_covariance), in m."""
        var = self._cov[2][0]
        if self.glide_offset is not None:
            var += float(self.glide_offset[2] ** 2)
        return math.sqrt(var)

    def _published_position(self) -> np.ndarray:
        """The position get_state() publishes: the estimate, plus the glide offset while gliding."""
        if self.glide_offset is None:
            return self.x[0:3].copy()
        return self.x[0:3] + self.glide_offset

    def _published_state(self) -> np.ndarray:
        state = self.x.copy()
        state[0:3] = self._published_position()
        return state

    def get_state(self) -> Dict[str, np.ndarray]:
        """Return state as dictionary (copies, so later updates do not change them).

        'position' is the published position: while it glides back after a GPS outage
        (T5) it differs from the filter's own estimate by glide_offset.
        """
        return {
            'position': self._published_position(),
            'velocity': self.x[3:6].copy(),
            'attitude': self.x[6:9].copy(),
            'rates': self.x[9:12].copy()
        }

    def get_covariance(self) -> np.ndarray:
        """Return state covariance matrix, of the published state.

        While the position glides back (T5), the position block also holds the offset
        between the published position and the filter's estimate (P + d d').
        """
        P = self._assemble_P()
        if self.glide_offset is not None:
            P[0:3, 0:3] += np.outer(self.glide_offset, self.glide_offset)
        return P

    def get_status(self) -> Dict[str, any]:
        """How the estimate stands after the last update (W4-08).

        quality: 'nominal' | 'degraded' | 'emergency' (None before the first update);
        position_trusted: False once eph > POSITION_UNTRUSTED_EPH (T4); eph, epv: the
        published horizontal and vertical position uncertainty, sqrt(P_xx + P_yy) and
        sqrt(P_zz), in m; gliding: the position is gliding back (T5) and glide_offset is
        the published position minus the estimate; fused / rejected / reset: per
        measurement, the state rows fused, rejected by the gate, or reset to it.
        W4-08b: command: the last predict had a commanded acceleration (T1); command_bias:
        the learned acceleration beyond the command, NED m/s^2, and command_bias_anchor the one
        learned last below LOW_SPEED (fix round). Reset events (T2), as PX4's
        vehicle_local_position: xy_reset_counter / z_reset_counter count the resets of the
        horizontal / vertical position (RESET_OFFSET; in pass-through also PX4's own), and
        delta_xy (2,) / delta_z hold the jump of the published position at the last one. A
        controller that holds a setpoint shifts it by the delta when the counter changes.
        Round 2 (review R-08B NB-1, H-4), for the flight phases: position_trusted is also False
        once epv > POSITION_UNTRUSTED_EPV while no GPS height is used (round 3, R2-SF-2: a measured
        height counts only by its glide offset, not by PX4's epv); bias_learned: the bias has been
        learned in flight for BIAS_LEARNED_TIME in both channels, and bias_learned_time (2,) the
        seconds learned per channel (horizontal, vertical). Until then dead reckoning cannot know a
        hover-thrust error (the covariance says so). outage_time (3,): seconds without GPS velocity
        per axis.
        """
        return {
            'quality': self.estimation_quality,
            'position_trusted': self.position_trusted,
            'eph': self._eph(),
            'epv': self._epv(),
            'gliding': self.glide_offset is not None,
            'glide_offset': np.zeros(3) if self.glide_offset is None else self.glide_offset.copy(),
            'fused': dict(self.last_fused),
            'rejected': dict(self.last_rejected),
            'reset': dict(self.last_reset),
            'command': self.command_available,
            'command_bias': self.command_bias.copy(),
            'command_bias_anchor': self.command_bias_anchor.copy(),
            'xy_reset_counter': self.reset_counter['xy'],
            'delta_xy': self.reset_delta['xy'].copy(),
            'z_reset_counter': self.reset_counter['z'],
            'delta_z': self.reset_delta['z'],
            'bias_learned': min(self._learned_time) >= self.BIAS_LEARNED_TIME,
            'bias_learned_time': np.array(self._learned_time),
            'outage_time': np.array(self._outage_time),
        }


# Test the contract-aware EKF
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=" * 60)
    print("Contract-Aware EKF Test")
    print("=" * 60)

    # Create contract monitor
    monitor = HierarchicalContractMonitor()
    monitor.define_contracts()

    # Create EKF
    ekf = ContractAwareEKF(monitor)

    # Simulate some sensor data
    print("\n[TEST 1] Nominal sensors (GPS + IMU good)")

    measurements = {
        'gps_position': np.array([1.0, 2.0, -5.0]),
        'gps_velocity': np.array([0.1, 0.0, 0.0]),
        'imu_attitude': np.array([0.0, 0.0, 0.0]),
        'imu_rates': np.array([0.0, 0.0, 0.0])
    }

    sensors = {
        'gps': {'satellites': 12, 'hdop': 1.0, 'valid': True},
        'imu': {'calibrated': True, 'temperature': 25.0, 'valid': True}
    }

    # Predict
    ekf.predict()

    # Update
    state, contract_ok = ekf.update(measurements, sensors, timestamp=1.0)

    print(f"State estimate: {ekf.get_state()['position']}")
    print(f"Contract satisfied: {contract_ok}")

    print("\n[TEST 2] GPS degraded (few satellites)")

    sensors['gps']['satellites'] = 4  # Below threshold

    ekf.predict()
    state, contract_ok = ekf.update(measurements, sensors, timestamp=2.0)

    print(f"State estimate: {ekf.get_state()['position']}")
    print(f"Contract satisfied: {contract_ok}")

    print("\n" + "=" * 60)
    print("[OK] Contract-Aware EKF Test Complete")
    print("=" * 60)
