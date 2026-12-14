"""
Controller-recommendation policy for AdaptiveDroneController (core.py).

The multi-factor switching signals A-E and the rule chain that turns them into
a recommended controller, moved from step 7 of control_step in
adaptive_control_system.py. control_step calls _recommend_controller and hands
the result to the flight-mode supervisor.

W4-06 (T3, K13), the signals now mean something (the contract values are W4-11's):
- B, guarantee violation: the active tier's thrust demand, normalised by its
  thrust model (conditions.normalised_effort) and low-passed over EFFORT_TIME
  (a sustained demand, not a one-step spike), above the contract's predicted
  control_effort_max; or, while the tracking error grows (trend > 0.5 m/s), the
  observed tracking error above tracking_error_max. The contracts' lower effort
  bounds (0.1 PID/MPC, 0.2 H-inf) say the tier uses at least that much of its
  authority; a tier at hover uses none, which is no reason to escalate, so only
  the upper bound counts. It used to compare the fixed 0.5 with a bound of 0.375.
- E, error trend: the derivative of the observed tracking error, low-passed with
  TREND_TIME, started from the first error after each change of target (mode or
  waypoint) instead of from 0. It used to be the raw difference from a 0 start
  (24 m/s at t = 0, a PID -> MPC switch) and jumped at each waypoint (33 m/s).
- D, the estimator's uncertainty sqrt(trace P), and the MPC's solve time are as
  before; the disturbance is not estimated (conditions.py).
"""

import numpy as np
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)


class SwitchingPolicyMixin:
    """Step 7 of control_step: the controller the contracts recommend."""

    # Signal E: the time constant (s) of the low-pass on the tracking error's derivative. A step of
    # the error by d gives a trend of at most d / TREND_TIME (the escalation threshold is 3 m/s).
    TREND_TIME = 1.0
    # Signal B's effort: the normalised thrust demand low-passed with this time constant (s), so a
    # sustained demand counts against the contract's steady-state bound and a one-step spike does
    # not (the first step's demand, while the estimate converges from zero, was 0.40 > 0.38).
    EFFORT_TIME = 1.0

    def _sustained_effort(self, effort: float) -> float:
        """Signal B's effort (T3): the normalised thrust demand, low-passed with EFFORT_TIME from 0."""
        value = getattr(self, '_effort_filtered', 0.0)
        value += min(self.dt / self.EFFORT_TIME, 1.0) * (effort - value)
        self._effort_filtered = value
        return value

    def _error_trend(self, observed_tracking_error: float) -> float:
        """Signal E (T3): the low-passed derivative of the observed tracking error, restarted (0) at
        the first step after a change of target: of the supervisor's mode or waypoint."""
        key = (self.supervisor.get_mode(), self.supervisor.current_waypoint_idx)
        previous = getattr(self, '_prev_tracking_error', None)
        if previous is None or getattr(self, '_trend_key', None) != key:
            self._trend_key = key
            self._error_trend_value = 0.0
        else:
            raw = (observed_tracking_error - previous) / self.dt
            self._error_trend_value += min(self.dt / self.TREND_TIME, 1.0) * (raw - self._error_trend_value)
        self._prev_tracking_error = observed_tracking_error
        return self._error_trend_value

    def _recommend_controller(self,
                              system_conditions: Dict[str, float],
                              gps_ok: bool,
                              imu_ok: bool,
                              planner_emergency: bool,
                              planner_controller: Optional[str]) -> str:
        """Return the recommended controller: 'PID', 'MPC' or 'Hinf'.

        Reads the controller switcher, the EKF covariance and the controller
        contracts, and updates self._prev_tracking_error (signal E).
        """
        # 7. Multi-factor contract-based switching: PID > MPC > H-inf
        #
        # Four signals evaluated jointly — wind speed is ONE of them, not the only one:
        #
        #   A. Assumption feasibility  — can controller X legally operate here?
        #   B. Guarantee violation     — is the active controller meeting its promises?
        #   C. Predictive comparison   — which controller predicts the tightest tracking error?
        #   D. EKF uncertainty         — high covariance → prefer robust controller
        #   E. Error trend             — diverging error → proactive escalation
        #
        # Escalation is forced by B or E; C is used to pick between A-feasible controllers.
        # The horizon planner can further escalate (never downgrade) on top of this.

        check_conditions = system_conditions.copy()
        check_conditions['control_effort'] = self._sustained_effort(system_conditions.get('control_effort', 0.0))
        mpc_ctrl = self.controller_switcher.controllers.get('MPC')
        if mpc_ctrl:
            check_conditions['computation_time'] = getattr(mpc_ctrl, 'last_solve_time', 0.01)

        # D: EKF position uncertainty — use as the theory-grounded position_error contract input
        # (replaces the tracking-error proxy that was conflating input/output)
        ekf_P = self.ekf.get_covariance()
        pos_uncertainty = float(np.sqrt(np.trace(ekf_P[0:3, 0:3])))
        check_conditions['position_error'] = pos_uncertainty

        # Observed tracking performance (contract output, distinct from EKF estimation error)
        observed_tracking_error = system_conditions.get('position_error', 0.0)

        # E: Error trend — proactive escalation before conditions become unrecoverable (T3: filtered,
        # restarted at each change of target)
        error_trend = self._error_trend(observed_tracking_error)
        error_rising_fast = error_trend > 3.0   # m/s equivalent — diverging, not just noisy

        # Dual-sensor failure: GPS + IMU both gone → dead-reckoning only → force H-inf
        dual_sensor_failure = not gps_ok and not imu_ok

        pid_contract = self.contract_monitor.controller_contracts.get('PID')
        mpc_contract = self.contract_monitor.controller_contracts.get('MPC')

        # A: Assumption feasibility
        pid_ok = False
        mpc_ok = False
        if pid_contract:
            pid_ok, _ = pid_contract.check_assumptions(check_conditions)
        if mpc_contract:
            mpc_ok, _ = mpc_contract.check_assumptions(check_conditions)

        # B: Guarantee violation — check if active controller exceeds its promised bound (T3):
        # its normalised effort above control_effort_max at any time, or its tracking error above
        # tracking_error_max while the error grows. Guarantees are steady-state bounds: during a
        # waypoint approach the drone is deliberately closing distance, so the tracking error is
        # large and transient, and checking it while approaching caused spurious escalation.
        active_ctrl = self.controller_switcher.get_active_controller()
        active_contract = self.contract_monitor.controller_contracts.get(active_ctrl)
        guarantee_violated = False
        if active_contract:
            bounds = active_contract.predict_guarantees(check_conditions)
            effort = check_conditions.get('control_effort', 0.0)
            effort_high = effort > bounds.get('control_effort_max', float('inf'))
            tracking_high = (error_trend > 0.5
                             and observed_tracking_error > bounds.get('tracking_error_max', float('inf')))
            if effort_high or tracking_high:
                guarantee_violated = True
                logger.warning(
                    f"Guarantee violation: {active_ctrl} "
                    f"{'effort' if effort_high else 'tracking'}: effort={effort:.2f} "
                    f"(max {bounds.get('control_effort_max', float('inf')):.2f}), "
                    f"tracking={observed_tracking_error:.2f}m "
                    f"(max {bounds.get('tracking_error_max', float('inf')):.2f}), trend={error_trend:.1f}m/s"
                )

        # C: Predicted tracking error — choose quantitatively better controller
        pid_pred_error = float('inf')
        mpc_pred_error = float('inf')
        if pid_ok and pid_contract:
            preds = pid_contract.predict_guarantees(check_conditions)
            pid_pred_error = preds.get('tracking_error_max', float('inf'))
        if mpc_ok and mpc_contract:
            preds = mpc_contract.predict_guarantees(check_conditions)
            mpc_pred_error = preds.get('tracking_error_max', float('inf'))

        # --- Combine all signals into a recommendation ---
        # Policy: use the *most efficient* controller whose worst-case guarantee
        # still falls within the mission's acceptable tracking tolerance.
        # (Comparing raw predicted bounds always picks MPC, because MPC has
        # provably tighter guarantee constants. The right question is:
        # "can PID guarantee acceptable performance here?" — if yes, use PID.)
        ACCEPTABLE_TRACKING = 3.0   # metres — mission-level tolerance
        # Hysteresis: only downgrade when conditions drop to HYST * threshold.
        # Prevents chattering near boundaries (e.g. wind oscillating around 3 m/s).
        HYST = 0.70
        HYST_TRACKING = ACCEPTABLE_TRACKING * HYST   # 2.1m — downgrade threshold

        controller_priority = {'PID': 0, 'MPC': 1, 'Hinf': 2}
        active_priority = controller_priority.get(active_ctrl, 0)

        if guarantee_violated or error_rising_fast:
            # B/E: Active controller failing or error diverging → force escalation
            if active_priority < 1 and mpc_ok:
                recommended = 'MPC'
                logger.info(
                    f"Escalating PID→MPC: "
                    f"{'guarantee violated' if guarantee_violated else 'error trend'} "
                    f"(tracking={observed_tracking_error:.2f}m, trend={error_trend:.1f}m/s)"
                )
            else:
                recommended = 'Hinf'
        elif pid_ok and pid_pred_error < ACCEPTABLE_TRACKING:
            # A+C: PID can guarantee acceptable tracking — use it (most efficient)
            recommended = 'PID'
        elif mpc_ok and mpc_pred_error < ACCEPTABLE_TRACKING:
            # A+C: PID can't guarantee, but MPC can
            recommended = 'MPC'
            logger.info(
                f"PID→MPC: predicted PID={pid_pred_error:.2f}m exceeds tolerance "
                f"{ACCEPTABLE_TRACKING}m, MPC predicts {mpc_pred_error:.2f}m"
            )
        else:
            recommended = 'Hinf'

        # Hysteresis post-filter: suppress downgrades that are still close to the threshold.
        # Only escalation (recommended > active) passes without hysteresis check.
        if controller_priority.get(recommended, 0) < active_priority:
            if recommended == 'PID' and pid_pred_error > HYST_TRACKING:
                # PID predicted error still above hysteresis band — stay at current
                recommended = active_ctrl
            elif recommended == 'MPC' and mpc_pred_error > HYST_TRACKING:
                # MPC predicted error still above hysteresis band — stay at Hinf
                recommended = active_ctrl

        # D override: high EKF position uncertainty → prefer at least MPC
        if pos_uncertainty > 2.5 and controller_priority.get(recommended, 0) < 1:
            recommended = 'MPC'
            logger.info(f"EKF pos uncertainty {pos_uncertainty:.2f}m → escalating to MPC")

        # Emergency override: dual sensor failure → dead reckoning → must use H-inf
        if dual_sensor_failure:
            recommended = 'Hinf'
            logger.warning("Dual sensor failure (GPS + IMU) → forcing H-inf")

        # Horizon planner can further escalate (never downgrade)
        if planner_emergency:
            recommended = 'Hinf'
        elif planner_controller:
            planner_mapped = {'pid': 'PID', 'mpc': 'MPC', 'hinf': 'Hinf'}.get(
                planner_controller, planner_controller)
            if controller_priority.get(planner_mapped, 0) > controller_priority.get(recommended, 0):
                recommended = planner_mapped
                logger.info(f"Horizon planner: preemptive escalation to {recommended}")

        return recommended
