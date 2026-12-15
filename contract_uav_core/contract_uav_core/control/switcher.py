"""
ControllerSwitcher: holds the PID, MPC and H-infinity controllers and switches
between them (moved from controllers.py, with its self-test).

Time is explicit: switch_to takes the caller's current_time (the core passes
its self.time); the switcher reads no clock of its own. switch_to also takes a
SwitchPriority, recorded in switch_history. NORMAL obeys the 5 s cooldown;
EMERGENCY skips it (W4-06, P1.5, K14): a safety switch is never blocked. Every
switch, of either priority, restarts the cooldown, so a NORMAL switch (back down,
say) within 5 s of an EMERGENCY one is still refused.

Self-test: python -m contract_uav_core.control.switcher
"""

import numpy as np
from collections import deque
from typing import Dict, NamedTuple
import logging

from .pid import PIDController
from .mpc import MPCController
from .hinf import HInfinityController
from ..interfaces import AccelCommand, SwitchPriority

logger = logging.getLogger(__name__)


class SwitchRecord(NamedTuple):
    """One performed switch, as kept in ControllerSwitcher.switch_history."""
    time: float
    from_controller: str
    to_controller: str
    reason: str
    priority: SwitchPriority


class ControllerSwitcher:
    """
    Manages switching between controllers based on contracts
    """

    SWITCH_HISTORY_LEN = 1000  # switch_history keeps the newest this many switches
    
    def __init__(self, dt: float = 0.02, airframe=None):
        """airframe: optional, passed to the three tiers (their hover thrust and thrust limits,
        control/base.py; W4-06, T6). None: hover 0.5, limits [0, 1], as before."""
        self.controllers = {
            'PID': PIDController(dt, airframe=airframe),
            'MPC': MPCController(dt, airframe=airframe),
            'Hinf': HInfinityController(dt, airframe=airframe),
        }
        
        self.active_controller = 'PID'
        self.controllers[self.active_controller].activate()
        
        # Cooldown to prevent chattering (≥ PID settling time ~16s; 5s is a practical minimum)
        self.switch_cooldown = 5.0  # seconds
        self.last_switch_time = -self.switch_cooldown  # Allow immediate switch at t=0

        # Performed switches, newest last (bounded; refused requests are not recorded)
        self.switch_history = deque(maxlen=self.SWITCH_HISTORY_LEN)
        
        logger.info("Controller Switcher initialized")
    
    def set_hover_thrust(self, hover_thrust: float):
        """The hover thrust of all three tiers (W4-06b: the core's in-flight hover adaptation): the
        thrust each normalises its vertical acceleration with. It must lie within every tier's
        [min_thrust, max_thrust] and be > 0, else ValueError and nothing changes."""
        hover = float(hover_thrust)
        for name, tier in self.controllers.items():
            if not (hover > 0.0 and tier.min_thrust <= hover <= tier.max_thrust):
                raise ValueError(f"{name}: hover thrust {hover!r} outside "
                                 f"[{tier.min_thrust}, {tier.max_thrust}]")
        for tier in self.controllers.values():
            tier.hover_thrust = hover

    def switch_to(self, controller_name: str, current_time: float, reason: str = "",
                  priority: SwitchPriority = SwitchPriority.NORMAL):
        """Switch to a different controller.

        current_time: the caller's time in seconds (the cooldown is measured on it).
        priority: recorded in switch_history. NORMAL is refused within switch_cooldown
            of the last switch; EMERGENCY skips the cooldown (W4-06, P1.5, K14). Both
            restart it.
        Returns True if the switch happened.
        """
        priority = SwitchPriority(priority)
        
        if controller_name not in self.controllers:
            logger.error(f"Controller {controller_name} not found!")
            return False
        
        if controller_name == self.active_controller:
            return False  # Already active
        
        # Check cooldown: NORMAL only; an EMERGENCY switch is never blocked (K14)
        if (priority is SwitchPriority.NORMAL
                and current_time - self.last_switch_time < self.switch_cooldown):
            logger.debug(f"Switch blocked by cooldown ({self.switch_cooldown}s)")
            return False
        
        # Bumpless transfer: capture integral state from outgoing controller before switch.
        # Not on an EMERGENCY switch (W4-06): it comes with a new setpoint (HOVER, LAND,
        # EMERGENCY), and the MPC's integral state is its last acceleration command, which
        # carries its push toward the old setpoint. Handed to the H-inf's integral it kept
        # pushing on: after a GPS loss in a 4.8 m/s cruise the vehicle crept on at 0.65 m/s.
        if priority is SwitchPriority.EMERGENCY:
            outgoing_integral = np.zeros(3)
        else:
            outgoing_integral = self.controllers[self.active_controller].get_integral_state()
        previous = self.active_controller

        # Perform switch
        self.controllers[self.active_controller].deactivate()
        self.active_controller = controller_name
        self.controllers[self.active_controller].activate()
        self.controllers[self.active_controller].reset()  # clears non-integral state (last_error, etc.)

        # Transfer integral state so incoming controller continues smoothly
        self.controllers[self.active_controller].set_integral_state(outgoing_integral)

        self.last_switch_time = current_time
        self.switch_history.append(
            SwitchRecord(current_time, previous, controller_name, reason, priority))

        logger.warning(f"CONTROLLER SWITCH: {reason} "
                       f"(integral transferred: {outgoing_integral.round(3)})")

        return True
    
    def compute_control(self,
                       state: Dict[str, np.ndarray],
                       setpoint: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Compute control using active controller"""
        
        controller = self.controllers[self.active_controller]
        control = controller.compute_control(state, setpoint)
        
        return control

    def compute_accel_command(self,
                              state: Dict[str, np.ndarray],
                              setpoint: Dict[str, np.ndarray]) -> AccelCommand:
        """The active controller's AccelCommand (instead of compute_control, not in addition)."""
        return self.controllers[self.active_controller].compute_accel_command(state, setpoint)
    
    def get_active_controller(self) -> str:
        """Get name of active controller"""
        return self.active_controller


# Test controllers
if __name__ == "__main__":
    logging.disable(logging.CRITICAL)

    print("=" * 60)
    print("Controller Test — PID / MPC / H-inf")
    print("=" * 60)

    switcher = ControllerSwitcher(dt=0.02)

    state = {
        'position': np.array([1.0, 0.5, -5.0]),
        'velocity': np.array([0.1, 0.0, 0.0]),
        'attitude': np.array([0.1, 0.05, 0.0]),
        'rates': np.array([0.05, 0.02, 0.0])
    }
    setpoint = {
        'position': np.array([0.0, 0.0, -5.0]),
        'velocity': np.array([0.0, 0.0, 0.0]),
        'yaw': 0.0
    }

    print("\n[TEST 1] PID Controller")
    control = switcher.compute_control(state, setpoint)
    print(f"  Active: {switcher.get_active_controller()}")
    print(f"  Thrust: {control['thrust']:.3f}")
    print(f"  Torques: {control['torques']}")

    print("\n[TEST 2] MPC Controller")
    switcher.switch_to('MPC', current_time=5.0, reason="Wind increasing")
    control = switcher.compute_control(state, setpoint)
    mpc = switcher.controllers['MPC']
    print(f"  Active: {switcher.get_active_controller()}")
    print(f"  Thrust: {control['thrust']:.3f}")
    print(f"  Torques: {control['torques']}")
    print(f"  Solve time: {mpc.last_solve_time*1000:.2f} ms")

    print("\n[TEST 3] H-infinity Controller (emergency)")
    switcher.switch_to('Hinf', current_time=10.0, reason="Emergency test")
    emergency_state = {
        'position': np.array([2.0, 1.0, -3.0]),
        'velocity': np.array([1.0, 0.5, -0.5]),
        'attitude': np.array([0.5, 0.4, 0.0]),
        'rates': np.array([1.0, 0.8, 0.2])
    }
    control = switcher.compute_control(emergency_state, setpoint)
    print(f"  Active: {switcher.get_active_controller()}")
    print(f"  Thrust: {control['thrust']:.3f}")
    print(f"  Torques: {control['torques']}")

    print("\n[TEST 4] MPC tracking convergence (10 steps)")
    switcher.switch_to('MPC', current_time=15.0, reason="Recovery")
    s = {
        'position': np.array([3.0, 2.0, -5.0]),
        'velocity': np.array([0.0, 0.0, 0.0]),
        'attitude': np.array([0.0, 0.0, 0.0]),
        'rates': np.array([0.0, 0.0, 0.0]),
    }
    sp = {'position': np.array([0.0, 0.0, -5.0]), 'velocity': np.zeros(3), 'yaw': 0.0}
    dt = 0.02
    for step in range(10):
        ctrl = switcher.compute_control(s, sp)
        # Simple Euler integration (double-integrator approx)
        accel = np.zeros(3)
        accel[0] = -(ctrl['desired_attitude'][1]) * 9.81  # pitch → x accel
        accel[1] = ctrl['desired_attitude'][0] * 9.81     # roll → y accel
        accel[2] = -(ctrl['thrust'] - 0.5) * 9.81         # thrust → z accel
        s['velocity'] = s['velocity'] + accel * dt
        s['position'] = s['position'] + s['velocity'] * dt
        dist = np.linalg.norm(s['position'] - sp['position'])
        if step % 3 == 0 or step == 9:
            print(f"  Step {step:2d}: dist={dist:.3f}m, thrust={ctrl['thrust']:.3f}")

    print("\n" + "=" * 60)
    print("[OK] Controller Test Complete")
    print("=" * 60)
