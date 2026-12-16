"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.cereal import custom
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control import MIN_V

VisionState = custom.LongitudinalPlanSP.SmartCruiseControl.VisionState

ACTIVE_STATES = (VisionState.entering, VisionState.turning, VisionState.leaving)
ENABLED_STATES = (VisionState.enabled, VisionState.overriding, *ACTIVE_STATES)

_ENTERING_PRED_LAT_ACC_TH = 1.3  # Predicted Lat Acc threshold to trigger entering turn state.
_ABORT_ENTERING_PRED_LAT_ACC_TH = 1.1  # Predicted Lat Acc threshold to abort entering state if speed drops.

_TURNING_LAT_ACC_TH = 1.6  # Lat Acc threshold to trigger turning state.

_LEAVING_LAT_ACC_TH = 1.3  # Lat Acc threshold to trigger leaving turn state.
_FINISH_LAT_ACC_TH = 1.1  # Lat Acc threshold to trigger the end of the turn cycle.

_A_LAT_REG_MAX = 2.  # Maximum lateral acceleration

_NO_OVERSHOOT_TIME_HORIZON = 4.  # s. Time to use for velocity desired based on a_target when not overshooting.

# Lookup table for the minimum smooth deceleration during the ENTERING state
# depending on the actual maximum absolute lateral acceleration predicted on the turn ahead.
_ENTERING_SMOOTH_DECEL_V = [-0.2, -1.]  # min decel value allowed on ENTERING state
_ENTERING_SMOOTH_DECEL_BP = [1.3, 3.]  # absolute value of lat acc ahead

# Lookup table for the acceleration for the TURNING state
# depending on the current lateral acceleration of the vehicle.
_TURNING_ACC_V = [0.5, 0., -0.4]  # acc value
_TURNING_ACC_BP = [1.5, 2.3, 3.]  # absolute value of current lat acc

_LEAVING_ACC = 0.5  # Conformable acceleration to regain speed while leaving a turn.


MAV_CURVE_LAT_ACCEL_DEFAULT = 1.6  # Maverick tune (byu208): m/s^2, Ford Q3 EPS tops out near 2.0

# Maverick tune (byu208): when to brake for a curve the camera sees. Upstream targets the curve speed minus
# a_target x 4 s as soon as the curve is anywhere in the model's ~10 s plan, so on routes 00000007/00000008
# (2026-12-15) braking began 4-5 s before the curve and went 2-5 mph below the curve speed. Instead, while
# approaching (entering), the target is the highest speed from which the truck can still slow to each plan point's
# curve speed sqrt(MavCurveLatAccel / curvature) at MAV_PLAN_DECEL, after MAV_PLAN_LAG of plain driving (planner
# lag and actuator delay). It equals the curve speed at the curve, never below it, and there is no 4 s term.
# In the curve (turning, leaving) the speed is judged by the lateral accel actually felt, not the model's.
MAV_PLAN_DECEL = 0.7  # m/s^2, below the -MavCurveBrake floor so the cruise law can catch up (1.0 until 2026-12-16)
MAV_PLAN_LAG = 1.0  # s
MAV_MIN_CURVATURE = 1e-5  # 1/m: straighter plan points never ask for a curve speed
MAV_MIN_TURN_LAT_ACC = 0.1  # m/s^2: floor of the measured lateral accel in the in-curve target
# In the curve (2026-12-16, drive b: the truck kept braking for 2.9 s after a freeway apex because the in-curve target
# v*sqrt(MavCurveLatAccel/measured) - 4 s of a_target asked for 1.4 m/s^2 after it took the apex at 1.8): hold the speed
# reached at the end of the approach (the entering -> turning transition) and slow further only while the measured
# lateral accel is above MAV_HOLD_LAT_ACC, toward the speed that gives MAV_HOLD_LAT_ACC; leave at MAV_LEAVING_ACC.
MAV_HOLD_LAT_ACC = 1.8  # m/s^2
MAV_LEAVING_ACC = 0.8  # m/s^2 (sunnypilot's _LEAVING_ACC is 0.5)


def _float_array(seq) -> np.ndarray:
  """A 1-D float array from a list, an ndarray or a capnp list reader."""
  return np.array(list(seq), dtype=float)


def mav_approach_speed(v_ego: float, lat_limit: float, x, yaw_rate, vel,
                       decel: float = MAV_PLAN_DECEL, lag: float = MAV_PLAN_LAG) -> float:
  """Highest speed now from which every point of the model plan (position.x, orientationRate.z, velocity.x) can
  still be reached at its curve speed for lat_limit, braking at decel after lag seconds. inf if no point ahead is
  faster than its curve speed allows."""
  # The live inputs are capnp list readers (modelV2 fields), which take an integer index but no slice: copy them into
  # arrays first. Slicing them directly crashed plannerd on the first engaged frame of 2026-12-15's drive home.
  x, yaw_rate, vel = _float_array(x), _float_array(yaw_rate), _float_array(vel)
  n = min(len(x), len(yaw_rate), len(vel))
  if n == 0:
    return float("inf")
  x = x[:n]
  curv = np.abs(yaw_rate[:n]) / np.maximum(vel[:n], 1.0)
  ok = curv > MAV_MIN_CURVATURE
  if not np.any(ok):
    return float("inf")
  v_curve = np.sqrt(lat_limit / curv[ok])
  slow = v_curve < v_ego
  if not np.any(slow):
    return float("inf")
  dist = np.maximum(0.0, x[ok][slow] - v_ego * lag)
  return float(np.min(np.sqrt(v_curve[slow] ** 2 + 2.0 * decel * dist)))
# End Maverick tune

class SmartCruiseControlVision:
  v_target: float = 0
  a_target: float = 0.
  v_ego: float = 0.
  a_ego: float = 0.
  output_v_target: float = V_CRUISE_UNSET
  output_a_target: float = 0.

  def __init__(self):
    self.params = Params()
    self.frame = -1
    self.long_enabled = False
    self.long_override = False
    self.is_enabled = False
    self.is_active = False
    self.enabled = self.params.get_bool("SmartCruiseControlVision")
    self.v_cruise_setpoint = 0.
    self.a_lat_reg_max = _A_LAT_REG_MAX  # Maverick tune (byu208): MavCurveLatAccel on BluePilot, set in _update_params
    # Maverick tune (byu208): distance-aware approach and measured in-curve speed (BluePilot only)
    from openpilot.common.bluepilot import is_bluepilot
    self.maverick = is_bluepilot()
    self.mav_failed = False  # set when the guarded Maverick approach raised and was switched off
    self.v_approach = float("inf")
    self.v_turn = 0.
    self.mav_hold = self.maverick  # the in-curve hold; False after a fault (back to the v_turn target)
    self.mav_v_hold = None  # m/s, the speed held through the curve; None outside turning / leaving
    self.mav_max_pred_curvature = 0.  # 1/m, the sharpest curvature in the model plan (for the map gate)

    self.state = VisionState.disabled
    self.current_lat_acc = 0.
    self.max_pred_lat_acc = 0.

  def get_a_target_from_control(self) -> float:
    return self.a_target

  def get_v_target_from_control(self) -> float:
    if self.is_active:
      if self.maverick:  # Maverick tune (byu208)
        if self.state == VisionState.entering:
          return max(self.v_approach, MIN_V) if np.isfinite(self.v_approach) else V_CRUISE_UNSET
        if self.mav_hold:
          try:
            return self._mav_in_curve_target()
          except Exception:
            self._mav_hold_fault()
        return max(self.v_turn, MIN_V) + self.a_target * _NO_OVERSHOOT_TIME_HORIZON
      return max(self.v_target, MIN_V) + self.a_target * _NO_OVERSHOOT_TIME_HORIZON

    return V_CRUISE_UNSET

  # Maverick tune (byu208): the in-curve hold (turning, leaving)
  def _mav_update_hold(self) -> None:
    """After the state machine: the hold speed is the speed at the first turning frame (the end of the approach, or
    the current speed if turning came some other way); cleared outside turning / leaving."""
    if self.state in (VisionState.turning, VisionState.leaving):
      if self.mav_v_hold is None:
        self.mav_v_hold = float(self.v_ego)
    else:
      self.mav_v_hold = None

  def _mav_in_curve_target(self) -> float:
    v_hold = self.mav_v_hold if self.mav_v_hold is not None else float(self.v_ego)
    if self.state == VisionState.leaving:
      return max(float(self.v_ego), MIN_V) + MAV_LEAVING_ACC * _NO_OVERSHOOT_TIME_HORIZON
    if self.current_lat_acc > MAV_HOLD_LAT_ACC:  # only above 1.8: toward the speed that gives 1.8
      return max(float(self.v_ego) * (MAV_HOLD_LAT_ACC / self.current_lat_acc) ** 0.5, MIN_V)
    return max(v_hold, MIN_V)

  def _mav_hold_fault(self) -> None:
    cloudlog.exception("Maverick in-curve hold failed; using the measured-accel curve target from now on")
    self.mav_hold = False
    self.mav_v_hold = None

  def _update_params(self) -> None:
    if self.frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self.enabled = self.params.get_bool("SmartCruiseControlVision")
      # Maverick tune (byu208): a Ford Q3 EPS tops out near 2.0 m/s^2, so slow for curves with margin.
      # From the Maverick settings file (the prebuilt params library cannot register Mav* keys).
      from openpilot.common.bluepilot import is_bluepilot
      if is_bluepilot():
        try:
          from openpilot.common.maverick_settings import get as mav_get
          self.a_lat_reg_max = float(np.clip(mav_get("MavCurveLatAccel"), 1.0, _A_LAT_REG_MAX))
        except Exception:
          self.a_lat_reg_max = MAV_CURVE_LAT_ACCEL_DEFAULT
        from openpilot.common.maverick_settings import on as mav_on
        self.enabled = self.enabled or mav_on("MavVisionCurve")  # either switch turns it on
      # End Maverick tune

  def _update_calculations(self, sm: messaging.SubMaster) -> None:
    if not self.long_enabled:
      return
    else:
      rate_plan = np.array(np.abs(sm['modelV2'].orientationRate.z))
      vel_plan = np.array(sm['modelV2'].velocity.x)

      self.current_lat_acc = self.v_ego ** 2 * abs(sm['controlsState'].curvature)

      # get the maximum lat accel from the model
      predicted_lat_accels = rate_plan * vel_plan
      self.max_pred_lat_acc = np.percentile(predicted_lat_accels, 97)

      # get the maximum curve based on the current velocity
      v_ego = max(self.v_ego, 0.1)  # ensure a value greater than 0 for calculations
      max_curve = self.max_pred_lat_acc / (v_ego**2)

      # Get the target velocity for the maximum curve
      self.v_target = (self.a_lat_reg_max / max_curve) ** 0.5  # Maverick tune: was _A_LAT_REG_MAX

      # Maverick tune (byu208): approach speed from the plan's distances, in-curve speed from the measured accel
      # Guarded: an error here switches the Maverick approach off for the rest of this run (sunnypilot's own SCC-V
      # target, as before 2026-12-15, takes over) and is logged once, instead of taking plannerd down.
      if self.maverick:
        try:
          md = sm['modelV2']
          self.v_approach = mav_approach_speed(v_ego, self.a_lat_reg_max, md.position.x, md.orientationRate.z,
                                               md.velocity.x)
          self.v_turn = v_ego * (self.a_lat_reg_max / max(self.current_lat_acc, MAV_MIN_TURN_LAT_ACC)) ** 0.5
          yaw, vel = _float_array(md.orientationRate.z), _float_array(md.velocity.x)
          n = min(len(yaw), len(vel))
          self.mav_max_pred_curvature = float(np.max(np.abs(yaw[:n]) / np.maximum(vel[:n], 1.0))) if n else 0.
        except Exception:
          cloudlog.exception("Maverick camera-curve approach failed; using sunnypilot's own SCC-V target from now on")
          self.maverick = False
          self.mav_failed = True
          self.v_approach = float("inf")
          self.mav_max_pred_curvature = float("nan")  # the map gate then uses the predicted lateral accel

  def _update_state_machine(self) -> tuple[bool, bool]:
    # ENABLED, ENTERING, TURNING, LEAVING, OVERRIDING
    if self.state != VisionState.disabled:
      # longitudinal and feature disable always have priority in a non-disabled state
      if not self.long_enabled or not self.enabled:
        self.state = VisionState.disabled
      elif self.long_override:
        self.state = VisionState.overriding

      else:
        # ENABLED
        if self.state == VisionState.enabled:
          # Do not enter a turn control cycle if the speed is low.
          if self.v_ego <= MIN_V:
            pass
          # If significant lateral acceleration is predicted ahead, then move to Entering turn state.
          elif self.max_pred_lat_acc >= _ENTERING_PRED_LAT_ACC_TH:
            self.state = VisionState.entering

        # OVERRIDING
        elif self.state == VisionState.overriding:
          if not self.long_override:
            self.state = VisionState.enabled

        # ENTERING
        elif self.state == VisionState.entering:
          # Transition to Turning if current lateral acceleration is over the threshold.
          if self.current_lat_acc >= _TURNING_LAT_ACC_TH:
            self.state = VisionState.turning
          # Abort if the predicted lateral acceleration drops
          elif self.max_pred_lat_acc < _ABORT_ENTERING_PRED_LAT_ACC_TH:
            self.state = VisionState.enabled

        # TURNING
        elif self.state == VisionState.turning:
          # Transition to Leaving if current lateral acceleration drops below a threshold.
          if self.current_lat_acc <= _LEAVING_LAT_ACC_TH:
            self.state = VisionState.leaving

        # LEAVING
        elif self.state == VisionState.leaving:
          # Transition back to Turning if current lateral acceleration goes back over the threshold.
          if self.current_lat_acc >= _TURNING_LAT_ACC_TH:
            self.state = VisionState.turning
          # Finish if current lateral acceleration goes below a threshold.
          elif self.current_lat_acc < _FINISH_LAT_ACC_TH:
            self.state = VisionState.enabled

    # DISABLED
    elif self.state == VisionState.disabled:
      if self.long_enabled and self.enabled:
        if self.long_override:
          self.state = VisionState.overriding
        else:
          self.state = VisionState.enabled

    enabled = self.state in ENABLED_STATES
    active = self.state in ACTIVE_STATES

    return enabled, active

  def _update_solution(self) -> float:
    # DISABLED, ENABLED, OVERRIDING
    if self.state not in ACTIVE_STATES:
      # when not overshooting, calculate v_turn as the speed at the prediction horizon when following
      # the smooth deceleration.
      a_target = self.a_ego
    # ENTERING
    elif self.state == VisionState.entering:
      # when not overshooting, target a smooth deceleration in preparation for a sharp turn to come.
      a_target = np.interp(self.max_pred_lat_acc, _ENTERING_SMOOTH_DECEL_BP, _ENTERING_SMOOTH_DECEL_V)
    # TURNING
    elif self.state == VisionState.turning:
      # When turning, we provide a target acceleration that is comfortable for the lateral acceleration felt.
      a_target = np.interp(self.current_lat_acc, _TURNING_ACC_BP, _TURNING_ACC_V)
    # LEAVING
    elif self.state == VisionState.leaving:
      # When leaving, we provide a comfortable acceleration to regain speed.
      a_target = MAV_LEAVING_ACC if (self.maverick and self.mav_hold) else _LEAVING_ACC  # Maverick tune
    else:
      raise NotImplementedError(f"SCC-V state not supported: {self.state}")

    return a_target

  def update(self, sm: messaging.SubMaster, long_enabled: bool, long_override: bool, v_ego: float, a_ego: float,
             v_cruise_setpoint: float) -> None:
    self.long_enabled = long_enabled
    self.long_override = long_override
    self.v_ego = v_ego
    self.a_ego = a_ego
    self.v_cruise_setpoint = v_cruise_setpoint

    self._update_params()
    self._update_calculations(sm)

    self.is_enabled, self.is_active = self._update_state_machine()
    if self.maverick and self.mav_hold:  # Maverick tune
      try:
        self._mav_update_hold()
      except Exception:
        self._mav_hold_fault()
    self.a_target = self._update_solution()

    self.output_v_target = self.get_v_target_from_control()
    self.output_a_target = self.get_a_target_from_control()

    self.frame += 1
