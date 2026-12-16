from openpilot.cereal import log, custom
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot.selfdrive.controls.lib.auto_lane_change import AutoLaneChangeController, AutoLaneChangeMode
from openpilot.sunnypilot.selfdrive.controls.lib.lane_turn_desire import LaneTurnController
# BluePilot: blinker-based lane change pause during turn signals
from openpilot.common.bluepilot import is_bluepilot
if is_bluepilot():
  from openpilot.bluepilot.selfdrive.controls.bp_desire_helper import BPBlinkerPause

LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection
TurnDirection = custom.ModelDataV2SP.TurnDirection

LANE_CHANGE_SPEED_MIN = 20 * CV.MPH_TO_MS
LANE_CHANGE_TIME_MAX = 10.
LANE_CHANGE_START_TIME = 0.5

# Maverick tune (byu208): a started lane change is cancelled when the driver steers firmly against it, early in it.
# 2026-12-16, 38 logged lane changes (routes 0-b): the driver often holds 1.5-2.0 Nm against a lane change for 0.5-2 s
# near its end (catching the truck in the new lane, 2.5-6 s in); the one aborted change (route b, 405 s) was
# 2.3-2.7 Nm from 1.5 s in while the model still saw the change under way. Opposing torque alone for 0.25 s would have
# cancelled 15 of the 38, among them completed ones (route b, 491 s: 1.6 Nm, 3.4 s in, after the line).
MAV_LC_CANCEL_TIME = 0.25  # s of continuous opposing driver torque (steeringPressed)
MAV_LC_CANCEL_FRAMES = round(MAV_LC_CANCEL_TIME / DT_MDL)  # 5 model frames
MAV_LC_CANCEL_TORQUE = 2.0  # Nm, at least, against the lane change (Ford steeringPressed is 1.0 Nm)
MAV_LC_CANCEL_WINDOW = 2.5  # s since the lane change started: later it is finishing, not being aborted
MAV_LC_CANCEL_MIN_PROB = 0.5  # the model still sees the lane change under way (below, it is about done)

TURN_DESIRES = {
  TurnDirection.none: log.Desire.none,
  TurnDirection.turnLeft: log.Desire.turnLeft,
  TurnDirection.turnRight: log.Desire.turnRight,
}

class DesireHelper:
  def __init__(self):
    self.lane_change_state = LaneChangeState.off
    self.lane_change_direction = LaneChangeDirection.none
    self.lane_change_timer = 0.0
    self.prev_one_blinker = False
    self.desire = log.Desire.none
    self.alc = AutoLaneChangeController(self)
    self.lane_turn_controller = LaneTurnController(self)
    self.lane_turn_direction = TurnDirection.none
    self.turn_frames = 0
    self.turn_repulse = 98
    # BluePilot: blinker-based lane change pause
    if is_bluepilot():
      self._bp_blinker_pause = BPBlinkerPause()
    # Maverick tune (byu208): lane change cancel (MavLaneChangeCancel), BluePilot only
    self.mav_lc_cancel = is_bluepilot()  # False after a fault: upstream behaviour for the rest of the run
    self.mav_lc_oppose_frames = 0  # consecutive model frames of driver torque against the started lane change
    self.mav_lc_cancelled = False  # latch: no new lane change until the blinker has been off

  def mav_lc_cancel_step(self, carstate, one_blinker: bool, lane_change_prob: float = 1.0) -> bool:
    """Maverick tune (byu208): True when a started lane change must be cancelled now, because the driver has steered
    against it (steeringPressed, at least MAV_LC_CANCEL_TORQUE opposite to the direction: > 0 is left) for
    MAV_LC_CANCEL_FRAMES model frames in a row, within MAV_LC_CANCEL_WINDOW of its start and while the model's lane
    change probability is at least MAV_LC_CANCEL_MIN_PROB. Also keeps the latch that stops a cancelled lane change
    from re-arming while the blinker stays on.
    Any exception is logged once and switches the addition off for the run (upstream behaviour)."""
    if not self.mav_lc_cancel:
      return False
    try:
      if not one_blinker:
        self.mav_lc_cancelled = False  # the blinker went off: the next blinker edge may start a lane change again
      from openpilot.common.maverick_settings import on as mav_on
      if not mav_on("MavLaneChangeCancel"):
        self.mav_lc_oppose_frames = 0
        self.mav_lc_cancelled = False
        return False
      if self.lane_change_state != LaneChangeState.laneChangeStarting:
        self.mav_lc_oppose_frames = 0
        return False
      torque = float(carstate.steeringTorque)
      opposing = bool(carstate.steeringPressed) and self.lane_change_timer <= MAV_LC_CANCEL_WINDOW and \
        float(lane_change_prob) >= MAV_LC_CANCEL_MIN_PROB and \
        ((torque <= -MAV_LC_CANCEL_TORQUE and self.lane_change_direction == LaneChangeDirection.left) or
         (torque >= MAV_LC_CANCEL_TORQUE and self.lane_change_direction == LaneChangeDirection.right))
      self.mav_lc_oppose_frames = self.mav_lc_oppose_frames + 1 if opposing else 0
      if self.mav_lc_oppose_frames >= MAV_LC_CANCEL_FRAMES:
        self.mav_lc_oppose_frames = 0
        self.mav_lc_cancelled = one_blinker
        return True
      return False
    except Exception:
      cloudlog.exception("Maverick lane change cancel failed; switched off for this run")
      self.mav_lc_cancel = False
      self.mav_lc_oppose_frames = 0
      self.mav_lc_cancelled = False
      return False

  @staticmethod
  def get_lane_change_direction(CS):
    return LaneChangeDirection.left if CS.leftBlinker else LaneChangeDirection.right

  def update(self, carstate, lateral_active, lane_change_prob, left_edge_detected=False, right_edge_detected=False):
    self.alc.update_params()
    self.lane_turn_controller.update_params()
    v_ego = carstate.vEgo
    one_blinker = carstate.leftBlinker != carstate.rightBlinker
    below_lane_change_speed = v_ego < LANE_CHANGE_SPEED_MIN

    # Lane turn controller update
    self.lane_turn_controller.update_lane_turn(blindspot_left=carstate.leftBlindspot, blindspot_right=carstate.rightBlindspot,
                                               left_blinker=carstate.leftBlinker, right_blinker=carstate.rightBlinker, v_ego=v_ego)
    self.lane_turn_direction = self.lane_turn_controller.get_turn_direction()

    # Maverick tune (byu208): decided on the state left by the previous frame, applied in laneChangeStarting below
    mav_cancel = self.mav_lc_cancel_step(carstate, one_blinker, lane_change_prob)

    if not lateral_active or self.lane_change_timer > LANE_CHANGE_TIME_MAX or self.alc.lane_change_set_timer == AutoLaneChangeMode.OFF \
       or (is_bluepilot() and self._bp_blinker_pause.update(carstate)):  # BluePilot: pause lane changes based on blinker logic
      self.lane_change_state = LaneChangeState.off
      self.lane_change_direction = LaneChangeDirection.none
      self.lane_change_timer = 0.0
    else:
      if self.lane_change_state == LaneChangeState.off and one_blinker and not self.prev_one_blinker and not below_lane_change_speed \
         and not self.mav_lc_cancelled:  # Maverick tune: a cancelled lane change needs the blinker off and on again
        self.lane_change_state = LaneChangeState.preLaneChange
        self.lane_change_timer = 0.0
        # Initialize lane change direction to prevent UI alert flicker
        self.lane_change_direction = self.get_lane_change_direction(carstate)

      elif self.lane_change_state == LaneChangeState.preLaneChange:
        # Update lane change direction
        self.lane_change_direction = self.get_lane_change_direction(carstate)

        torque_applied = carstate.steeringPressed and \
                         ((carstate.steeringTorque > 0 and self.lane_change_direction == LaneChangeDirection.left) or
                          (carstate.steeringTorque < 0 and self.lane_change_direction == LaneChangeDirection.right))

        blindspot_detected = ((carstate.leftBlindspot and self.lane_change_direction == LaneChangeDirection.left) or
                              (carstate.rightBlindspot and self.lane_change_direction == LaneChangeDirection.right))

        edge_detected = ((left_edge_detected and self.lane_change_direction == LaneChangeDirection.left) or
                         (right_edge_detected and self.lane_change_direction == LaneChangeDirection.right))

        self.alc.update_lane_change(blindspot_detected, edge_detected, carstate.brakePressed, torque_applied)

        if not one_blinker or below_lane_change_speed:
          self.lane_change_state = LaneChangeState.off
          self.lane_change_direction = LaneChangeDirection.none
          self.lane_change_timer = 0.0
        elif (torque_applied or self.alc.auto_lane_change_allowed) and not self.alc.lane_change_blocked:
          self.lane_change_state = LaneChangeState.laneChangeStarting
          self.lane_change_timer = 0.0

      elif self.lane_change_state == LaneChangeState.laneChangeStarting:
        self.lane_change_timer += DT_MDL

        if mav_cancel:  # Maverick tune (byu208): the driver steered against the lane change, so it is over
          self.lane_change_state = LaneChangeState.off
          self.lane_change_direction = LaneChangeDirection.none
          self.lane_change_timer = 0.0
        elif lane_change_prob < 0.02 and self.lane_change_timer >= LANE_CHANGE_START_TIME:
          self.lane_change_timer = 0.0
          if one_blinker:
            self.lane_change_state = LaneChangeState.preLaneChange
            self.lane_change_direction = self.get_lane_change_direction(carstate)
          else:
            self.lane_change_state = LaneChangeState.off
            self.lane_change_direction = LaneChangeDirection.none

    self.prev_one_blinker = one_blinker and lateral_active

    if self.lane_turn_direction != TurnDirection.none:
      self.turn_frames += 1
      self.desire = TURN_DESIRES[self.lane_turn_direction] if self.turn_frames % self.turn_repulse else log.Desire.none
    else:
      self.turn_frames = 0
      self.desire = log.Desire.none
      if self.lane_change_state == LaneChangeState.laneChangeStarting:
        if self.lane_change_direction == LaneChangeDirection.left:
          self.desire = log.Desire.laneChangeLeft
        elif self.lane_change_direction == LaneChangeDirection.right:
          self.desire = log.Desire.laneChangeRight

    self.alc.update_state()
