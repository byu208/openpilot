"""Maverick tune (byu208): a started lane change is cancelled when the driver steers against it (desire_helper.py,
MavLaneChangeCancel).

Why: on 2026-12-16 the driver nudged a right lane change, then steered firmly back left for about a second; the lane
change kept its right desire for 3.5 more seconds (it ends only on the model's lane change probability or after 10 s)
and held the truck 0.3 m over the right line. Only firm (2.0 Nm), early (first 2.5 s) torque while the model still
sees the change under way counts: lighter or later opposing torque is the driver catching a completed change.

The carState inputs are real capnp readers, as modeld gets them from SubMaster (the 2026-12-15 plannerd crash came
from tests that fed plain Python objects). Params-driven parts (auto lane change mode, lane turn, BluePilot blinker
pause) are pinned so the device's own params cannot change the outcome.
"""
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from openpilot.cereal import log
from openpilot.common import maverick_settings as mav
from openpilot.common.bluepilot import is_bluepilot
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib import desire_helper as dh_mod
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper, LaneChangeState, LaneChangeDirection, \
  LANE_CHANGE_SPEED_MIN, LANE_CHANGE_TIME_MAX, LANE_CHANGE_START_TIME, MAV_LC_CANCEL_FRAMES, MAV_LC_CANCEL_TORQUE, \
  MAV_LC_CANCEL_WINDOW, MAV_LC_CANCEL_MIN_PROB
from openpilot.sunnypilot.selfdrive.controls.lib.auto_lane_change import AutoLaneChangeMode

Desire = log.Desire
LEFT_NM, RIGHT_NM = 2.0, -2.0  # driver torque: > 0 is left (as the upstream torque_applied test)


def cs(v=25.0, left=False, right=False, torque=0.0, pressed=None, brake=False, bsm_left=False, bsm_right=False):
  """A carState capnp reader (the type modeld's SubMaster hands DesireHelper)."""
  msg = log.Event.new_message()
  c = msg.init("carState")
  c.vEgo = v
  c.leftBlinker, c.rightBlinker = left, right
  c.steeringTorque = torque
  c.steeringPressed = abs(torque) > 1.0 if pressed is None else pressed
  c.brakePressed = brake
  c.leftBlindspot, c.rightBlindspot = bsm_left, bsm_right
  with log.Event.from_bytes(msg.to_bytes()) as ev:  # as messaging.log_from_bytes
    return ev.carState


def pinned(alc_mode=AutoLaneChangeMode.NUDGE, blinker_pause=False) -> DesireHelper:
  dh = DesireHelper()
  dh.alc.update_params = lambda: None
  dh.alc.lane_change_set_timer = alc_mode
  dh.alc.lane_change_bsm_delay = False
  dh.lane_turn_controller.update_params = lambda: None
  dh.lane_turn_controller.enabled = False
  if hasattr(dh, "_bp_blinker_pause"):
    bpl = dh._bp_blinker_pause.blinker_pause_lateral
    bpl.get_params = lambda: None
    bpl.enabled, bpl.is_metric, bpl.min_speed, bpl.reengage_delay = blinker_pause, False, 30, 0.5
  return dh


def upstream_update(self, carstate, lateral_active, lane_change_prob, left_edge_detected=False, right_edge_detected=False):
  """desire_helper.DesireHelper.update as it was at 3f8eb8a3e (before the Maverick cancel), for the bit-for-bit check."""
  from openpilot.sunnypilot.selfdrive.controls.lib.lane_turn_desire import TurnDirection  # noqa: F401
  TURN_DESIRES = dh_mod.TURN_DESIRES
  self.alc.update_params()
  self.lane_turn_controller.update_params()
  v_ego = carstate.vEgo
  one_blinker = carstate.leftBlinker != carstate.rightBlinker
  below_lane_change_speed = v_ego < LANE_CHANGE_SPEED_MIN
  self.lane_turn_controller.update_lane_turn(blindspot_left=carstate.leftBlindspot, blindspot_right=carstate.rightBlindspot,
                                             left_blinker=carstate.leftBlinker, right_blinker=carstate.rightBlinker, v_ego=v_ego)
  self.lane_turn_direction = self.lane_turn_controller.get_turn_direction()
  if not lateral_active or self.lane_change_timer > LANE_CHANGE_TIME_MAX or self.alc.lane_change_set_timer == AutoLaneChangeMode.OFF \
     or (is_bluepilot() and self._bp_blinker_pause.update(carstate)):
    self.lane_change_state = LaneChangeState.off
    self.lane_change_direction = LaneChangeDirection.none
    self.lane_change_timer = 0.0
  else:
    if self.lane_change_state == LaneChangeState.off and one_blinker and not self.prev_one_blinker and not below_lane_change_speed:
      self.lane_change_state = LaneChangeState.preLaneChange
      self.lane_change_timer = 0.0
      self.lane_change_direction = self.get_lane_change_direction(carstate)
    elif self.lane_change_state == LaneChangeState.preLaneChange:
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
      if lane_change_prob < 0.02 and self.lane_change_timer >= LANE_CHANGE_START_TIME:
        self.lane_change_timer = 0.0
        if one_blinker:
          self.lane_change_state = LaneChangeState.preLaneChange
          self.lane_change_direction = self.get_lane_change_direction(carstate)
        else:
          self.lane_change_state = LaneChangeState.off
          self.lane_change_direction = LaneChangeDirection.none
  self.prev_one_blinker = one_blinker and lateral_active
  if self.lane_turn_direction != dh_mod.TurnDirection.none:
    self.turn_frames += 1
    self.desire = TURN_DESIRES[self.lane_turn_direction] if self.turn_frames % self.turn_repulse else Desire.none
  else:
    self.turn_frames = 0
    self.desire = Desire.none
    if self.lane_change_state == LaneChangeState.laneChangeStarting:
      if self.lane_change_direction == LaneChangeDirection.left:
        self.desire = Desire.laneChangeLeft
      elif self.lane_change_direction == LaneChangeDirection.right:
        self.desire = Desire.laneChangeRight
  self.alc.update_state()


def snapshot(d: DesireHelper):
  return (d.lane_change_state, d.lane_change_direction, round(d.lane_change_timer, 9), d.desire, d.prev_one_blinker,
          round(d.alc.lane_change_wait_timer, 9), d.alc.prev_lane_change, d.alc.prev_brake_pressed,
          d.alc.auto_lane_change_allowed, d.alc.lane_change_blocked)


@unittest.skipUnless(is_bluepilot(), "the Maverick lane change cancel is BluePilot only")
class TestLaneChangeCancel(unittest.TestCase):
  def setUp(self):
    self._dir = tempfile.TemporaryDirectory()
    self._old_path = mav.PATH
    mav.PATH = Path(self._dir.name) / "maverick_tune.json"
    mav._cache_mtime = None
    self.dh = pinned()

  def tearDown(self):
    mav.PATH = self._old_path
    mav._cache_mtime = None
    self._dir.cleanup()

  def step(self, n=1, prob=0.9, lat=True, **kw):
    for _ in range(n):
      self.dh.update(cs(**kw), lat, prob)
    return self.dh

  def start(self, right=True):
    """Blinker on, then a nudge in the blinker's direction: laneChangeStarting."""
    side = {"right": True} if right else {"left": True}
    self.step(3, **side)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.preLaneChange)
    self.step(1, torque=RIGHT_NM if right else LEFT_NM, **side)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.laneChangeStarting)
    self.step(10, **side)  # hands off, changing lanes
    self.assertEqual(self.dh.desire, Desire.laneChangeRight if right else Desire.laneChangeLeft)

  def test_constants(self):
    self.assertEqual(MAV_LC_CANCEL_FRAMES, 5)
    self.assertAlmostEqual(MAV_LC_CANCEL_FRAMES * DT_MDL, 0.25)
    self.assertEqual((MAV_LC_CANCEL_TORQUE, MAV_LC_CANCEL_WINDOW, MAV_LC_CANCEL_MIN_PROB), (2.0, 2.5, 0.5))
    self.assertTrue(self.dh.mav_lc_cancel)
    self.assertIs(mav.on("MavLaneChangeCancel"), True)

  def test_opposing_torque_for_0_25_s_cancels(self):
    self.start()
    self.step(MAV_LC_CANCEL_FRAMES - 1, right=True, torque=LEFT_NM)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.laneChangeStarting)
    self.assertEqual(self.dh.desire, Desire.laneChangeRight)
    self.step(1, right=True, torque=LEFT_NM)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.off)
    self.assertEqual(self.dh.lane_change_direction, LaneChangeDirection.none)
    self.assertEqual(self.dh.lane_change_timer, 0.0)
    self.assertEqual(self.dh.desire, Desire.none)
    self.assertEqual(self.dh.mav_lc_oppose_frames, 0)
    # the auto lane change controller was reset with it
    self.assertFalse(self.dh.alc.prev_lane_change)
    self.assertEqual(self.dh.alc.lane_change_wait_timer, 0.0)

  def test_shorter_blips_do_not_cancel(self):
    self.start()
    for _ in range(20):
      self.step(MAV_LC_CANCEL_FRAMES - 1, right=True, torque=LEFT_NM)
      self.step(1, right=True, torque=0.0)  # the counter restarts when the opposing torque stops
      self.assertEqual(self.dh.mav_lc_oppose_frames, 0)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.laneChangeStarting)

  def test_torque_without_steering_pressed_does_not_count(self):
    self.start()
    self.step(20, right=True, torque=LEFT_NM, pressed=False)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.laneChangeStarting)

  def test_same_direction_torque_does_not_cancel(self):
    self.start()
    self.step(60, right=True, torque=RIGHT_NM)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.laneChangeStarting)
    self.assertEqual(self.dh.desire, Desire.laneChangeRight)

  def test_light_opposing_torque_does_not_cancel(self):
    """Under 2.0 Nm: the driver steadying or catching the truck (route b 491 s: 1.6 Nm), not aborting."""
    self.start()
    self.step(30, right=True, torque=MAV_LC_CANCEL_TORQUE - 0.1)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.laneChangeStarting)
    self.step(MAV_LC_CANCEL_FRAMES, right=True, torque=MAV_LC_CANCEL_TORQUE)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.off)

  def test_late_in_the_lane_change_does_not_cancel(self):
    """After 2.5 s the truck is finishing the change; the driver's catch must not end it."""
    self.dh = pinned()
    self.step(3, right=True)
    self.step(1, right=True, torque=RIGHT_NM)  # starting, timer 0
    self.step(round(MAV_LC_CANCEL_WINDOW / DT_MDL), right=True)
    self.step(45, right=True, torque=3.0)  # from 2.5 s in
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.laneChangeStarting)
    self.assertEqual(self.dh.desire, Desire.laneChangeRight)
    # 2.0-2.2 s in, it does
    self.dh = pinned()
    self.step(3, right=True)
    self.step(1, right=True, torque=RIGHT_NM)
    self.step(round(2.0 / DT_MDL), right=True)
    self.step(MAV_LC_CANCEL_FRAMES, right=True, torque=3.0)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.off)

  def test_model_done_does_not_cancel(self):
    """Below 0.5 lane change probability the model has the truck in the new lane: nothing to cancel."""
    self.start()
    self.step(20, prob=MAV_LC_CANCEL_MIN_PROB - 0.01, right=True, torque=LEFT_NM)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.laneChangeStarting)
    self.step(MAV_LC_CANCEL_FRAMES, prob=MAV_LC_CANCEL_MIN_PROB, right=True, torque=LEFT_NM)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.off)

  def test_route_b_shapes(self):
    """The 405 s abort (2.7 Nm from 1.5 s, model at 0.99) cancels; the 491 s completed change (1.6 Nm 3.4 s in, model
    0.79) and a 2.3 Nm catch 3.0 s in do not."""
    def run(t_start, frames, nm, prob):
      self.dh = pinned()
      self.step(3, right=True)
      self.step(1, right=True, torque=RIGHT_NM)
      self.step(round(t_start / DT_MDL), right=True)
      self.step(frames, prob=prob, right=True, torque=nm)
      return self.dh.lane_change_state
    self.assertEqual(run(1.5, 21, 2.7, 0.99), LaneChangeState.off)
    self.assertEqual(run(3.4, 11, 1.6, 0.79), LaneChangeState.laneChangeStarting)
    self.assertEqual(run(3.0, 20, 2.3, 0.9), LaneChangeState.laneChangeStarting)

  def test_left_lane_change_is_symmetric(self):
    self.start(right=False)
    self.step(20, left=True, torque=LEFT_NM)  # with it: no cancel
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.laneChangeStarting)
    self.step(MAV_LC_CANCEL_FRAMES - 1, left=True, torque=RIGHT_NM)
    self.assertEqual(self.dh.desire, Desire.laneChangeLeft)
    self.step(1, left=True, torque=RIGHT_NM)
    self.assertEqual((self.dh.lane_change_state, self.dh.desire), (LaneChangeState.off, Desire.none))

  def test_blinker_off_does_not_cancel(self):
    self.start()
    self.step(40)  # blinker off (a 3-flash tap ends early), model still changing lanes
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.laneChangeStarting)
    self.step(1, prob=0.01)  # it ends the upstream way
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.off)

  def test_no_restart_while_blinker_stays_on(self):
    self.start()
    self.step(MAV_LC_CANCEL_FRAMES, right=True, torque=LEFT_NM)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.off)
    self.step(100, right=True)
    self.step(20, right=True, torque=RIGHT_NM)  # a nudge the right way does not re-arm it
    self.step(1, right=True, lat=False)  # nor does lateral dropping out for a frame
    self.step(20, right=True)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.off)
    self.assertEqual(self.dh.desire, Desire.none)
    self.assertTrue(self.dh.mav_lc_cancelled)
    # blinker off, then on again: a fresh lane change
    self.step(1)
    self.assertFalse(self.dh.mav_lc_cancelled)
    self.step(1, right=True)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.preLaneChange)
    self.step(1, right=True, torque=RIGHT_NM)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.laneChangeStarting)

  def test_no_restart_by_auto_lane_change(self):
    self.dh = pinned(alc_mode=AutoLaneChangeMode.NUDGELESS)
    self.step(5, right=True)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.laneChangeStarting)  # nudgeless started it
    self.step(MAV_LC_CANCEL_FRAMES, right=True, torque=LEFT_NM)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.off)
    self.step(200, right=True)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.off)
    self.step(1)
    self.step(5, right=True)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.laneChangeStarting)

  def test_no_restart_after_blinker_pause(self):
    self.dh = pinned(blinker_pause=True)  # BluePilot: blinker below 30 mph pauses lane changes
    self.start()
    self.step(MAV_LC_CANCEL_FRAMES, right=True, torque=LEFT_NM)
    self.step(20, right=True, v=10.0)  # pause active
    self.step(80, right=True, v=25.0)  # pause over, blinker still on
    self.step(5, right=True, torque=RIGHT_NM)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.off)

  def test_counter_resets_outside_starting(self):
    self.start()
    self.step(MAV_LC_CANCEL_FRAMES - 2, right=True, torque=LEFT_NM)
    self.step(1, right=True, torque=LEFT_NM, lat=False)  # lateral drops out: the lane change ends on this frame
    self.assertEqual(self.dh.mav_lc_oppose_frames, MAV_LC_CANCEL_FRAMES - 1)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.off)
    self.step(1, right=True, torque=LEFT_NM)
    self.assertEqual(self.dh.mav_lc_oppose_frames, 0)

  def test_switch_off_is_upstream_bit_for_bit(self):
    mav.put("MavLaneChangeCancel", False)
    for alc_mode in (AutoLaneChangeMode.NUDGE, AutoLaneChangeMode.NUDGELESS, AutoLaneChangeMode.ONE_SECOND):
      for seed in range(4):
        new, ref = pinned(alc_mode), pinned(alc_mode)
        n_diff_on = self._script(seed, new, ref)
        self.assertEqual(n_diff_on, 0)
    # the same script with the switch on does differ (it exercises the cancel)
    mav.put("MavLaneChangeCancel", True)
    new, ref = pinned(), pinned()
    self.assertGreater(self._script(0, new, ref, expect_equal=False), 0)

  def _script(self, seed, new, ref, expect_equal=True, frames=4000):
    rnd = random.Random(seed)
    diff = 0
    blink, torque, lat, v, prob, edge = None, 0.0, True, 25.0, 0.9, False
    for i in range(frames):
      if rnd.random() < 0.04:
        blink = rnd.choice([None, None, "left", "right", "both"])
      if rnd.random() < 0.15:
        torque = rnd.choice([0.0, 0.0, 0.5, -0.5, 2.0, -2.0, 3.0, -3.0])
      if rnd.random() < 0.01:
        lat = rnd.random() > 0.3
      if rnd.random() < 0.01:
        v = rnd.choice([5.0, 8.0, 12.0, 25.0, 30.0])
      if rnd.random() < 0.05:
        prob = rnd.choice([0.0, 0.01, 0.3, 0.9, 0.99])
      if rnd.random() < 0.02:
        edge = not edge
      c = cs(v=v, left=blink in ("left", "both"), right=blink in ("right", "both"), torque=torque,
             brake=rnd.random() < 0.01, bsm_left=rnd.random() < 0.02)
      new.update(c, lat, prob, edge, False)
      upstream_update(ref, c, lat, prob, edge, False)
      if new.lane_change_state != LaneChangeState.laneChangeStarting:
        self.assertEqual(new.mav_lc_oppose_frames, 0)
      if snapshot(new) != snapshot(ref):
        diff += 1
        if expect_equal:
          self.fail(f"seed {seed} frame {i}: {snapshot(new)} != upstream {snapshot(ref)}")
    return diff

  def test_guard_logs_once_and_falls_back_to_upstream(self):
    class Bad:
      vEgo, leftBlinker, rightBlinker, steeringPressed, brakePressed = 25.0, False, True, True, False
      leftBlindspot = rightBlindspot = False

      @property
      def steeringTorque(self):
        raise ValueError("bad carState")

    self.start()
    with patch.object(dh_mod.cloudlog, "exception") as logged:
      self.dh.update(Bad(), True, 0.9)
      self.dh.update(Bad(), True, 0.9)
      self.assertEqual(logged.call_count, 1)
      self.assertFalse(self.dh.mav_lc_cancel)
      self.assertEqual(self.dh.lane_change_state, LaneChangeState.laneChangeStarting)  # nothing cancelled
      self.step(30, right=True, torque=LEFT_NM)  # off for the run: upstream keeps the lane change
      self.assertEqual(self.dh.lane_change_state, LaneChangeState.laneChangeStarting)
      self.assertEqual(logged.call_count, 1)

  def test_guard_on_a_settings_fault(self):
    self.start()
    with patch.object(dh_mod.cloudlog, "exception") as logged, \
         patch("openpilot.common.maverick_settings.on", side_effect=RuntimeError("boom")):
      self.step(10, right=True, torque=LEFT_NM)
    self.assertEqual(logged.call_count, 1)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.laneChangeStarting)


if __name__ == "__main__":
  unittest.main()
