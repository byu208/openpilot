"""Maverick tune (byu208): Left Lane: Make Room For Motorcycles (selfdrive/controls/lib/maverick_left_lane.py).

Pure Python: runs without the messaging stack. Model y is positive to the right; our lane lines are laneLines[1]
(left) and [2] (right), the outer lines [0] and [3], the road edges [0] (left, drawn red) and [1] (right).
"""
import math
import unittest
from types import SimpleNamespace

from openpilot.selfdrive.controls.lib import maverick_left_lane as ml
from openpilot.selfdrive.controls.lib.maverick_left_lane import LeftLaneBias, ModelFrame, lane_topology, allowed_shift, \
  target_shift, model_frame


def frame(width=3.6, ll0=None, p0=0.1, ll3=None, p3=0.9, re0_gap=0.8, re0_std=0.3, re1=None, re1_std=0.4,
          p1=0.95, p2=0.95, lane_change=False):
  """A frame centred in our lane. Defaults: leftmost lane of a three-lane freeway next to a median shoulder."""
  ll1, ll2 = -width / 2, width / 2
  ll0 = ll1 - 1.0 if ll0 is None else ll0
  ll3 = ll2 + 3.6 if ll3 is None else ll3
  re1 = ll2 + 3.6 * 2 + 2.5 if re1 is None else re1
  return ModelFrame((ll0, ll1, ll2, ll3), (p0, p1, p2, p3), (ll1 - re0_gap, re1), (re0_std, re1_std), lane_change)


LEFTMOST = frame()
MIDDLE = frame(ll0=-1.8 - 3.6, p0=0.9, re0_gap=3.6 + 2.5)  # a lane each side
RIGHTMOST = frame(ll0=-1.8 - 3.6, p0=0.9, re0_gap=3.6 + 2.5, ll3=1.8 + 2.4, p3=0.15, re1=1.8 + 2.4)  # shoulder right
# one lane each way, double yellow on our left; the model's left edge either at the centre line or beyond the
# oncoming lane; right: a 2.4 m shoulder, its edge line coinciding with the right road edge
TWO_LANE_EDGE_AT_CENTRE = frame(ll0=-1.8 - 3.6, p0=0.8, re0_gap=0.3, ll3=1.8 + 2.8, p3=0.7, re1=1.8 + 2.9)
TWO_LANE_EDGE_BEYOND = frame(ll0=-1.8 - 3.6, p0=0.8, re0_gap=3.6 + 0.3, ll3=1.8 + 2.8, p3=0.7, re1=1.8 + 2.9)


def run(bias, n, f=LEFTMOST, enabled=True, setting=0.15, own=0.0, lat=True, v=25.0, blinker=False, low=None):
  st = None
  for _ in range(n):
    if low is None:
      st = bias.update(enabled, setting, own, f, lat, v, blinker)
    else:
      st = bias.update(enabled, setting, own, f, lat, v, blinker, low_speed=low)
  return st


class TestTopology(unittest.TestCase):
  def test_leftmost_of_multilane_freeway(self):
    t = lane_topology(LEFTMOST)
    self.assertTrue(t.own_ok and t.leftmost and t.multilane and t.ok)
    self.assertAlmostEqual(t.width, 3.6)
    self.assertAlmostEqual(t.left_gap, 0.8)

  def test_middle_lane_is_not_leftmost(self):
    t = lane_topology(MIDDLE)
    self.assertTrue(t.multilane)
    self.assertFalse(t.leftmost)
    self.assertFalse(t.ok)

  def test_rightmost_lane_neither(self):
    t = lane_topology(RIGHTMOST)
    self.assertFalse(t.leftmost)
    self.assertFalse(t.multilane)

  def test_two_lane_road_with_oncoming_traffic_never(self):
    """One lane each way must not trigger, wherever the model puts the left edge."""
    at_centre = lane_topology(TWO_LANE_EDGE_AT_CENTRE)
    self.assertTrue(at_centre.leftmost)  # the edge at the double yellow looks like a median...
    self.assertFalse(at_centre.multilane)  # ...but there is no lane to the right
    self.assertFalse(at_centre.ok)
    beyond = lane_topology(TWO_LANE_EDGE_BEYOND)
    self.assertFalse(beyond.leftmost)
    self.assertFalse(beyond.ok)

  def test_multilane_street_next_to_oncoming_when_edge_at_centre(self):
    f = frame(ll0=-1.8 - 3.4, p0=0.8, re0_gap=0.2, ll3=1.8 + 3.4, p3=0.8, re1=1.8 + 3.4 + 2.0)
    self.assertTrue(lane_topology(f).ok)

  def test_far_left_line_does_not_matter_when_the_edge_is_close(self):
    for p0 in (0.0, 0.5, 0.99):
      self.assertTrue(lane_topology(frame(p0=p0, ll0=-1.8 - 0.8)).ok, p0)  # the far-left line on the edge

  def test_left_edge_must_be_confident_and_close(self):
    self.assertFalse(lane_topology(frame(re0_std=0.55)).leftmost)  # 1 - std 0.45 < 0.5
    self.assertTrue(lane_topology(frame(re0_std=0.45)).leftmost)
    self.assertFalse(lane_topology(frame(re0_gap=2.6)).leftmost)
    self.assertTrue(lane_topology(frame(re0_gap=2.3)).leftmost)
    self.assertFalse(lane_topology(frame(re0_gap=-0.6)).leftmost)  # edge well inside our lane: not trusted

  def test_lane_to_the_left_vetoes(self):
    """A confident line a lane width out, inside the edge, is a lane to the left (defence if the gap range widens)."""
    old = ml.LEFT_EDGE_GAP_RANGE
    try:
      ml.LEFT_EDGE_GAP_RANGE = (-0.5, 9.0)
      self.assertFalse(lane_topology(frame(ll0=-1.8 - 3.5, p0=0.8, re0_gap=4.0)).leftmost)
      self.assertTrue(lane_topology(frame(ll0=-1.8 - 3.5, p0=0.25, re0_gap=4.0)).leftmost)
    finally:
      ml.LEFT_EDGE_GAP_RANGE = old

  def test_multilane_needs_a_lane_on_the_right(self):
    self.assertFalse(lane_topology(frame(p3=0.3, re1=1.8 + 3.0)).multilane)  # far-right line on the near edge
    self.assertFalse(lane_topology(frame(p3=0.25, re1_std=0.8)).multilane)  # far-right line too weak
    self.assertTrue(lane_topology(frame(p3=0.35, re1_std=0.8)).multilane)  # 0.3-0.5 at lane spacing counts (fitted)
    self.assertFalse(lane_topology(frame(ll3=1.8 + 2.0, re1=1.8 + 2.6)).multilane)  # a bike-lane line, not a lane
    self.assertFalse(lane_topology(frame(ll3=1.8 + 4.6, re1=1.8 + 4.9)).multilane)  # too far for a lane line
    self.assertFalse(lane_topology(frame(ll3=1.8 + 3.0, re1=1.8 + 3.1)).multilane)  # line on the edge: shoulder
    self.assertTrue(lane_topology(frame(ll3=1.8 + 3.0, re1=1.8 + 3.1, re1_std=0.8)).multilane)  # edge not confident
    self.assertTrue(lane_topology(frame(p3=0.1, re1=1.8 + 5.2)).multilane)  # far-right line weak, edge a lane out
    self.assertFalse(lane_topology(frame(p3=0.1, re1=1.8 + 5.2, re1_std=0.8)).multilane)

  def test_own_lines_as_the_positioning_blend(self):
    self.assertFalse(lane_topology(frame(p1=0.7)).own_ok)
    self.assertFalse(lane_topology(frame(p2=0.79)).own_ok)
    self.assertTrue(lane_topology(frame(p1=0.8, p2=0.8)).own_ok)
    self.assertFalse(lane_topology(frame(width=3.9)).own_ok)  # width tolerance < 0.8: the blend leaves the lines
    self.assertFalse(lane_topology(frame(width=2.3)).own_ok)

  def test_model_frame_from_a_message(self):
    lines = [SimpleNamespace(y=[y, y]) for y in (-5.4, -1.8, 1.8, 5.4)]
    md = SimpleNamespace(laneLines=lines, laneLineProbs=[0.1, 0.9, 0.9, 0.9],
                         roadEdges=[SimpleNamespace(y=[-2.6]), SimpleNamespace(y=[9.0])], roadEdgeStds=[0.3, 0.4],
                         meta=SimpleNamespace(laneChangeState=SimpleNamespace(raw=0)))
    f = model_frame(md)
    self.assertEqual(f.ll_y, (-5.4, -1.8, 1.8, 5.4))
    self.assertFalse(f.lane_change)
    md.meta.laneChangeState.raw = 1
    self.assertTrue(model_frame(md).lane_change)
    md.roadEdgeStds = [float("nan"), 0.4]
    self.assertIsNone(model_frame(md))
    md.roadEdgeStds = [0.3]
    self.assertIsNone(model_frame(md))
    self.assertIsNone(model_frame(SimpleNamespace()))


class TestClamp(unittest.TestCase):
  def test_lane_widths(self):
    """0.30 m between the mirror (half-width 1.0 m) and the left line: shift <= w/2 - 1.30."""
    self.assertEqual((ml.TRUCK_HALF_WIDTH, ml.LINE_CLEARANCE), (1.0, 0.30))
    self.assertAlmostEqual(allowed_shift(3.6, 1.0), 0.50)
    self.assertAlmostEqual(allowed_shift(3.2, 1.0), 0.30)
    self.assertAlmostEqual(allowed_shift(3.1, 1.0), 0.25)
    self.assertAlmostEqual(allowed_shift(3.0, 1.0), 0.20)
    self.assertAlmostEqual(allowed_shift(2.8, 1.0), 0.10)
    self.assertAlmostEqual(allowed_shift(2.6, 1.0), 0.0)
    self.assertEqual(allowed_shift(2.58, 1.0), 0.0)
    self.assertEqual(allowed_shift(2.5, 1.0), 0.0)

  def test_no_shoulder_halves(self):
    self.assertAlmostEqual(allowed_shift(3.6, 0.29), 0.25)
    self.assertAlmostEqual(allowed_shift(3.6, 0.30), 0.50)
    self.assertAlmostEqual(allowed_shift(3.1, -0.2), 0.125)

  def test_own_offset_counts_against_the_clamp(self):
    self.assertAlmostEqual(target_shift(0.15, 0.35, 0.0), 0.15)
    self.assertAlmostEqual(target_shift(0.40, 0.35, 0.0), 0.35)
    self.assertAlmostEqual(target_shift(0.15, 0.35, -0.15), 0.15)  # total 0.30 left of centre
    self.assertAlmostEqual(target_shift(0.15, 0.35, -0.30), 0.05)  # total held at 0.35
    self.assertEqual(target_shift(0.15, 0.35, -0.40), 0.0)  # owner's own offset already past the clamp: no more
    self.assertAlmostEqual(target_shift(0.40, 0.35, 0.10), 0.40)  # offset right: total 0.30 left
    self.assertEqual(target_shift(0.0, 0.35, 0.0), 0.0)
    self.assertEqual(target_shift(float("nan"), 0.35, 0.0), 0.0)
    self.assertEqual(target_shift(0.9, 5.0, 5.0), ml.SHIFT_MAX)


class TestLeftLaneBias(unittest.TestCase):
  def test_enters_after_two_seconds(self):
    b = LeftLaneBias()
    self.assertFalse(run(b, 39).active)
    self.assertEqual(b.state.shift, 0.0)
    self.assertTrue(run(b, 1).active)

  def test_flicker_restarts_the_entry_timer(self):
    b = LeftLaneBias()
    run(b, 30)
    run(b, 1, f=MIDDLE)
    self.assertFalse(run(b, 39).active)
    self.assertTrue(run(b, 1).active)

  def test_leaves_after_three_seconds(self):
    b = LeftLaneBias()
    run(b, 40)
    self.assertFalse(run(b, 59, f=MIDDLE) is None)
    self.assertTrue(b.state.active)
    self.assertFalse(run(b, 1, f=MIDDLE).active)

  def test_a_good_frame_while_leaving_keeps_it(self):
    b = LeftLaneBias()
    run(b, 40)
    run(b, 55, f=MIDDLE)
    run(b, 1)
    run(b, 55, f=MIDDLE)
    self.assertTrue(b.state.active)

  def test_missing_frames_count_as_false(self):
    b = LeftLaneBias()
    run(b, 40)
    self.assertFalse(run(b, 60, f=None).active)

  def test_ramp_both_ways(self):
    b = LeftLaneBias()
    run(b, 39)
    self.assertEqual(b.state.shift, 0.0)
    shifts = [run(b, 1).shift for _ in range(40)]  # active from the first of these
    steps = [b2 - a for a, b2 in zip([0.0] + shifts[:-1], shifts, strict=True)]
    self.assertLessEqual(max(steps), ml.RAMP_RATE * ml.DT + 1e-12)
    self.assertAlmostEqual(shifts[-1], 0.15)
    self.assertAlmostEqual(shifts[29], 0.15)  # 0.15 m at 0.1 m/s: 1.5 s (30 frames)
    self.assertLess(shifts[28], 0.15)
    run(b, 59, f=MIDDLE)
    self.assertAlmostEqual(b.state.shift, 0.15)
    downs = [run(b, 1, f=MIDDLE).shift for _ in range(40)]  # leaves on the first of these, then ramps down
    self.assertGreater(downs[0], 0.14)
    self.assertLessEqual(max(a - b2 for a, b2 in zip([0.15] + downs[:-1], downs, strict=True)), ml.RAMP_RATE * ml.DT + 1e-12)
    self.assertEqual(downs[-1], 0.0)

  def test_blinker_drops_it_and_holds_off(self):
    b = LeftLaneBias()
    run(b, 100)
    self.assertTrue(b.state.active)
    self.assertFalse(run(b, 1, blinker=True).active)
    self.assertLess(b.state.shift, 0.15)  # ramping down, no step
    self.assertGreater(b.state.shift, 0.14)
    run(b, 20, blinker=True)
    self.assertFalse(run(b, 59).active)  # 3 s hold-off, then 2 s to enter
    self.assertFalse(run(b, 40).active)
    self.assertTrue(run(b, 1).active)

  def test_lane_change_drops_it_and_holds_off(self):
    b = LeftLaneBias()
    run(b, 40)
    lc = frame(lane_change=True)
    self.assertFalse(run(b, 30, f=lc).active)
    self.assertFalse(run(b, 99).active)
    self.assertTrue(run(b, 1).active)

  def test_lateral_off_or_slow_drops_it(self):
    b = LeftLaneBias()
    run(b, 40)
    self.assertFalse(run(b, 1, lat=False).active)
    run(b, 40)
    self.assertTrue(b.state.active)
    self.assertFalse(run(b, 1, v=8.9).active)
    self.assertFalse(run(b, 39, v=9.0).active)
    self.assertTrue(run(b, 1, v=9.0).active)

  def test_clamp_applied_with_filtered_width(self):
    b = LeftLaneBias()
    st = run(b, 200, f=frame(width=3.1), setting=0.40)
    self.assertAlmostEqual(st.allowed, 0.25, places=6)
    self.assertAlmostEqual(st.shift, 0.25, places=6)
    st = run(b, 200, f=frame(width=3.6, re0_gap=0.1), setting=0.40)
    self.assertAlmostEqual(st.allowed, 0.25, places=3)
    st = run(b, 300, f=frame(width=2.5), setting=0.40)
    self.assertAlmostEqual(st.shift, 0.0, places=5)

  def test_one_noisy_width_frame_does_not_jump_the_target(self):
    b = LeftLaneBias()
    run(b, 200, f=frame(width=3.6), setting=0.40)
    st = run(b, 1, f=frame(width=2.6), setting=0.40)
    self.assertGreater(st.allowed, 0.45)

  def test_own_offset_in_the_loop(self):
    b = LeftLaneBias()
    self.assertAlmostEqual(run(b, 200, own=-0.40, setting=0.25).shift, 0.10)  # allowed 0.50 at 3.6 m
    self.assertEqual(run(b, 200, own=-0.55, setting=0.25).shift, 0.0)
    self.assertAlmostEqual(run(b, 200, own=0.0, setting=0.25).shift, 0.25)

  def test_setting_off_is_exactly_nothing(self):
    b = LeftLaneBias()
    run(b, 100)
    st = run(b, 1, enabled=False)
    self.assertFalse(st.active)
    self.assertEqual(st.shift, 0.0)
    self.assertEqual(b.entries()[0], {"key": "MavLeftLaneShift", "value": b"0.0000"})
    self.assertEqual(float(b.entries()[0]["value"]), 0.0)
    st = run(b, 100, enabled=False)
    self.assertEqual((st.active, st.shift, st.target), (False, 0.0, 0.0))

  def test_zero_setting_never_shifts(self):
    b = LeftLaneBias()
    st = run(b, 100, setting=0.0)
    self.assertTrue(st.active)
    self.assertEqual(st.shift, 0.0)

  def test_never_on_two_lane_roads_or_wrong_lanes(self):
    for f in (MIDDLE, RIGHTMOST, TWO_LANE_EDGE_AT_CENTRE, TWO_LANE_EDGE_BEYOND):
      b = LeftLaneBias()
      st = run(b, 400, f=f)
      self.assertFalse(st.active)
      self.assertEqual(st.shift, 0.0)

  def test_entries(self):
    b = LeftLaneBias()
    run(b, 100)
    e = {x["key"]: x["value"] for x in b.entries()}
    self.assertEqual(e["MavLeftLaneActive"], b"1")
    self.assertAlmostEqual(float(e["MavLeftLaneShift"]), 0.15)
    self.assertAlmostEqual(float(e["MavLeftLaneAllowed"]), 0.50, places=2)
    self.assertEqual(e["MavLeftLaneLowSpeed"], b"0")
    self.assertTrue(all(math.isfinite(float(x["value"])) for x in b.entries()))


class TestLowSpeed(unittest.TestCase):
  """MavLeftLaneLowSpeed: detection from walking pace, held through stops."""

  def test_off_needs_9_mps(self):
    b = LeftLaneBias()
    self.assertFalse(run(b, 200, v=5.0, low=False).active)
    self.assertFalse(run(b, 200, v=5.0).active)  # the default is off

  def test_off_is_the_same_as_before(self):
    """The low-speed argument off gives the same states, frame for frame, as a call without it."""
    script = [dict(v=25.0)] * 60 + [dict(v=5.0)] * 30 + [dict(v=0.3, lat=False)] * 30 + [dict(v=25.0, blinker=True)] * 5 \
      + [dict(v=25.0)] * 120 + [dict(v=25.0, f=MIDDLE)] * 30 + [dict(v=12.0)] * 80
    a, b = LeftLaneBias(), LeftLaneBias()
    for kw in script:
      sa = run(a, 1, **kw)
      sb = run(b, 1, low=False, **kw)
      self.assertEqual((sa.active, sa.shift, sa.target, sa.allowed), (sb.active, sb.shift, sb.target, sb.allowed))

  def test_on_enters_at_walking_pace(self):
    b = LeftLaneBias()
    self.assertFalse(run(b, 39, v=1.2, low=True).active)
    st = run(b, 1, v=1.2, low=True)
    self.assertTrue(st.active)
    self.assertTrue(st.low_speed)
    self.assertEqual({e["key"]: e["value"] for e in b.entries()}["MavLeftLaneLowSpeed"], b"1")
    self.assertFalse(run(LeftLaneBias(), 200, v=0.8, low=True).active)  # never enters while stopped

  def test_standstill_hold_keeps_state_and_shift(self):
    b = LeftLaneBias()
    run(b, 100, v=4.0, low=True, setting=0.25)
    shift = b.state.shift
    self.assertGreater(shift, 0.2)
    # stopped: lateral off at standstill, cars hiding the lines (no usable frame)
    for _ in range(int(ml.STANDSTILL_HOLD_S / ml.DT)):
      st = run(b, 1, f=None, v=0.0, lat=False, low=True, setting=0.25)
      self.assertTrue(st.active and st.held)
      self.assertEqual(st.shift, shift)
    st = run(b, 1, f=MIDDLE, v=3.0, low=True, setting=0.25)  # moving again: no re-entry, no re-ramp
    self.assertTrue(st.active)
    self.assertFalse(st.held)

  def test_hold_times_out(self):
    b = LeftLaneBias()
    run(b, 100, v=4.0, low=True)
    run(b, int(ml.STANDSTILL_HOLD_S / ml.DT), f=None, v=0.0, lat=False, low=True)
    st = run(b, 1, f=None, v=0.0, lat=False, low=True)
    self.assertFalse(st.active)
    self.assertLess(st.shift, 0.15)  # ramping down from 0.15, no step
    self.assertGreater(st.shift, 0.14)

  def test_blinker_at_a_stop_drops(self):
    b = LeftLaneBias()
    run(b, 100, v=4.0, low=True)
    self.assertFalse(run(b, 1, v=0.0, lat=False, blinker=True, low=True).active)
    self.assertFalse(run(b, 200, v=0.0, lat=False, low=True).active)  # and does not come back while stopped

  def test_exit_debounce_below_and_above_9_mps(self):
    b = LeftLaneBias()
    run(b, 100, v=5.0, low=True)
    self.assertTrue(run(b, int(ml.EXIT_S_LOW / ml.DT) - 1, f=MIDDLE, v=5.0, low=True).active)
    self.assertFalse(run(b, 1, f=MIDDLE, v=5.0, low=True).active)
    b = LeftLaneBias()
    run(b, 100, v=20.0, low=True)
    self.assertFalse(run(b, int(ml.EXIT_S / ml.DT), f=MIDDLE, v=20.0, low=True).active)

  def test_lateral_off_while_moving_still_drops(self):
    b = LeftLaneBias()
    run(b, 100, v=4.0, low=True)
    self.assertFalse(run(b, 1, v=4.0, lat=False, low=True).active)

  def test_switch_off_resets_even_when_held(self):
    b = LeftLaneBias()
    run(b, 100, v=4.0, low=True)
    run(b, 10, f=None, v=0.0, lat=False, low=True)
    st = run(b, 1, enabled=False, low=True)
    self.assertEqual((st.active, st.shift, st.low_speed), (False, 0.0, False))


if __name__ == "__main__":
  unittest.main()
