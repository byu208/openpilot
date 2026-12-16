"""Maverick tune (byu208): camera curve slowing that waits until the curve is near (vision_controller.py).

Routes 00000007/00000008 (2026-12-15): upstream SCC-V braked as soon as a curve showed up in the model's ~10 s plan
and aimed 2-5 mph below the curve speed (a_target x 4 s). The Maverick approach target only brakes when the plan's
curve is close enough to need it, never below the curve speed, and in the curve the measured lateral accel decides.
"""
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from openpilot.common import maverick_settings as mav
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control import MIN_V
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control import vision_controller as vc

VisionState = vc.VisionState
T = np.array(ModelConstants.T_IDXS)


def plan(v, curve_from=None, curve_to=1e9, curvature=0.0):
  """A 33-point model plan at constant speed v; curvature (1/m) on [curve_from, curve_to] m ahead."""
  x = v * T
  k = np.where((x >= curve_from) & (x <= curve_to), curvature, 0.0) if curve_from is not None else np.zeros_like(x)
  rate = k * v  # yaw rate = curvature x speed
  return NS(position=NS(x=x.tolist()), velocity=NS(x=[v] * len(x)), orientationRate=NS(z=rate.tolist()))


def sm(model, curvature=0.0):
  return {"modelV2": model, "controlsState": NS(curvature=curvature)}


class Settings(unittest.TestCase):
  def setUp(self):
    self._dir = tempfile.TemporaryDirectory()
    self._old_path = mav.PATH
    mav.PATH = Path(self._dir.name) / "maverick_tune.json"
    mav.PATH.write_text(json.dumps({"MavCurveLatAccel": 1.4}))
    mav._cache_mtime = None

  def tearDown(self):
    mav.PATH = self._old_path
    mav._cache_mtime = None
    self._dir.cleanup()

  def controller(self, maverick=True):
    with patch("openpilot.common.bluepilot.is_bluepilot", return_value=maverick):
      c = vc.SmartCruiseControlVision()
    # BluePilot: sunnypilot's own toggle off, MavVisionCurve (default on) enables it. Upstream: its toggle on.
    c.params = NS(get_bool=lambda k: not maverick)
    c.enabled = not maverick
    return c

  def drive(self, c, model, v=25.0, curvature=0.0, frames=3):
    for _ in range(frames):
      with patch("openpilot.common.bluepilot.is_bluepilot", return_value=c.maverick):
        c.update(sm(model, curvature), True, False, v, 0.0, 30.0)
    return c.output_v_target


class TestApproachSpeed(unittest.TestCase):
  """mav_approach_speed: the pure distance rule."""
  def test_constants(self):
    self.assertEqual((vc.MAV_PLAN_DECEL, vc.MAV_PLAN_LAG), (1.0, 1.0))
    self.assertEqual(vc._ENTERING_PRED_LAT_ACC_TH, 1.3)  # kept
    self.assertEqual((vc._ENTERING_SMOOTH_DECEL_BP, vc._ENTERING_SMOOTH_DECEL_V), ([1.3, 3.], [-0.2, -1.]))  # kept

  def test_straight_or_gentle_plan_asks_nothing(self):
    p = plan(25.0)
    self.assertEqual(vc.mav_approach_speed(25.0, 1.4, p.position.x, p.orientationRate.z, p.velocity.x), math.inf)
    k = 1.4 / 26.0 ** 2  # curve speed 26 m/s, faster than we go
    p = plan(25.0, 0.0, 1e9, k)
    self.assertEqual(vc.mav_approach_speed(25.0, 1.4, p.position.x, p.orientationRate.z, p.velocity.x), math.inf)
    self.assertEqual(vc.mav_approach_speed(25.0, 1.4, [], [], []), math.inf)

  def test_onset_distance(self):
    # 25 m/s to a 15 m/s curve at 1.0 m/s^2 after 1.0 s: brake from 25 + (625 - 225) / 2 = 225 m before it
    v, v_c = 25.0, 15.0
    k = 1.4 / v_c ** 2
    x_on = v * vc.MAV_PLAN_LAG + (v ** 2 - v_c ** 2) / (2 * vc.MAV_PLAN_DECEL)
    self.assertAlmostEqual(x_on, 225.0)
    for x, brakes in ((235.0, False), (226.0, False), (224.0, True), (150.0, True)):
      got = vc.mav_approach_speed(v, 1.4, [x], [k * v], [v])
      self.assertEqual(got < v, brakes, msg=x)
      self.assertAlmostEqual(got, math.sqrt(v_c ** 2 + 2 * (x - v)), msg=x)

  def test_at_the_curve_target_is_the_curve_speed_never_below(self):
    v, v_c = 25.0, 15.0
    k = 1.4 / v_c ** 2
    for x in (0.0, 10.0, 25.0):  # within the lag distance
      self.assertAlmostEqual(vc.mav_approach_speed(v, 1.4, [x], [k * v], [v]), v_c, msg=x)
    for x in np.linspace(0, 400, 81):
      self.assertGreaterEqual(vc.mav_approach_speed(v, 1.4, [x], [k * v], [v]), v_c - 1e-9)

  def test_sharpest_point_that_binds_wins(self):
    v = 25.0
    near_gentle = (1.4 / 20.0 ** 2, 60.0)  # 20 m/s curve 60 m ahead
    far_sharp = (1.4 / 10.0 ** 2, 150.0)  # 10 m/s curve 150 m ahead
    got = vc.mav_approach_speed(v, 1.4, [near_gentle[1], far_sharp[1]], [near_gentle[0] * v, far_sharp[0] * v], [v, v])
    self.assertAlmostEqual(got, min(math.sqrt(400 + 2 * 35), math.sqrt(100 + 2 * 125)))

  def test_curvature_from_yaw_rate_and_plan_speed(self):
    # the plan slows to 12 m/s at the curve: curvature = yaw rate / plan speed, not / v_ego
    k = 1.4 / 15.0 ** 2
    got = vc.mav_approach_speed(25.0, 1.4, [0.0], [k * 12.0], [12.0])
    self.assertAlmostEqual(got, 15.0)
    self.assertAlmostEqual(vc.mav_approach_speed(25.0, 1.4, [0.0], [0.5], [0.0]), math.sqrt(1.4 / 0.5))  # speed floor 1 m/s


class TestController(Settings):
  def test_far_curve_no_braking_even_while_entering(self):
    c = self.controller()
    k = 2.8 / 25.0 ** 2  # a curve that predicts 2.8 m/s^2 at our 25 m/s: upstream enters and brakes at once
    model = plan(25.0, 230.0, 1e9, k)
    out = self.drive(c, model)
    self.assertEqual(c.state, VisionState.entering)
    self.assertGreater(out, 25.0)  # 230 m out (onset 225 m): nothing to brake for yet, only no speeding up past it
    self.assertEqual(self.drive(c, plan(25.0, 400.0, 1e9, k)), V_CRUISE_UNSET)  # beyond the plan: no target at all

    up = self.controller(maverick=False)
    up_out = self.drive(up, model)
    self.assertEqual(up.state, VisionState.entering)
    self.assertLess(up_out, 25.0 * math.sqrt(1.4 / 2.8))  # upstream: below the curve speed, 230 m early

  def test_near_curve_brakes_to_no_less_than_curve_speed(self):
    c = self.controller()
    k = 2.8 / 25.0 ** 2
    v_c = math.sqrt(1.4 / k)
    model = plan(25.0, 100.0, 1e9, k)
    x0 = min(x for x in model.position.x if x >= 100.0)  # the first plan point in the curve
    out = self.drive(c, model)
    self.assertEqual(c.state, VisionState.entering)
    self.assertLess(out, 25.0)
    self.assertGreaterEqual(out, v_c)
    self.assertAlmostEqual(out, math.sqrt(v_c ** 2 + 2 * (x0 - 25.0) * vc.MAV_PLAN_DECEL), places=4)
    out = self.drive(c, plan(25.0, 0.0, 1e9, k))  # at the curve, not yet turning (no lateral accel measured)
    self.assertAlmostEqual(out, v_c, places=3)

  def test_onset_moves_with_distance(self):
    k = 2.8 / 25.0 ** 2
    outs = {}
    for x in (300.0, 220.0, 160.0, 80.0):
      c = self.controller()
      outs[x] = self.drive(c, plan(25.0, x, 1e9, k))
    self.assertEqual(outs[300.0], V_CRUISE_UNSET)
    self.assertLess(outs[160.0], 25.0)
    self.assertLess(outs[80.0], outs[160.0])  # closer: lower target

  def test_in_curve_uses_measured_lateral_accel(self):
    v = 20.0
    k_meas = 1.8 / v ** 2  # turning needs 1.6 measured
    c = self.controller()
    model = plan(v, 0.0, 1e9, 3.0 / v ** 2)  # the model over-predicts (3.0)
    self.drive(c, model, v=v, curvature=k_meas, frames=4)
    self.assertEqual(c.state, VisionState.turning)
    a_t = float(np.interp(1.8, vc._TURNING_ACC_BP, vc._TURNING_ACC_V))
    self.assertAlmostEqual(c.output_v_target, v * math.sqrt(1.4 / 1.8) + a_t * vc._NO_OVERSHOOT_TIME_HORIZON, places=4)
    # upstream would judge by the 3.0 prediction: lower
    self.assertGreater(c.output_v_target, v * math.sqrt(1.4 / 3.0) + a_t * vc._NO_OVERSHOOT_TIME_HORIZON)

  def test_leaving_also_measured(self):
    v = 20.0
    c = self.controller()
    model = plan(v, 0.0, 1e9, 3.0 / v ** 2)
    self.drive(c, model, v=v, curvature=1.8 / v ** 2, frames=4)
    self.drive(c, model, v=v, curvature=1.2 / v ** 2, frames=1)
    self.assertEqual(c.state, VisionState.leaving)
    self.assertAlmostEqual(c.output_v_target, v * math.sqrt(1.4 / 1.2) + vc._LEAVING_ACC * vc._NO_OVERSHOOT_TIME_HORIZON,
                           places=4)

  def test_min_v_floor(self):
    c = self.controller()
    c.is_active, c.state, c.v_approach = True, VisionState.entering, 1.0
    self.assertEqual(c.get_v_target_from_control(), MIN_V)

  def test_upstream_formula_when_not_bluepilot(self):
    c = self.controller(maverick=False)
    k = 2.8 / 25.0 ** 2
    out = self.drive(c, plan(25.0, 100.0, 1e9, k))
    self.assertAlmostEqual(out, max(c.v_target, MIN_V) + c.a_target * vc._NO_OVERSHOOT_TIME_HORIZON)

  def test_switched_off_or_disengaged_asks_nothing(self):
    mav.PATH.write_text(json.dumps({"MavCurveLatAccel": 1.4, "MavVisionCurve": False}))
    mav._cache_mtime = None
    c = self.controller()
    k = 2.8 / 25.0 ** 2
    self.assertEqual(self.drive(c, plan(25.0, 50.0, 1e9, k)), V_CRUISE_UNSET)
    self.assertEqual(c.state, VisionState.disabled)
    mav.PATH.write_text(json.dumps({"MavCurveLatAccel": 1.4}))
    mav._cache_mtime = None
    c = self.controller()
    for _ in range(3):
      with patch("openpilot.common.bluepilot.is_bluepilot", return_value=True):
        c.update(sm(plan(25.0, 50.0, 1e9, k)), False, False, 25.0, 0.0, 30.0)  # long control off
    self.assertEqual(c.output_v_target, V_CRUISE_UNSET)

  def test_no_curve_no_target(self):
    c = self.controller()
    self.assertEqual(self.drive(c, plan(25.0)), V_CRUISE_UNSET)
    self.assertEqual(c.state, VisionState.enabled)


# Regression, 2026-12-15 drive home: the tests above hand the controller Python lists (SimpleNamespace), which slice.
# In plannerd, sm['modelV2'].position.x is a capnp list reader, which takes an integer index but no slice, so
# mav_approach_speed's x[:n] raised "TypeError: an integer is required" on the first engaged frame and plannerd died
# ("TAKE CONTROL IMMEDIATELY / Process Not Running"). These tests use the same reader types plannerd gets.
def capnp_sm(model, curvature=0.0):
  """{modelV2, controlsState} as SubMaster hands them to plannerd: readers parsed from serialized messages."""
  import openpilot.cereal.messaging as messaging
  m = messaging.new_message("modelV2")
  md = m.modelV2
  md.position.x = [float(v) for v in model.position.x]
  md.position.y = [0.0] * len(model.position.x)
  md.velocity.x = [float(v) for v in model.velocity.x]
  md.orientationRate.z = [float(v) for v in model.orientationRate.z]
  c = messaging.new_message("controlsState")
  c.controlsState.curvature = float(curvature)
  return {"modelV2": messaging.log_from_bytes(m.to_bytes()).modelV2,
          "controlsState": messaging.log_from_bytes(c.to_bytes()).controlsState}


class TestLiveMessageTypes(Settings):
  def test_reader_lists_do_not_slice(self):
    # the premise: if this ever stops raising, the reason for the copy in mav_approach_speed is gone, nothing more
    md = capnp_sm(plan(25.0))["modelV2"]
    with self.assertRaises(TypeError):
      md.position.x[:3]

  def test_approach_speed_takes_capnp_lists(self):
    k = 2.8 / 25.0 ** 2
    p = plan(25.0, 100.0, 1e9, k)
    md = capnp_sm(p)["modelV2"]
    from_lists = vc.mav_approach_speed(25.0, 1.4, p.position.x, p.orientationRate.z, p.velocity.x)
    from_capnp = vc.mav_approach_speed(25.0, 1.4, md.position.x, md.orientationRate.z, md.velocity.x)
    self.assertLess(from_capnp, 25.0)
    self.assertAlmostEqual(from_capnp, from_lists, places=4)  # float32 on the wire
    straight = capnp_sm(plan(25.0))["modelV2"]
    self.assertEqual(vc.mav_approach_speed(25.0, 1.4, straight.position.x, straight.orientationRate.z,
                                           straight.velocity.x), math.inf)
    # ndarrays (what the upstream code builds) also work
    self.assertAlmostEqual(vc.mav_approach_speed(25.0, 1.4, np.array(p.position.x), np.array(p.orientationRate.z),
                                                 np.array(p.velocity.x)), from_lists)

  def test_controller_engaged_with_capnp_messages(self):
    # entering, turning and leaving, engaged, on the message types plannerd gets: no exception, same targets as lists
    v = 20.0
    k = 2.8 / 25.0 ** 2
    steps = [(plan(25.0, 100.0, 1e9, k), 25.0, 0.0, 3), (plan(v, 0.0, 1e9, 3.0 / v ** 2), v, 1.8 / v ** 2, 4),
             (plan(v, 0.0, 1e9, 3.0 / v ** 2), v, 1.2 / v ** 2, 1), (plan(v), v, 0.0, 3)]
    a, b = self.controller(), self.controller()
    for model, speed, curv, frames in steps:
      for _ in range(frames):
        with patch("openpilot.common.bluepilot.is_bluepilot", return_value=True):
          a.update(capnp_sm(model, curv), True, False, speed, 0.0, 30.0)
          b.update(sm(model, curv), True, False, speed, 0.0, 30.0)
        self.assertEqual(a.state, b.state)
        self.assertAlmostEqual(a.output_v_target, b.output_v_target, places=3)
    self.assertFalse(a.mav_failed)
    self.assertTrue(a.maverick)

  def test_error_in_maverick_approach_falls_back_and_logs_once(self):
    # guard: an exception in the Maverick addition switches it off (sunnypilot's own target) instead of killing plannerd
    k = 2.8 / 25.0 ** 2
    model = plan(25.0, 100.0, 1e9, k)
    c = self.controller()
    with patch.object(vc, "mav_approach_speed", side_effect=TypeError("boom")), \
         patch.object(vc.cloudlog, "exception") as log, \
         patch("openpilot.common.bluepilot.is_bluepilot", return_value=True):  # still BluePilot after the fallback
      for _ in range(5):
        c.update(sm(model), True, False, 25.0, 0.0, 30.0)
    out = c.output_v_target
    self.assertEqual(log.call_count, 1)
    self.assertTrue(c.mav_failed)
    self.assertFalse(c.maverick)
    self.assertEqual(c.state, VisionState.entering)
    self.assertAlmostEqual(c.a_lat_reg_max, 1.4)  # Curve Speed still applies
    # sunnypilot's own SCC-V target, as before 2026-12-15
    self.assertAlmostEqual(out, max(c.v_target, MIN_V) + c.a_target * vc._NO_OVERSHOOT_TIME_HORIZON)
    self.assertLess(out, 25.0)


if __name__ == "__main__":
  unittest.main()
