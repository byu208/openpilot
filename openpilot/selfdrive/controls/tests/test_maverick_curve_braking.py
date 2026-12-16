"""Maverick tune (byu208): curve braking floor, longitudinal anti-windup and the per-frame curve flag."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from opendbc.car.structs import car
from openpilot.cereal import custom
from openpilot.common import maverick_settings as mav
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib import longitudinal_planner as lp
from openpilot.selfdrive.controls.lib.longcontrol import ANTI_WINDUP_GAP, LongControl, windup_blocked
from openpilot.sunnypilot.selfdrive.controls.controlsd_ext import ControlsExt

SP = custom.LongitudinalPlanSP.LongitudinalPlanSource


class SettingsFile(unittest.TestCase):
  def setUp(self):
    self._dir = tempfile.TemporaryDirectory()
    self._old_path = mav.PATH
    mav.PATH = Path(self._dir.name) / "maverick_tune.json"
    mav._cache_mtime = None

  def tearDown(self):
    mav.PATH = self._old_path
    mav._cache_mtime = None
    self._dir.cleanup()

  def write(self, **values):
    mav.PATH.write_text(json.dumps(values))
    mav._cache_mtime = None


class TestCurveBrakingFloor(SettingsFile):
  def test_plain_cruise_keeps_a_cruise_min(self):
    for source in (SP.cruise, SP.speedLimitAssist):
      self.assertEqual(lp.cruise_accel_min(source), lp.A_CRUISE_MIN)

  def test_curve_sources_use_mav_curve_brake(self):
    self.write(MavCurveBrake=1.0)
    for source in (SP.sccVision, SP.sccMap):
      self.assertAlmostEqual(lp.cruise_accel_min(source), -1.0)

  def test_default_and_menu_range(self):
    self.assertAlmostEqual(lp.mav_curve_accel_min(), -mav.SETTINGS["MavCurveBrake"][0])
    self.write(MavCurveBrake=9.0)  # the settings file clamps to the menu's 1.5 (since 2026-12-15; was 1.2)
    self.assertAlmostEqual(lp.mav_curve_accel_min(), -1.5)
    self.write(MavCurveBrake=1.4)
    self.assertAlmostEqual(lp.mav_curve_accel_min(), -1.4)
    self.write(MavCurveBrake=0.1)
    self.assertAlmostEqual(lp.mav_curve_accel_min(), -0.5)

  def test_hard_bound_whatever_the_settings_return(self):
    with patch.object(mav, "get", return_value=3.0):
      self.assertAlmostEqual(lp.mav_curve_accel_min(), -1.5)
    with patch.object(mav, "get", return_value=float("nan")):
      self.assertAlmostEqual(lp.mav_curve_accel_min(), -mav.SETTINGS["MavCurveBrake"][0])
    with patch.object(mav, "get", side_effect=OSError):
      self.assertAlmostEqual(lp.mav_curve_accel_min(), -mav.SETTINGS["MavCurveBrake"][0])

  def run_cruise(self, a_min, seconds=5.0, v_ego=29.0, v_cruise=21.0):
    a = 0.0
    out = []
    for _ in range(int(seconds / DT_MDL)):
      a = lp.get_cruise_accel(v_cruise, v_ego, a, a, DT_MDL, a_min=a_min)
      out.append(a)
    return out

  def test_cruise_law_floor_and_jerk(self):
    stock = self.run_cruise(lp.A_CRUISE_MIN)
    self.assertAlmostEqual(min(stock), -0.5)
    for a_prev in (0.0, -0.45):  # the default floor is still A_CRUISE_MIN
      self.assertEqual(lp.get_cruise_accel(21.0, 29.0, a_prev, a_prev, DT_MDL),
                       lp.get_cruise_accel(21.0, 29.0, a_prev, a_prev, DT_MDL, a_min=lp.A_CRUISE_MIN))
    curve = self.run_cruise(-1.0)
    self.assertAlmostEqual(min(curve), -1.0)
    # the cruise jerk limit still holds: at 29 m/s about 0.75 m/s^3, so -1.0 takes more than a second
    j = float(np.interp(29.0, lp.J_CRUISE_BP, lp.J_CRUISE_VALS))
    steps = [b - a for a, b in zip(curve, curve[1:], strict=False)]
    self.assertGreaterEqual(min(steps), -j * DT_MDL - 1e-9)
    self.assertGreater(curve[int(1.0 / DT_MDL)], -1.0)


class TestMapRampThroughTheCruiseLaw(SettingsFile):
  """2026-12-16 (R3): the map curve target is a ramp planned at 0.6 m/s^2. Fed through the cruise law, with the curve
  floor and jerk unchanged, the truck slows at about the ramp's rate, never past -MavCurveBrake, and reaches the curve
  speed before the point."""
  def drive(self, brake):
    from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control import map_controller as mc
    self.write(MavCurveBrake=brake)
    a_min = lp.cruise_accel_min(SP.sccMap)
    v, s, a, tv, d_point, lead = 29.0, 0.0, 0.0, 20.0, 600.0, 1.5
    peak, v_at = 0.0, None
    while s < d_point:
      target = min(29.0, mc.map_ramp_speed(v, tv, d_point - s, lead))
      a = lp.get_cruise_accel(target, v, a, a, DT_MDL, a_min=a_min, j_min=lp.cruise_jerk_min(SP.sccMap))
      peak = min(peak, a)
      v = max(0.0, v + a * DT_MDL)
      s += v * DT_MDL
      if v_at is None and d_point - s <= tv * lead:
        v_at = v
    return peak, v_at, v

  def test_gentle_and_on_time(self):
    try:
      peak, v_lead, v_point = self.drive(1.0)
    except ImportError as e:  # the map controller needs the messaging stack (device)
      self.skipTest(f"map controller not importable here: {e}")
    self.assertGreater(peak, -0.9)  # about the 0.6 plan plus the cruise law's catch-up, far from -1.0
    self.assertLess(peak, -0.5)
    self.assertLess(v_lead, 20.0 + 0.5)  # at the curve speed by lead time before the point
    self.assertLess(v_point, 20.0 + 0.3)

  def test_floor_still_bounds_it(self):
    try:
      peak, _, _ = self.drive(0.5)
    except ImportError as e:
      self.skipTest(f"map controller not importable here: {e}")
    self.assertGreaterEqual(peak, -0.5 - 1e-9)


def get_cruise_accel_335fef859(v_cruise, v_ego, a_cruise_prev, a_target_prev, dt, a_min=lp.A_CRUISE_MIN):
  """The cruise law exactly as it was before the curve jerk (335fef859), for the bit-identity check."""
  from openpilot.selfdrive.controls.lib.drive_helpers import smooth_value
  from opendbc.car.interfaces import ACCEL_MAX
  target_accel = smooth_value(v_cruise - v_ego, a_cruise_prev, tau=1.0, dt=dt)
  target_accel = np.clip(target_accel, a_min, ACCEL_MAX)
  j_cruise = np.interp(v_ego, lp.J_CRUISE_BP, lp.J_CRUISE_VALS)
  return float(np.clip(target_accel, min(a_cruise_prev, a_target_prev) - j_cruise * dt, a_cruise_prev + j_cruise * dt))


class TestCurveJerk(SettingsFile):
  """2026-12-15: a curve speed may change the cruise accel at up to 1.5 m/s^3; everything else keeps J_CRUISE."""
  def test_only_curve_sources_get_the_curve_jerk(self):
    self.assertEqual(lp.MAV_CURVE_JERK, 1.5)
    for source in SP.schema.enumerants.values():
      with self.subTest(source=source):
        expected = 1.5 if source in (SP.sccVision, SP.sccMap) else None
        self.assertEqual(lp.cruise_jerk_min(source), expected)

  def test_non_curve_cruise_law_bit_identical(self):
    """Set-speed changes, the stock floor and any a_min: with j_min None (every non-curve source) the cruise law
    returns exactly what 335fef859 returned, over a grid that covers speed-ups, slow-downs and both clip sides."""
    n = 0
    for v_cruise in (0.0, 5.0, 13.4, 21.0, 29.0, 40.0):
      for v_ego in (0.0, 3.0, 9.9, 10.0, 17.0, 25.0, 29.0, 33.0, 45.0):
        for a_prev in (-1.4, -0.5, -0.2, 0.0, 0.3, 1.5):
          for a_tgt_prev in (-2.0, -0.5, 0.0, 0.8):
            for a_min in (lp.A_CRUISE_MIN, -1.0, -1.5):
              for dt in (DT_MDL, 0.01):
                ref = get_cruise_accel_335fef859(v_cruise, v_ego, a_prev, a_tgt_prev, dt, a_min=a_min)
                self.assertEqual(lp.get_cruise_accel(v_cruise, v_ego, a_prev, a_tgt_prev, dt, a_min=a_min), ref)
                self.assertEqual(lp.get_cruise_accel(v_cruise, v_ego, a_prev, a_tgt_prev, dt, a_min=a_min, j_min=None), ref)
                n += 1
    self.assertEqual(n, 6 * 9 * 6 * 4 * 3 * 2)

  def run_curve(self, j_min, v_ego=29.0, a_min=-1.5, seconds=3.0):
    a, out = 0.0, []
    for _ in range(int(seconds / DT_MDL)):
      a = lp.get_cruise_accel(15.0, v_ego, a, a, DT_MDL, a_min=a_min, j_min=j_min)
      out.append(a)
    return out

  def test_curve_jerk_faster_onset_same_floor(self):
    stock = self.run_curve(None)
    curve = self.run_curve(lp.MAV_CURVE_JERK)
    steps = [b - a for a, b in zip(curve, curve[1:], strict=False)]
    self.assertGreaterEqual(min(steps), -1.5 * DT_MDL - 1e-9)  # never faster than 1.5 m/s^3
    self.assertAlmostEqual(min(steps), -1.5 * DT_MDL, places=6)  # and it does use it
    self.assertAlmostEqual(min(curve), -1.5)  # the floor still holds, never beyond 1.5
    t_curve = next(i for i, a in enumerate(curve) if a <= -1.0) * DT_MDL
    t_stock = next(i for i, a in enumerate(stock) if a <= -1.0) * DT_MDL
    self.assertLess(t_curve, 0.75)  # 1.0 m/s^2 in about 0.7 s at 1.5 m/s^3
    self.assertGreater(t_stock, 1.2)  # J_CRUISE at 29 m/s is about 0.75 m/s^3

  def test_curve_jerk_never_lowers_a_higher_j_cruise(self):
    # below 10 m/s J_CRUISE is already 1.2-1.6: the curve jerk is a minimum, not a replacement
    self.assertEqual(lp.get_cruise_accel(0.0, 2.0, 0.0, 0.0, DT_MDL, a_min=-1.5, j_min=1.5),
                     lp.get_cruise_accel(0.0, 2.0, 0.0, 0.0, DT_MDL, a_min=-1.5))
    self.assertAlmostEqual(lp.get_cruise_accel(0.0, 2.0, 0.0, 0.0, DT_MDL, a_min=-1.5, j_min=1.5),
                           -float(np.interp(2.0, lp.J_CRUISE_BP, lp.J_CRUISE_VALS)) * DT_MDL)

  def test_planned_curve_decel_never_beyond_1_5(self):
    self.write(MavCurveBrake=9.0)
    a_min = lp.cruise_accel_min(SP.sccVision)
    self.assertAlmostEqual(a_min, -1.5)
    self.assertAlmostEqual(min(self.run_curve(lp.MAV_CURVE_JERK, a_min=a_min, seconds=6.0)), -1.5)

  def test_planner_passes_the_source_jerk(self):
    import inspect
    src = inspect.getsource(lp.LongitudinalPlanner.update)
    self.assertIn("j_min=cruise_jerk_min(self.source)", src)
    self.assertIn("a_min=cruise_accel_min(self.source)", src)


def long_control():
  CP = car.CarParams.new_message()
  CP.longitudinalTuning.kiBP = [0.]
  CP.longitudinalTuning.kiV = [0.5]
  CP.stopAccel = -2.0
  return LongControl(CP, custom.CarParamsSP.new_message())


def cs(a_ego=0.0, v_ego=27.0):
  return NS(aEgo=a_ego, vEgo=v_ego, brakePressed=False, cruiseState=NS(standstill=False))


class TestAntiWindup(unittest.TestCase):
  def test_windup_blocked(self):
    self.assertFalse(windup_blocked(None, -1.0, -0.5))
    self.assertTrue(windup_blocked(0.0, -ANTI_WINDUP_GAP - 0.01, -0.5))
    self.assertFalse(windup_blocked(0.0, -ANTI_WINDUP_GAP + 0.01, -0.5))  # within the gap
    self.assertFalse(windup_blocked(0.0, -1.0, 0.1))  # error would unwind it
    self.assertFalse(windup_blocked(-1.0, 0.0, -0.5))  # sent more braking than asked (creep compensation): no freeze

  def run_hold(self, accel_sent, frames=300):
    """The plan asks -0.5 while the car code holds the brake at accel_sent; the truck does not slow (aEgo 0)."""
    loc = long_control()
    out = []
    for _ in range(frames):
      out.append(loc.update(True, cs(), -0.5, False, (-3.5, 2.0), accel_sent=accel_sent))
    return loc, out

  def test_held_brake_winds_up_without_anti_windup(self):
    loc, out = self.run_hold(None)
    self.assertAlmostEqual(out[-1], -1.25, places=6)  # 3 s at ki 0.5 on a 0.5 error: -0.5 - 0.75

  def test_held_brake_does_not_wind_up(self):
    loc, out = self.run_hold(0.0)
    # the feedforward alone is 0.5 below what is sent, so after the first frame the integrator stays put
    self.assertAlmostEqual(out[-1], -0.5 - 0.5 * 0.01 * 0.5)
    self.assertAlmostEqual(out[-1], out[1])

  def test_release_after_hold_has_no_braking_tail(self):
    for sent, tail in ((None, True), (0.0, False)):
      with self.subTest(anti_windup=sent is not None):
        loc, _ = self.run_hold(sent)
        after = loc.update(True, cs(), 0.0, False, (-3.5, 2.0), accel_sent=sent)  # the plan lets go
        self.assertEqual(after < -0.5, tail)

  def test_followed_request_integrates_as_before(self):
    # sent follows the request: the integrator works exactly as without the anti-windup
    a, b = long_control(), long_control()
    for _ in range(100):
      ra = a.update(True, cs(a_ego=-0.2), -0.5, False, (-3.5, 2.0), accel_sent=None)
      rb = b.update(True, cs(a_ego=-0.2), -0.5, False, (-3.5, 2.0), accel_sent=float(b.last_output_accel))
      self.assertAlmostEqual(ra, rb)


class FakeSM(dict):
  def __init__(self, lp_source, sp_source, alive=True):
    super().__init__(longitudinalPlan=NS(longitudinalPlanSource=lp_source),
                     longitudinalPlanSP=NS(longitudinalPlanSource=sp_source))
    self.alive = {"longitudinalPlan": alive, "longitudinalPlanSP": alive}


class TestCurveFlag(unittest.TestCase):
  def test_flag_only_while_a_curve_speed_binds(self):
    self.assertTrue(ControlsExt.mav_curve_braking(FakeSM("cruise", "sccVision")))
    self.assertTrue(ControlsExt.mav_curve_braking(FakeSM("cruise", "sccMap")))
    self.assertFalse(ControlsExt.mav_curve_braking(FakeSM("cruise", "cruise")))
    self.assertFalse(ControlsExt.mav_curve_braking(FakeSM("cruise", "speedLimitAssist")))
    self.assertFalse(ControlsExt.mav_curve_braking(FakeSM("lead0", "sccMap")))  # a lead binds, not the curve
    self.assertFalse(ControlsExt.mav_curve_braking(FakeSM("e2e", "sccVision")))
    self.assertFalse(ControlsExt.mav_curve_braking(FakeSM("cruise", "sccMap", alive=False)))

  def test_flag_with_real_messages(self):
    from openpilot.cereal import log
    lp_msg = log.LongitudinalPlan.new_message(longitudinalPlanSource="cruise")
    sp_msg = custom.LongitudinalPlanSP.new_message(longitudinalPlanSource="sccMap")
    sm = FakeSM(None, None)
    sm["longitudinalPlan"], sm["longitudinalPlanSP"] = lp_msg, sp_msg
    self.assertTrue(ControlsExt.mav_curve_braking(sm))
    sp_msg.longitudinalPlanSource = "cruise"
    self.assertFalse(ControlsExt.mav_curve_braking(sm))

  def test_entry_wire_format_and_never_raises(self):
    self.assertEqual(ControlsExt.mav_curve_braking_entry(FakeSM("cruise", "sccMap")),
                     {"key": "MavCurveBraking", "value": b"1"})
    self.assertEqual(ControlsExt.mav_curve_braking_entry({}), {"key": "MavCurveBraking", "value": b"0"})  # no .alive


if __name__ == "__main__":
  unittest.main()
