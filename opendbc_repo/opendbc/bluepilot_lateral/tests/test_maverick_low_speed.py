"""Maverick tune (byu208): the left-lane shift below BluePilot's positioning range (core/maverick_low_speed.py and its
use in lateral_curv_ext.py). Curvature sign: openpilot's, positive = right; model y positive = right."""
import math
import unittest
from types import SimpleNamespace

import numpy as np

from ...car.ford.interface import CarInterface
from ...car.ford.values import CAR
from ..core import maverick_low_speed as mls
from ..core.carcontroller_ext import SharedLateralState
from ..core.lateral_curv_ext import LateralCurvExt, mav_left_lane_low_speed
from ..core.values_ext import MODEL_T_IDXS
from ..params.param_store import ParamStore

N = len(MODEL_T_IDXS)
XS = [float(x) for x in np.linspace(0.0, 60.0, N)]
BASE = {"enable_lane_positioning_curv": b"1", "enable_lane_full_mode_curv": b"1", "LC_PID_gain_UI_curv": b"5.0",
        "custom_path_offset_curv": b"0.0"}
ON = {**BASE, "MavLeftLaneShift": b"0.2500", "MavLeftLaneLowSpeed": b"1"}
CP = CarInterface.get_non_essential_params(CAR.FORD_MAVERICK_MK1)


def _model(centre=0.0, heading=0.0, width=3.4, probs=(0.1, 0.95, 0.95, 0.9), lane_change=0):
  """Lane centre at y=centre at x=0, the lane running at -heading rad in the truck frame (truck heading right of it)."""
  def line(y0):
    return SimpleNamespace(x=XS, y=[y0 - heading * x for x in XS])
  return SimpleNamespace(orientationRate=SimpleNamespace(z=[0.0] * N), position=SimpleNamespace(x=[0.0] * N, y=[0.0] * N),
                         laneLines=[line(centre - 1.5 * width), line(centre - width / 2), line(centre + width / 2),
                                    line(centre + 1.5 * width)],
                         laneLineProbs=list(probs), laneLineStds=[0.2] * 4,
                         meta=SimpleNamespace(laneChangeState=lane_change, laneChangeDirection=0))


def _cs(v, pressed=False, blinker=False):
  return SimpleNamespace(out=SimpleNamespace(vEgoRaw=v, steeringPressed=pressed, steeringAngleDeg=0.0, yawRate=0.0,
                                             leftBlinker=blinker, rightBlinker=False))


class Runner:
  def __init__(self, model=None):
    self.lat = LateralCurvExt(SimpleNamespace(model=model or _model(), get_current_curvature=lambda CS: 0.0),
                              SharedLateralState())
    self.last = 0.0

  def step(self, params, v=5.0, pressed=False, blinker=False, model=None, desired=0.0):
    if model is not None:
      self.lat.inputs.model = model
    self.lat.update_lateral_params(ParamStore(params.items()))
    r = self.lat.update(SimpleNamespace(latActive=True), _cs(v, pressed, blinker), SimpleNamespace(curvature=desired),
                        self.last, CP)
    self.last = r.apply_curvature
    return r


def _series(params, n=80, **kw):
  run = Runner()
  return [run.step(params, **kw) for _ in range(n)], run


class TestLaw(unittest.TestCase):
  def test_sign(self):
    # centred in the lane, target 0.25 m left: steer left (negative curvature)
    self.assertLess(mls.raw_correction(5.0, 0.0, 0.0, -0.25), 0.0)
    self.assertGreater(mls.raw_correction(5.0, 0.0, 0.0, 0.25), 0.0)
    self.assertEqual(mls.raw_correction(5.0, 0.0, 0.0, 0.0), 0.0)
    # already heading left fast enough: steer back right to damp it
    self.assertGreater(mls.raw_correction(5.0, 0.0, 0.0 + 0.05 * mls.HEADING_LOOKAHEAD, -0.25), 0.0)

  def test_bounds(self):
    for v in (0.5, 1.0, 3.0, 8.0, 14.0):
      for e in (-5.0, -0.25, 0.25, 5.0):
        for c_ahead in (-1.0, 0.0, 1.0):
          self.assertLessEqual(abs(mls.raw_correction(v, 0.0, c_ahead, e)), mls.CURVATURE_MAX)

  def test_weight_hands_over_without_stacking(self):
    for v in np.arange(0.0, 20.0, 0.25):
      s = float(np.interp(v, [0.0, 9.0, 15.0], [0.0, 0.0, 1.0]))  # BluePilot's speed factor
      w = mls.weight(v, s)
      self.assertGreaterEqual(w, 0.0)
      self.assertLessEqual(w + s, 1.0 + 1e-12)
    self.assertEqual(mls.weight(0.0, 0.0), 0.0)
    self.assertEqual(mls.weight(0.5, 0.0), 0.0)
    self.assertEqual(mls.weight(5.0, 0.0), 1.0)
    self.assertAlmostEqual(mls.weight(12.0, 0.5), 0.5)
    self.assertEqual(mls.weight(15.0, 1.0), 0.0)

  def test_closed_loop_kinematics(self):
    """Kinematic truck, no model pulling back: reaches the target without overshooting much, never faster than
    0.1 m/s sideways, at walking pace and at 20 mph."""
    for v in (1.5, 4.0, 8.5):
      y, psi = 0.0, 0.0  # truck position (positive right) and heading relative to the lane
      ctl = mls.LowSpeedShift()
      peak_vy, ys = 0.0, []
      for _ in range(int(120.0 / v / mls.DT)):  # 120 m of travel
        centre_0 = -y
        centre_ahead = -y - psi * mls.HEADING_LOOKAHEAD
        k = ctl.update(True, 0.25, v, False, False, False, False, 0.95, centre_0, centre_ahead, -0.25, 0.0)
        psi += v * k * mls.DT
        y += v * psi * mls.DT
        peak_vy = max(peak_vy, abs(v * psi))
        ys.append(y)
      self.assertAlmostEqual(ys[-1], -0.25, delta=0.02, msg=v)
      self.assertGreater(min(ys), -0.25 - 0.06, v)  # overshoot under 6 cm
      self.assertLessEqual(peak_vy, mls.LATERAL_SPEED_MAX * 1.15, v)


class TestInLateral(unittest.TestCase):
  def test_parse_flag(self):
    self.assertFalse(mav_left_lane_low_speed(None))
    self.assertFalse(mav_left_lane_low_speed(ParamStore([])))
    self.assertFalse(mav_left_lane_low_speed(ParamStore([("MavLeftLaneLowSpeed", b"0")])))
    self.assertFalse(mav_left_lane_low_speed(ParamStore([("MavLeftLaneLowSpeed", b"junk")])))
    self.assertTrue(mav_left_lane_low_speed(ParamStore([("MavLeftLaneLowSpeed", b"1")])))

  def test_off_is_bit_identical(self):
    """Flag off or absent, at every speed: every signal of every frame equals a run without the feature's keys
    except the path-offset target (the shift, which BluePilot's loop uses above 9 m/s)."""
    for v in (0.0, 0.05, 2.0, 5.0, 9.0, 12.0):
      plain, _ = _series(BASE, v=v)
      off, _ = _series({**BASE, "MavLeftLaneLowSpeed": b"0"}, v=v)
      absent, _ = _series({**ON, "MavLeftLaneLowSpeed": b"0"}, v=v) if v < 9.0 else (plain, None)
      self.assertEqual(plain, off, v)
      self.assertEqual(plain, absent, v)

  def test_no_shift_no_correction(self):
    plain, _ = _series(BASE)
    zero, run = _series({**ON, "MavLeftLaneShift": b"0.0000"})
    self.assertEqual(plain, zero)
    self.assertEqual(run.lat.mav_low_speed_curvature, 0.0)

  def test_steers_left_at_low_speed_ramped_and_bounded(self):
    out, run = _series(ON, n=200, v=3.0)
    ks = []
    run2 = Runner()
    for _ in range(200):
      run2.step(ON, v=3.0)
      ks.append(run2.lat.mav_low_speed_curvature)
    self.assertLess(ks[-1], 0.0)
    self.assertLessEqual(max(abs(k) for k in ks), mls.CURVATURE_MAX)
    steps = [abs(b - a) for a, b in zip([0.0] + ks[:-1], ks, strict=True)]
    self.assertLessEqual(max(steps), mls.CURVATURE_RATE * mls.DT + 1e-12)
    self.assertLess(out[-1].apply_curvature, 0.0)  # reaches the wire through the normal limits

  def test_zero_at_standstill(self):
    run = Runner()
    for v in (0.0, 0.05, 0.3, 0.5):
      for _ in range(40):
        run.step(ON, v=v)
      self.assertEqual(run.lat.mav_low_speed_curvature, 0.0, v)

  def test_hands_over_to_bluepilot_across_9_to_15(self):
    for v, share in ((9.0, 1.0), (12.0, 0.5), (15.0, 0.0), (20.0, 0.0)):
      run = Runner()
      for _ in range(200):
        run.step(ON, v=v)
      full = mls.raw_correction(v, 0.0, 0.0, -0.25)
      self.assertAlmostEqual(run.lat.mav_low_speed_curvature, share * full, places=9, msg=v)

  def test_drop_outs_are_instant(self):
    cases = {
      "driver steering": dict(pressed=True),
      "blinker": dict(blinker=True),
      "lane change": dict(model=_model(lane_change=1)),
      "weak lane line": dict(model=_model(probs=(0.1, 0.7, 0.95, 0.9))),
      "wide lane (blend leaves the lines)": dict(model=_model(width=4.1)),
    }
    for name, kw in cases.items():
      run = Runner()
      for _ in range(100):
        run.step(ON, v=4.0)
      self.assertLess(run.lat.mav_low_speed_curvature, 0.0, name)
      run.step(ON, v=4.0, **kw)
      self.assertEqual(run.lat.mav_low_speed_curvature, 0.0, name)
    for params in ({**ON, "enable_lane_positioning_curv": b"0"}, {**ON, "enable_lane_full_mode_curv": b"0"},
                   {**ON, "MavLeftLaneLowSpeed": b"0"}, {**ON, "MavLeftLaneShift": b"0"}):
      run = Runner()
      for _ in range(100):
        run.step(ON, v=4.0)
      run.step(params, v=4.0)
      self.assertEqual(run.lat.mav_low_speed_curvature, 0.0, params)

  def test_waits_after_the_driver_lets_go(self):
    run = Runner()
    for _ in range(100):
      run.step(ON, v=4.0)
    run.step(ON, v=4.0, pressed=True)
    for _ in range(int(mls.RELEASE_HOLD_S / mls.DT) - 1):
      run.step(ON, v=4.0)
      self.assertEqual(run.lat.mav_low_speed_curvature, 0.0)
    run.step(ON, v=4.0)
    run.step(ON, v=4.0)
    self.assertLess(run.lat.mav_low_speed_curvature, 0.0)
    self.assertLessEqual(abs(run.lat.mav_low_speed_curvature), 2 * mls.CURVATURE_RATE * mls.DT + 1e-12)  # ramps back

  def test_lateral_off_resets(self):
    run = Runner()
    for _ in range(100):
      run.step(ON, v=4.0)
    run.lat.update_lateral_params(ParamStore(ON.items()))
    run.lat.update(SimpleNamespace(latActive=False), _cs(4.0), SimpleNamespace(curvature=0.0), 0.0, CP)
    self.assertEqual(run.lat.mav_low_speed.curvature, 0.0)
    self.assertTrue(math.isfinite(run.lat.mav_low_speed_curvature))

  def test_any_error_switches_it_off_for_the_run_and_logs_once(self):
    # guard: an unexpected exception (not only the four parse errors) must not take card down
    from unittest.mock import patch
    from ..core import lateral_curv_ext as lce
    run = Runner()
    with patch.object(run.lat.mav_low_speed, "update", side_effect=ZeroDivisionError("boom")), \
         patch.object(lce.carlog, "exception") as log:
      out = [run.step(ON, v=4.0) for _ in range(40)]
    self.assertEqual(log.call_count, 1)
    self.assertTrue(run.lat.mav_low_speed_failed)
    self.assertEqual(run.lat.mav_low_speed_curvature, 0.0)
    # off for the run: the commands are those of the shift without the low-speed correction
    shift_only, _ = _series({**ON, "MavLeftLaneLowSpeed": b"0"}, n=40, v=4.0)
    self.assertEqual(out, shift_only)


if __name__ == "__main__":
  unittest.main()
