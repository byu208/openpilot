"""Maverick tune (byu208): the Ford lateral applies the host's MavLeftLaneShift to the lane-positioning target.

The host (openpilot selfdrive/controls/lib/maverick_left_lane.py) decides, ramps and clamps the shift; here the car
code only subtracts it from the In-Lane Offset (model y positive = right, so a smaller target moves the truck left).
Without the key, or with 0, the target and the commands are exactly as before."""
import unittest
from types import SimpleNamespace

from ...car.ford.interface import CarInterface
from ...car.ford.values import CAR
from ..core.carcontroller_ext import SharedLateralState
from ..core.lateral_curv_ext import LateralCurvExt, MAV_LEFT_LANE_SHIFT_MAX, mav_left_lane_shift
from ..core.values_ext import MODEL_T_IDXS
from ..params.param_store import ParamStore

N = len(MODEL_T_IDXS)
BASE = {"enable_lane_positioning_curv": b"1", "enable_lane_full_mode_curv": b"1", "LC_PID_gain_UI_curv": b"5.0",
        "custom_path_offset_curv": b"0.0"}


def _model(left=-1.75, right=1.75, path_y=0.0):
  def line(y):
    return SimpleNamespace(x=list(MODEL_T_IDXS), y=[y] * N)
  return SimpleNamespace(orientationRate=SimpleNamespace(z=[0.0] * N), position=SimpleNamespace(x=[0.0] * N, y=[path_y] * N),
                         laneLines=[line(-5.4), line(left), line(right), line(5.4)], laneLineProbs=[0.1, 0.95, 0.95, 0.9],
                         laneLineStds=[1.0, 0.1, 0.1, 0.2], meta=SimpleNamespace(laneChangeState=0, laneChangeDirection=0))


def _lateral(model):
  inputs = SimpleNamespace(model=model, get_current_curvature=lambda CS: 0.0)
  return LateralCurvExt(inputs, SharedLateralState())


def _run(params: dict, frames=60, model=None):
  CP = CarInterface.get_non_essential_params(CAR.FORD_MAVERICK_MK1)
  lat = _lateral(model or _model(left=-1.60, right=1.90))  # truck 0.15 m left of centre
  CS = SimpleNamespace(out=SimpleNamespace(vEgoRaw=25.0, steeringPressed=False, steeringAngleDeg=0.0, yawRate=0.0))
  out, targets = [], []
  last = 0.0
  for _ in range(frames):
    lat.update_lateral_params(ParamStore(params.items()))
    r = lat.update(SimpleNamespace(latActive=True), CS, SimpleNamespace(curvature=0.0), last, CP)
    last = r.apply_curvature
    out.append(r)
    targets.append(lat.path_offset_target)
  return out, targets


class TestMaverickLeftLaneShift(unittest.TestCase):
  def test_parse(self):
    self.assertEqual(mav_left_lane_shift(None), 0.0)
    self.assertEqual(mav_left_lane_shift(ParamStore([])), 0.0)
    self.assertEqual(mav_left_lane_shift(ParamStore([("MavLeftLaneShift", b"0.1500")])), 0.15)
    self.assertEqual(mav_left_lane_shift(ParamStore([("MavLeftLaneShift", b"junk")])), 0.0)
    self.assertEqual(mav_left_lane_shift(ParamStore([("MavLeftLaneShift", b"nan")])), 0.0)
    self.assertEqual(mav_left_lane_shift(ParamStore([("MavLeftLaneShift", b"inf")])), 0.0)
    self.assertEqual(mav_left_lane_shift(ParamStore([("MavLeftLaneShift", b"-0.3")])), 0.0)  # never to the right
    self.assertEqual(mav_left_lane_shift(ParamStore([("MavLeftLaneShift", b"3")])), MAV_LEFT_LANE_SHIFT_MAX)

  def test_absent_or_zero_is_exactly_today(self):
    base, base_t = _run(BASE)
    zero, zero_t = _run({**BASE, "MavLeftLaneShift": b"0.0000"})
    self.assertEqual(base, zero)  # every signal of every frame, bit for bit
    self.assertEqual(base_t, zero_t)

  def test_shift_moves_the_target_left_by_exactly_the_shift(self):
    _, base_t = _run(BASE)
    _, shift_t = _run({**BASE, "MavLeftLaneShift": b"0.15"})
    for a, b in zip(base_t, shift_t, strict=True):
      self.assertAlmostEqual(b - a, -0.15, places=12)

  def test_adds_to_the_owners_offset(self):
    _, own_t = _run({**BASE, "custom_path_offset_curv": b"-0.10"})
    _, both_t = _run({**BASE, "custom_path_offset_curv": b"-0.10", "MavLeftLaneShift": b"0.15"})
    _, base_t = _run(BASE)
    self.assertAlmostEqual(own_t[-1] - base_t[-1], -0.10, places=12)
    self.assertAlmostEqual(both_t[-1] - base_t[-1], -0.25, places=12)

  def test_path_angle_turns_the_truck_left(self):
    """A smaller target lowers the path angle; the wire sends -path_angle, and a negative wire angle steers right
    (lateral-report-v1, section 3), so a lower path angle steers left."""
    base, _ = _run(BASE, frames=100)
    shifted, _ = _run({**BASE, "MavLeftLaneShift": b"0.15"}, frames=100)
    self.assertLess(shifted[-1].path_angle, base[-1].path_angle)
    self.assertEqual([r.apply_curvature for r in base], [r.apply_curvature for r in shifted])  # curvature untouched

  def test_no_effect_during_a_lane_change(self):
    m = _model()
    m.meta.laneChangeState = 1
    _, base_t = _run(BASE, model=m)
    _, shift_t = _run({**BASE, "MavLeftLaneShift": b"0.15"}, model=m)
    self.assertEqual(base_t, shift_t)
    self.assertTrue(all(t == 0 for t in shift_t))

  def test_no_effect_with_lane_positioning_off(self):
    off = {**BASE, "enable_lane_positioning_curv": b"0"}
    base, _ = _run(off)
    shifted, _ = _run({**off, "MavLeftLaneShift": b"0.40"})
    self.assertEqual(base, shifted)


if __name__ == "__main__":
  unittest.main()
