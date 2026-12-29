"""Maverick tune (byu208): controlsd_ext publishes MavTightCurve every frame, for the road view and the logs only.

carState is a serialized message read back, the type controlsd gets from SubMaster."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import openpilot.cereal.messaging as messaging
from opendbc.bluepilot_lateral.core.values_ext import CURVATURE_MAX
from openpilot.common import maverick_settings as mav
from openpilot.selfdrive.controls.lib.maverick_tight_curve import TightCurveWarning
from openpilot.sunnypilot.selfdrive.controls import controlsd_ext
from openpilot.sunnypilot.selfdrive.controls.controlsd_ext import ControlsExt

CURVATURE_MODE = [{"key": "FordPrefLateralControl", "value": b"0"}]
ANGLE_MODE = [{"key": "FordPrefLateralControl", "value": b"1"}]


def car_state(v=4.0, pressed=False):
  m = messaging.new_message("carState")
  m.carState.vEgo = v
  m.carState.steeringPressed = pressed
  return {"carState": messaging.log_from_bytes(m.to_bytes()).carState}


class TestTightCurvePublish(unittest.TestCase):
  def setUp(self):
    self._dir = tempfile.TemporaryDirectory()
    self._old_path = mav.PATH
    mav.PATH = Path(self._dir.name) / "maverick_tune.json"
    mav._cache_mtime = None
    self.ext = ControlsExt.__new__(ControlsExt)  # the method needs only its own state
    self.ext.mav_tight_curve = TightCurveWarning()
    self.ext.mav_tight_curve_failed = False
    self.ext.mav_lat_active = True
    self.ext.desired_curvature = -0.03

  def tearDown(self):
    mav.PATH = self._old_path
    mav._cache_mtime = None
    self._dir.cleanup()

  def value(self, frames=100, sm=None, published=CURVATURE_MODE):
    sm = sm or car_state()
    for _ in range(frames):
      e = self.ext.mav_tight_curve_entry(sm, published)
    self.assertEqual(e["key"], "MavTightCurve")
    return e["value"]

  def test_raised_beyond_the_car_codes_limit(self):
    self.assertEqual(self.value(10), b"0")
    self.assertEqual(self.value(40), b"1")
    self.ext.desired_curvature = CURVATURE_MAX * 0.9
    self.assertEqual(self.value(60), b"0")

  def test_limit_is_the_car_codes(self):
    with patch("opendbc.bluepilot_lateral.core.values_ext.CURVATURE_MAX", 0.04):
      self.assertEqual(self.value(200), b"0")

  def test_driver_inactive_and_standstill(self):
    self.assertEqual(self.value(100, car_state(pressed=True)), b"0")
    self.assertEqual(self.value(200, car_state(v=0.0)), b"0")
    self.ext.mav_lat_active = False
    self.assertEqual(self.value(200), b"0")

  def test_switch_off(self):
    self.assertEqual(self.value(), b"1")
    mav.put("MavTightCurveWarning", False)
    self.assertEqual(self.value(200), b"0")
    mav.put("MavTightCurveWarning", True)
    self.assertEqual(self.value(1), b"1")

  def test_not_in_angle_mode(self):
    self.assertEqual(self.value(200, published=ANGLE_MODE), b"0")
    self.assertEqual(self.value(200, published=[]), b"1")  # not published: the default, curvature mode

  def test_error_logs_once_and_stays_off(self):
    self.value()
    with patch.object(controlsd_ext.cloudlog, "exception") as log:
      self.assertEqual(self.value(5, {"carState": None}), b"0")
      self.assertEqual(self.value(300), b"0")
    self.assertEqual(log.call_count, 1)

  def test_nan_request_does_not_raise(self):
    self.ext.desired_curvature = float("nan")
    self.assertEqual(self.value(200), b"0")
    self.assertFalse(self.ext.mav_tight_curve_failed)


if __name__ == "__main__":
  unittest.main()
