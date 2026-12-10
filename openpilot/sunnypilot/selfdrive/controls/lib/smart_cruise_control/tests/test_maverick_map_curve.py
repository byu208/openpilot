"""Maverick tune (byu208): map curve slowdown with the Maverick settings (map_controller.py)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from openpilot.common import maverick_settings as mav
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control import map_controller as mc

# a curve 280 m due north of the start, at 15 m/s from mapd's 2.0 m/s^2
CURVE = [{"latitude": 280 / mc.R * mc.TO_DEGREES, "longitude": 0.0, "velocity": 15.0}]


class Gps:
  latitude = 0.0
  longitude = 0.0


class TestMaverickMapCurve(unittest.TestCase):
  def setUp(self):
    self._dir = tempfile.TemporaryDirectory()
    self._old_path = mav.PATH
    mav.PATH = Path(self._dir.name) / "maverick_tune.json"
    mav._cache_mtime = None

  def tearDown(self):
    mav.PATH = self._old_path
    mav._cache_mtime = None
    self._dir.cleanup()

  def _controller(self, maverick=True):
    with patch("openpilot.common.bluepilot.is_bluepilot", return_value=maverick):
      c = mc.SmartCruiseControlMap()
    c.mem_params = type("P", (), {"get": staticmethod(lambda k: json.dumps(CURVE))})()
    return c

  def test_scale_velocities(self):
    out = mc.scale_velocities(CURVE, 1.6)
    self.assertAlmostEqual(out[0]["velocity"], 15.0 * (1.6 / 2.0) ** 0.5)
    self.assertEqual(mc.scale_velocities(CURVE, 2.0)[0]["velocity"], 15.0)
    self.assertEqual(mc.scale_velocities([{"junk": 1}, 5], 1.6), [])

  def test_maverick_switch_turns_it_on(self):
    c = self._controller()
    c.params = type("P", (), {"get_bool": staticmethod(lambda k: False)})()  # the sunnypilot toggle is off
    c.update({c.gps_location_service: Gps()}, True, False, 25.0, 0.0, 25.0)
    self.assertTrue(c.enabled)
    mav.put("MavMapCurve", False)
    c.frame = 0
    c.update({c.gps_location_service: Gps()}, True, False, 25.0, 0.0, 25.0)
    self.assertFalse(c.enabled)

  def test_curve_speed_uses_maverick_sideways_limit(self):
    mav.put("MavCurveLatAccel", 1.4)
    c = self._controller()
    c.v_ego, c.a_ego = 25.0, 0.0
    c.update_calculations({c.gps_location_service: Gps()})
    self.assertAlmostEqual(c.v_target, 15.0 * (1.4 / 2.0) ** 0.5, places=3)

  def test_earlier_lead_and_gentler_slowdown_start_sooner(self):
    # at 25 m/s, 280 m before the curve: stock starts at ~206 m so has not started; the Maverick one (~304 m) has
    stock = self._controller(maverick=False)
    stock.v_ego = 25.0
    stock.update_calculations({stock.gps_location_service: Gps()})
    self.assertEqual(stock.v_target, 100.0)  # nothing to slow for yet

    mav.put("MavCurveLatAccel", 2.0)
    c = self._controller()
    c.v_ego = 25.0
    c.update_calculations({c.gps_location_service: Gps()})
    self.assertAlmostEqual(c.v_target, 15.0, places=3)


if __name__ == "__main__":
  unittest.main()
