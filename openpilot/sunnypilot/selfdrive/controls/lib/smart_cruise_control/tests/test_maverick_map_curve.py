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


class TestMapNeedsCamera(unittest.TestCase):
  """MavMapNeedsCamera: the map's curve speed applies only while the camera also predicts a curve."""
  setUp = TestMaverickMapCurve.setUp
  tearDown = TestMaverickMapCurve.tearDown
  _controller = TestMaverickMapCurve._controller

  def _turning(self):
    c = self._controller()
    for _ in range(3):  # disabled -> enabled -> turning (the curve is in range at 25 m/s)
      c.update({c.gps_location_service: Gps()}, True, False, 25.0, 0.0, 25.0)
    return c

  def step(self, c, pred, long_enabled=True):
    c.update({c.gps_location_service: Gps()}, long_enabled, False, 25.0, 0.0, 25.0)
    c.apply_camera_gate(pred)
    return c.output_v_target

  def test_map_curve_held_until_the_camera_sees_it(self):
    mav.put("MavCurveLatAccel", 2.0)
    c = self._turning()
    self.assertEqual(c.state, mc.MapState.turning)
    self.assertEqual(self.step(c, 0.9), mc.V_CRUISE_UNSET)  # phantom: camera sees a gentle bend at most
    self.assertTrue(c.camera_gated)
    self.assertFalse(c.is_active)
    self.assertEqual(c.state, mc.MapState.turning)  # the map still wants it, for the logs
    self.assertAlmostEqual(self.step(c, 1.35), 15.0, places=3)  # camera confirms
    self.assertTrue(c.is_active)
    self.assertFalse(c.camera_gated)

  def test_hysteresis(self):
    mav.put("MavCurveLatAccel", 2.0)
    c = self._turning()
    self.step(c, 1.3)
    for pred in (1.2, 1.05, 1.0):  # stays on down to CAMERA_CURVE_OFF
      self.assertAlmostEqual(self.step(c, pred), 15.0, places=3, msg=pred)
    self.assertEqual(self.step(c, 0.99), mc.V_CRUISE_UNSET)
    self.assertEqual(self.step(c, 1.25), mc.V_CRUISE_UNSET)  # back on only at CAMERA_CURVE_ON
    self.assertAlmostEqual(self.step(c, 1.3), 15.0, places=3)

  def test_setting_off_is_map_alone(self):
    mav.put("MavCurveLatAccel", 2.0)
    mav.put("MavMapNeedsCamera", False)
    c = self._turning()
    self.assertAlmostEqual(self.step(c, 0.0), 15.0, places=3)
    self.assertFalse(c.camera_gated)

  def test_stock_sunnypilot_is_not_gated(self):
    c = self._controller(maverick=False)
    c.long_enabled, c.is_active, c.output_v_target = True, True, 15.0
    c.apply_camera_gate(0.0)
    self.assertTrue(c.is_active)
    self.assertEqual(c.output_v_target, 15.0)

  def test_disengaged_or_nan_closes_the_gate(self):
    mav.put("MavCurveLatAccel", 2.0)
    c = self._turning()
    self.step(c, 2.0)
    self.step(c, 2.0, long_enabled=False)
    self.assertFalse(c.camera_sees_curve)
    c = self._turning()
    self.assertEqual(self.step(c, float("nan")), mc.V_CRUISE_UNSET)

  def test_smart_cruise_control_feeds_the_vision_prediction(self):
    from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.smart_cruise_control import SmartCruiseControl
    scc = SmartCruiseControl.__new__(SmartCruiseControl)
    calls = []
    scc.map = type("M", (), {"update": lambda *a: None, "apply_camera_gate": lambda s, p: calls.append(p)})()
    scc.vision = type("V", (), {"update": lambda *a: None, "max_pred_lat_acc": 1.7})()
    scc.update(None, True, False, 25.0, 0.0, 25.0)
    self.assertEqual(calls, [1.7])


if __name__ == "__main__":
  unittest.main()
