"""Maverick tune (byu208): the Maverick settings file (openpilot/common/maverick_settings.py)."""
import json
import tempfile
import unittest
from pathlib import Path

from openpilot.common import maverick_settings as mav


class TestMaverickSettings(unittest.TestCase):
  def setUp(self):
    self._dir = tempfile.TemporaryDirectory()
    self._old_path = mav.PATH
    mav.PATH = Path(self._dir.name) / "maverick_tune.json"
    mav._cache_mtime = None

  def tearDown(self):
    mav.PATH = self._old_path
    mav._cache_mtime = None
    self._dir.cleanup()

  def test_defaults_without_file(self):
    for key, (default, _, _) in mav.SETTINGS.items():
      self.assertEqual(mav.get(key), default)

  def test_put_get_round_trip(self):
    mav.put("MavLaunchAccelMax", 1.3)
    mav.put("MavAutoResume", False)
    self.assertAlmostEqual(mav.get("MavLaunchAccelMax"), 1.3)
    self.assertIs(mav.get("MavAutoResume"), False)
    self.assertEqual(json.loads(mav.PATH.read_text())["MavLaunchAccelMax"], 1.3)

  def test_values_clamped_on_put_and_read(self):
    mav.put("MavCurveLatAccel", 9.0)
    self.assertEqual(mav.get("MavCurveLatAccel"), 2.0)
    mav.PATH.write_text(json.dumps({"MavRpmLimit": 99999, "MavLaunchAccelMax": "junk", "MavLaunchJerk": float("nan")}))
    mav._cache_mtime = None
    self.assertEqual(mav.get("MavRpmLimit"), 4500.0)
    self.assertEqual(mav.get("MavLaunchAccelMax"), 1.6)
    self.assertEqual(mav.get("MavLaunchJerk"), 1.8)

  def test_corrupt_file_means_defaults(self):
    mav.PATH.write_text("{not json")
    mav._cache_mtime = None
    self.assertEqual(mav.get("MavRpmLimit"), 3000.0)

  def test_unknown_key_refused(self):
    with self.assertRaises(KeyError):
      mav.put("MavSomethingElse", 1)

  def test_reset(self):
    mav.put("MavRpmLimit", 3500)
    mav.reset()
    self.assertEqual(mav.get("MavRpmLimit"), 3000.0)

  def test_published_entries_wire_format(self):
    mav.put("MavLaunchGovernor", False)
    entries = {e["key"]: e["value"] for e in mav.published_entries()}
    self.assertEqual(set(entries), set(mav.SETTINGS))
    self.assertEqual(entries["MavLaunchGovernor"], b"0")
    self.assertEqual(entries["MavAutoResume"], b"1")
    self.assertEqual(float(entries["MavRpmLimit"]), 3000.0)

  def test_car_code_reads_every_setting_it_uses(self):
    from opendbc.sunnypilot.car.ford.bluepilot.maverick_tune import MAV_PARAMS
    self.assertTrue(set(MAV_PARAMS) <= set(mav.SETTINGS))
    for key, default in MAV_PARAMS.items():
      self.assertEqual(mav.SETTINGS[key][0], default, key)

  def test_curve_and_turn_switches_default_on(self):
    for key in ("MavVisionCurve", "MavMapCurve", "MavTurnAssist", "MavMapNeedsCamera", "MavFastCalib", "MavLeftLaneBias",
                "MavLaneChangeCancel", "MavStopIndicators", "MavTightCurveWarning", "MavFirstGearRules"):
      self.assertIs(mav.on(key), True, key)
    mav.put("MavMapCurve", False)
    self.assertIs(mav.on("MavMapCurve"), False)

  def test_left_lane_offset_range_and_default(self):
    self.assertEqual(mav.SETTINGS["MavLeftLaneOffset"], (0.25, 0.0, 0.40))
    self.assertIs(mav.on("MavLeftLaneLowSpeed"), False)  # off until verified on a drive
    mav.put("MavLeftLaneOffset", 1.0)
    self.assertAlmostEqual(mav.get("MavLeftLaneOffset"), 0.40)
    mav.put("MavLeftLaneOffset", -0.2)
    self.assertEqual(mav.get("MavLeftLaneOffset"), 0.0)

  def test_curve_ranges_allow_later_and_harder(self):
    """2026-12-15: ranges widened for tuning; later that day the map lead time default 2.5 -> 1.5 s."""
    self.assertEqual(mav.SETTINGS["MavCurveBrake"], (0.8, 0.5, 1.5))  # 1.5 = the planner's hard bound
    self.assertEqual(mav.SETTINGS["MavCurveLeadTime"], (1.5, 1.0, 5.0))
    self.assertEqual(mav.SETTINGS["MavCurveLatAccel"], (1.6, 1.2, 2.0))

  def test_map_curve_speed_follows_the_setting_plus_0_2(self):
    """2026-12-16: over the whole Curve Speed range the map uses the setting + 0.2, never above 1.8."""
    try:
      from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.map_controller import map_lat_accel
    except ImportError as e:  # the map controller needs the messaging stack (device)
      self.skipTest(f"map controller not importable here: {e}")
    default, lo, hi = mav.SETTINGS["MavCurveLatAccel"]
    self.assertAlmostEqual(map_lat_accel(default), 1.8)
    for step in range(int(round((hi - lo) / 0.1)) + 1):
      s = lo + 0.1 * step
      self.assertAlmostEqual(map_lat_accel(s), min(s + 0.2, 1.8), msg=s)

  def test_curve_brake_menu_max_is_the_planner_bound(self):
    try:
      from openpilot.selfdrive.controls.lib.longitudinal_planner import MAV_CURVE_DECEL_RANGE
    except ImportError as e:  # the planner needs the messaging stack (device)
      self.skipTest(f"planner not importable here: {e}")
    self.assertEqual(MAV_CURVE_DECEL_RANGE[1], mav.SETTINGS["MavCurveBrake"][2])

  def test_on_never_raises_on_a_bad_file(self):
    mav.PATH.write_text("{not json")
    mav._cache_mtime = None
    self.assertIs(mav.on("MavTurnAssist"), True)


if __name__ == "__main__":
  unittest.main()
