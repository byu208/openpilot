"""Maverick tune (byu208): the Maverick Tune menu rows (layouts/settings/maverick_tune_section.py).

The widgets need raylib and fonts, so they are replaced by small stand-ins while the section module is imported; the
rows, their order, keys, steps, ranges and the settings they read and write are what is checked. A headless build
of the real widgets is a device check."""
import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path

from openpilot.common import maverick_settings as mav

MODULE = "openpilot.selfdrive.ui.bp.layouts.settings.maverick_tune_section"


class _Toggle:
  def __init__(self, initial_state=False, enabled=True, callback=None):
    self.state, self.enabled, self.callback = initial_state, enabled, callback

  def set_state(self, state):
    self.state = state


class _Float:
  def __init__(self, param, min_value, max_value, step, callback=None, enabled=True, suffix="", integer=False):
    self.param, self.min_value, self.max_value, self.step = param, min_value, max_value, step
    self.enabled, self.suffix, self.integer = enabled, suffix, integer


class _Item:
  def __init__(self, title="", icon=None, description=None, callback=None, action_item=None):
    self.title, self.description, self.action_item, self.callback = title, description, action_item, callback


def _stubs() -> dict:
  lv = types.ModuleType("list_view")
  lv.ListItem = _Item
  lv.toggle_item = lambda title, description=None, initial_state=False, callback=None, icon="", enabled=True: \
    _Item(title, description=description, action_item=_Toggle(initial_state, enabled, callback))
  lv.button_item = lambda title, button_text, description=None, callback=None, enabled=True: \
    _Item(title, description=description, callback=callback, action_item=None)
  ml = types.ModuleType("multilang")
  ml.tr = lambda s: s
  fc = types.ModuleType("float_control_item")
  fc.FloatControlAction = _Float
  sw = types.ModuleType("swaglog")
  sw.cloudlog = types.SimpleNamespace(exception=lambda *a, **k: None)
  return {"openpilot.system.ui.widgets.list_view": lv, "openpilot.system.ui.lib.multilang": ml,
          "openpilot.selfdrive.ui.bp.widgets.float_control_item": fc, "openpilot.common.swaglog": sw}


class TestMaverickTuneSection(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    stubs = _stubs()
    saved = {k: sys.modules.get(k) for k in [*stubs, MODULE]}
    sys.modules.update(stubs)
    sys.modules.pop(MODULE, None)
    try:
      cls.mod = importlib.import_module(MODULE)
    finally:
      for k, v in saved.items():
        if v is None:
          sys.modules.pop(k, None)
        else:
          sys.modules[k] = v

  def setUp(self):
    self._dir = tempfile.TemporaryDirectory()
    self._old_path = mav.PATH
    mav.PATH = Path(self._dir.name) / "maverick_tune.json"
    mav._cache_mtime = None
    self.section = self.mod.MaverickTuneSection()

  def tearDown(self):
    mav.PATH = self._old_path
    mav._cache_mtime = None
    self._dir.cleanup()

  def _titles(self):
    return [i.title() for i in self.section.items()]

  def test_rows_in_order(self):
    titles = self._titles()
    self.assertEqual(len(titles), 23)
    self.assertEqual(titles[titles.index("Upshift RPM") + 1], "Gentler launch from a slow roll")
    self.assertEqual(titles[-6:], ["Left Lane: Make Room For Motorcycles", "Left Lane: Shift Left By", "Left Lane: Also In Slow Traffic",
                                   "Stop sign and light indicators", "Curve too tight warning", "Reset Maverick Tune"])
    self.assertEqual(titles[titles.index("Calibration: Re-learn Quickly After Remount") + 1],
                     "Left Lane: Make Room For Motorcycles")
    self.assertEqual(titles[titles.index("Blinker Turn Assist") + 1:titles.index("Blinker Turn Assist") + 3],
                     ["Cancel a lane change when I steer back", "Calibration: Re-learn Quickly After Remount"])

  def test_lane_change_cancel_switch_default_on_and_saves(self):
    toggle = self.section.lane_change_cancel_toggle.action_item
    self.assertIs(toggle.state, True)
    toggle.callback(False)
    self.assertIs(mav.get("MavLaneChangeCancel"), False)
    self.section.refresh()
    self.assertIs(toggle.state, False)
    toggle.callback(True)
    self.assertIs(mav.on("MavLaneChangeCancel"), True)

  def test_stop_indicators_switch_default_on_and_saves(self):
    toggle = self.section.stop_indicators_toggle.action_item
    self.assertIs(toggle.state, True)
    toggle.callback(False)
    self.assertIs(mav.get("MavStopIndicators"), False)
    self.section.refresh()
    self.assertIs(toggle.state, False)

  def test_tight_curve_switch_default_on_and_saves(self):
    toggle = self.section.tight_curve_toggle.action_item
    self.assertIs(toggle.state, True)
    toggle.callback(False)
    self.assertIs(mav.get("MavTightCurveWarning"), False)
    self.section.refresh()
    self.assertIs(toggle.state, False)

  def test_first_gear_switch_default_on_and_saves(self):
    toggle = self.section.first_gear_toggle.action_item
    self.assertIs(toggle.state, True)
    toggle.callback(False)
    self.assertIs(mav.get("MavFirstGearRules"), False)
    self.section.refresh()
    self.assertIs(toggle.state, False)
    self.section.launch_toggle.action_item.callback(False)
    self.assertFalse(toggle.enabled())  # greyed out with Traffic Launch

  def test_left_lane_switch_default_on_and_saves(self):
    toggle = self.section.left_lane_toggle.action_item
    self.assertIs(toggle.state, True)
    toggle.callback(False)
    self.assertIs(mav.get("MavLeftLaneBias"), False)
    self.assertFalse(self.section.left_lane_offset.action_item.enabled())  # the stepper greys out with it
    self.section.refresh()
    self.assertIs(toggle.state, False)
    self.assertFalse(mav.PATH.exists() and "MavLeftLaneOffset" in mav.PATH.read_text())  # only what was changed

  def test_left_lane_stepper(self):
    a = self.section.left_lane_offset.action_item
    self.assertEqual((a.param, a.min_value, a.max_value, a.step, a.suffix), ("MavLeftLaneOffset", 0.0, 0.40, 0.05, " m"))
    self.assertAlmostEqual(a._get_value(), 0.25)
    a._set_value(0.2)
    self.assertAlmostEqual(mav.get("MavLeftLaneOffset"), 0.2)
    a._set_value(0.9)
    self.assertAlmostEqual(mav.get("MavLeftLaneOffset"), 0.40)
    self.assertTrue(a.enabled())

  def test_low_speed_switch_default_off(self):
    t = self.section.left_lane_low_speed_toggle.action_item
    self.assertIs(t.state, False)
    self.assertTrue(t.enabled())
    t.callback(True)
    self.assertIs(mav.get("MavLeftLaneLowSpeed"), True)
    self.section.left_lane_toggle.action_item.callback(False)
    self.assertFalse(t.enabled())  # greyed out with the main switch
    self.section.refresh()
    self.assertIs(t.state, True)

  def test_curve_rows_ranges(self):
    ranges = {a.param: (a.min_value, a.max_value, a.step) for a in
              (self.section.curve_brake.action_item, self.section.curve_lead.action_item, self.section.curve_accel.action_item)}
    self.assertEqual(ranges["MavCurveBrake"], (0.5, 1.5, 0.1))
    self.assertEqual(ranges["MavCurveLeadTime"], (1.0, 5.0, 0.5))
    self.assertEqual(ranges["MavCurveLatAccel"], (1.2, 2.0, 0.1))

  def test_no_file_written_by_building_the_menu(self):
    self.assertFalse(mav.PATH.exists())


if __name__ == "__main__":
  unittest.main()
